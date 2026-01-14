#include <filesystem>

#include <ros/ros.h>

#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/image_encodings.h>

#include <torch/script.h>
#include <torch/torch.h>

struct FloorSegmentationNode {
  FloorSegmentationNode() {

    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    image_transport::ImageTransport it(nh);

    std::string model_path;
    pnh.getParam("model", model_path);

    model = torch::jit::load(model_path);
    model.to(torch::kCUDA);
    model.eval();

    std::string transport;
    pnh.param<std::string>("image_transport", transport, "raw");

    segm_pub_ = it.advertise("segm", 10);
    overlay_pub_ = it.advertise("overlay", 10);

    // Since this node is intended to run on a seperate machine (vision vs
    // nav-pc) Subscribe to the compressed topic in order to reduce bandwidth
    image_sub_ = it.subscribe("image", 1, &FloorSegmentationNode::imageCallback,
                              this, image_transport::TransportHints(transport));
  }

  ~FloorSegmentationNode() = default;

protected:
  void imageCallback(const sensor_msgs::ImageConstPtr &msg) {
    try {
      cv::Mat image =
          cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::RGB8)->image;

      torch::Tensor tensor = torch::from_blob(
          image.data, {image.rows, image.cols, 3}, torch::kByte);
      tensor = tensor.permute({2, 0, 1})
                   .unsqueeze(0)
                   .to(torch::kFloat)
                   .div(255.0)
                   .sub(mean)
                   .div(std)
                   .to(torch::kCUDA);

      std::vector<torch::jit::IValue> inputs;
      inputs.push_back(tensor);

      auto output = model.forward(inputs).toTensor();

      // Collapse output into a binary prediction (assuming argmax(1) for class
      // indices) and move to CPU
      torch::Tensor segm_tensor =
          output.argmax(1).to(torch::kCPU).to(torch::kUInt8);
      int rows = segm_tensor.size(1);
      int cols = segm_tensor.size(2);

      // Convert segmentation to cv::Mat
      cv::Mat segm(rows, cols, CV_8UC1, segm_tensor.data_ptr());
      // Scale Value Range ([0, 1] -> [0, 255]) for visualization
      segm *= 255;

      // Publish segm
      if (segm_pub_.getNumSubscribers()) {
        auto segm_msg = cv_bridge::CvImage(msg->header, "mono8", segm);
        segm_pub_.publish(segm_msg.toImageMsg());
      }

      // Publish overlay
      if (overlay_pub_.getNumSubscribers()) {
        // Produce an overlay of the segm on the original image
        cv::Mat overlay;
        image.copyTo(overlay);

        cv::Mat colored_segm = cv::Mat::zeros(image.size(), image.type());
        colored_segm.setTo(cv::Scalar(0, 255, 0), segm); // BGR
        cv::addWeighted(overlay, 1.0, colored_segm, 0.5, 0, overlay);

        auto overlay_msg = cv_bridge::CvImage(msg->header, "rgb8", overlay);
        overlay_pub_.publish(overlay_msg.toImageMsg());
      }

    } catch (std::runtime_error &e) {
      ROS_ERROR_STREAM("[Vision|FloorSegm]" << e.what());
    }
  }

private:
  image_transport::Publisher segm_pub_;
  image_transport::Publisher overlay_pub_;
  image_transport::Subscriber image_sub_;

  // ImageNet Statistics
  torch::Tensor mean = torch::tensor({0.485, 0.456, 0.406}).view({1, 3, 1, 1});
  torch::Tensor std = torch::tensor({0.229, 0.224, 0.225}).view({1, 3, 1, 1});

  torch::jit::script::Module model;
};

int main(int argc, char **argv) {
  ros::init(argc, argv, "floor_segmentation_node");

  FloorSegmentationNode node;
  ros::spin();
  return 0;
}