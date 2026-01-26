#include <filesystem>

#include <ros/ros.h>

#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/image_encodings.h>

#include <torch/script.h>
#include <torch/torch.h>

namespace fs = std::filesystem;

struct FloorSegmentationNode {
  FloorSegmentationNode() {

    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    image_transport::ImageTransport it(nh);

    std::string model_path;
    pnh.getParam("model", model_path);

    if (fs::exists(model_path)) {
      ROS_INFO_STREAM("[Vision|FloorSegm] Loading model from: " << model_path);
      model_ = torch::jit::load(model_path);
      model_.eval();

      if (torch::cuda::is_available()) {
        ROS_INFO_STREAM("[Vision|FloorSegm] Using CUDA for inference");
        model_.to(torch::kCUDA);
      } else {
        ROS_WARN_STREAM(
            "[Vision|FloorSegm] CUDA not available, using CPU for inference");
        model_.to(torch::kCPU);
      }
    } else {
      ROS_ERROR_STREAM(
          "[Vision|FloorSegm] Model path does not exist: " << model_path);
      exit(1);
    }
    
    segm_pub_ = it.advertise("segm", 10);
    overlay_pub_ = it.advertise("overlay", 10);
    
    // Since this node is intended to run on a seperate machine (vision vs
    // nav-pc) Subscribe to the compressed topic in order to reduce bandwidth
    std::string transport{"raw"};
    pnh.param<std::string>("image_transport", transport, transport);
    // NOTE: something about subscribing to compressed images trips up topic remapping
    // s.t. wwe need to manually resolve the generic topic ('image') to the remapping
    // for everything to work as intended
    image_sub_ = it.subscribe(nh.resolveName("image"), 1, &FloorSegmentationNode::imageCallback,
                              this, image_transport::TransportHints(transport));
  
    ROS_INFO_STREAM("[Vision|FloorSegm] Startup :)");
  }

  ~FloorSegmentationNode() = default;

protected:
  void imageCallback(const sensor_msgs::ImageConstPtr &msg) {
    ROS_INFO_STREAM_ONCE("[Vision|FloorSegm] Image callback ");
    try {
      cv::Mat image =
          cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::RGB8)->image;

      torch::Tensor tensor = torch::from_blob(
          image.data, {image.rows, image.cols, 3}, torch::kByte);
      tensor = tensor.permute({2, 0, 1})
                   .unsqueeze(0)
                   .to(torch::kFloat)
                   .div(255.0)
                   .sub(mean_)
                   .div(std_);
      if (torch::cuda::is_available()) {
        tensor = tensor.to(torch::kCUDA);
      }

      std::vector<torch::jit::IValue> inputs;
      inputs.push_back(tensor);

      auto output = model_.forward(inputs).toTensor();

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
  torch::Tensor mean_ = torch::tensor({0.485, 0.456, 0.406}).view({1, 3, 1, 1});
  torch::Tensor std_ = torch::tensor({0.229, 0.224, 0.225}).view({1, 3, 1, 1});

  torch::jit::script::Module model_;
};

int main(int argc, char **argv) {
  ros::init(argc, argv, "floor_segmentation_node");

  FloorSegmentationNode node;
  ros::spin();
  return 0;
}