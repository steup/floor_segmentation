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

    pub_ = it.advertise("segm", 10);
    sub_ =
        it.subscribe("image", 1, &FloorSegmentationNode::imageCallback, this);
  }

  ~FloorSegmentationNode() = default;

protected:
  void imageCallback(const sensor_msgs::ImageConstPtr &msg) {
    try {
      cv::Mat frame =
          cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8)->image;

    } catch (cv_bridge::Exception &e) {
      ROS_ERROR("Could not convert from '%s' to 'bgr8'.",
                msg->encoding.c_str());
    }
  }

private:
  image_transport::Publisher pub_;
  image_transport::Subscriber sub_;

  torch::jit::script::Module model;
};

int main(int argc, char **argv) {
  ros::init(argc, argv, "floor_segmentation_node");

  FloorSegmentationNode node;
  ros::spin();
  return 0;
}

// int main() {
//   torch::jit::script::Module module = torch::jit::load("segmentation.pt");

//   module.to(torch::kCUDA);
//   module.eval();

//   auto input = torch::rand({1, 3, H, W}, torch::kCUDA);
//   input = input.sub_(mean).div_(std);

//   std::vector<torch::jit::IValue> inputs;
//   inputs.push_back(input);

//   auto output = module.forward(inputs).toTensor();
// }

// using fs = std::filesystem;

// struct FloorSegmentationNode {