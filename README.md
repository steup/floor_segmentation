# Floor Segmentation

Run inference of a binary floor segmentation model using (cuda-accelerated) pytorch.

The model is assumed to run on the full image size of `2840 x 2840` and takes input images normalized with imagenet statistics (mean, stddev).

## Usage

```bash
roslaunch floor_segmentation floor_segmentation.launch
```