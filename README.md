# U-Net Pedestrian Segmentation

Lab 4, Deep Learning L3, VIZJA University. Can Aksoy, 41914.

A U-Net marks every pixel that belongs to a pedestrian. The Streamlit app runs the trained model on sample test images or on an uploaded photo.

## Results on the 27 test images

| Model | Parameters | Threshold | Dice | IoU | Pixel accuracy |
|---|---|---|---|---|---|
| U-Net from the handout | 7,760,097 | 0.40 | 0.748 | 0.598 | 0.906 |
| U-Net with pretrained MobileNetV2 encoder | 1,411,345 | 0.35 | **0.846** | **0.732** | **0.941** |

The thresholds were chosen on the validation images. Predicting only background already gives a pixel accuracy of 0.807, so Dice and IoU are the relevant measures.

![Predictions](figures/fig_predictions.jpg)
![Loss curves](figures/fig_loss.png)

## Files

- `Lab4_UNet_Pedestrian_Segmentation.ipynb`: data preparation, both models, training and evaluation with all outputs
- `app.py`: the web application
- `mobile_fp16.onnx`: the trained model
- `metrics.json`: data split, settings and results
- `samples/`: test images with their ground truth masks
- `figures/`: training and result figures

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

The data set has 170 images from two campuses. Thin parts such as feet are lost at 128 x 128 pixels, and people who touch are merged into one region.

## Sources

- Data: Penn-Fudan Pedestrian Database, University of Pennsylvania
- O. Ronneberger, P. Fischer, T. Brox: U-Net: Convolutional Networks for Biomedical Image Segmentation, 2015
- M. Sandler et al.: MobileNetV2: Inverted Residuals and Linear Bottlenecks, 2018
- Course handout for Lab 4
