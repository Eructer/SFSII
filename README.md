# SFSII
Solar Filament Segmentation Implementing IBNN

## Data

Images are `2040x2040` pixels

Due to hardware limitations cropping was implemented and used to train on smaller subsets during training

## Model Architecture

```
conv -> conv -> conv -> transpose -> conv -> transpose -> conv -> conv2d -> maxpool
```

## Training

Trained on `AMD 6700` and `NVIDIA Tesla P40`

Training parameters 
- Epochs = `10`
- Validation images = `50`
- Number of crops per image = `8`
- Crop size = `512x512`
- IBNN at `mid` convolution
  - IBNN at the middle of the architecture

| Number of Training Images | Hours to Train |
|---|---|
| 100 | 30 |
| 150 | 41.2 |

## Accuracy and Testing

Using our function `threshold_sweep` we can test predictions using different thresholds/confidence values.

The main scoring we use is IoU scoring, where we want the score to be 1 (ideally).

For the testing, the true value is `0.037`.

| Threshold Value | IoU Score | Prediction Value |
|---|---|---|
|0.5|0.0331|0.0812|
|0.7|0.0544|0.0422|
|0.8|0.0778|0.027|
|0.9|0.1241|0.135|
|0.95|0.1744|0.071|
|0.98|0.2143|0.03|

With our best trained model, the best threshold value to use for predictions is `0.98`.

### Test with Images

We tested the model with threshold `0.98` with 3 images from the test set

![](/results/0_10_150_50_compare.png)
![](/results/1_10_150_50_compare.png)
![](/results/2_10_150_50_compare.png)

We can see that even with the limited resources (GPU compute) and what we trained the model on it can predict pretty accurate segments.