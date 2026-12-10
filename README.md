# SFSII
Solar Filament Segmentation Implementing IBNN

---

# Setup

### Data setup

You shouldn't need to do any data modification

The data folder contains the following images (each in their own sub folder)
- Original dataset images
- Masked images
- Training, mask, and bounding box image sets

_Dataset falls under [Attribute-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/)_

### Environment

Use a virtual environment

```bash
> python3 -m venv .venv
>
> source .venv/bin/activate
>
> pip install -r requirements.txt
```

## [Main.py](/src/main.py)


[main.py](/src/main.py) is the entry point for the project. This is where you will be training, loading, and testing a model from.

[main.py](/src/main.py) will try to load a model either by training a new one or by loading a already trained one. After loading a trained model it will perform some prediction segmentations given a list of test images from the [test_image folder](/src/data/filament/test/test_images/)

**Even with a trained IBNN model you should be able to use CPU to make predictions**
_Training is a different story_

Edit [main.py](/src/main.py) for what you want to perform (see later sections for more)

### Training a Model

After going through the [setup](#setup) you should be able to start training a model.

Edit [main.py](/src/main.py) to setup training

Uncomment line `70`
```python
model = train()
```

And set any training parameters you want, by default it uses parameters used to train our best model

- `epochs`, number of epochs for training
- `kind`, type of model'
  - `sm` : Standard Artificial Neural Network
  - `lite` : Light IBNN
  - `ibnn` : Heavy IBNN
- `save`, boolean of if you want to save the model
- `bs`, image batch size for training
- `training_size`, number of training images to use
- `val_size`, number of images to use for validation
- `crop_size`, crop size

**Training with IBNN (`lite` or `ibnn`) should be done with a GPU, [SEE THIS FOR REFERENCE](#training-1)**

### Loading a Model

After going through the [setup](#setup) you should be able to start training a model.

Edit [main.py](/src/main.py) to setup loading a saved model

Uncomment line `67`
```python
model = load("model/lite_10_150_50_8_mid_model.pt")
```

You can change the file path, but the path `model/lite_10_150_50_8_mid_model.pt` is for our best trained model.



---

# Our Results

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

### Test with an Image

We tested the model with threshold `0.98`

![Test image](/results/0_test_compare.png)

We can see that even with the limited resources (GPU compute) and what we trained the model on it can predict pretty accurate segments.