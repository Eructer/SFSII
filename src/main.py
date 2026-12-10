from work import (
    run_validation,
    from_scratch,
    load_any,
    segment_image
)

from util import (
    threshold_sweep
)

def test_segmentation(
    test_images: list(str) = [],
    folder_output_path: str = "results/",
    file_name_output_base: str = "test",
    model = None,
    device: str = "cpu",
    threshold: float = 0.989
):
    ind = 0
    for file in test_images:
        arr, pred = segment_image(
            model,
            file,
            out_path=f"{ind}_{file_name_output_base}.png",
            compare=True, 
            n_classes=5,
            tile=512, 
            fg_threshold=threshold,
            instances=True)
        ind += 1

def load(
    path: str = "",
):
    model, cfg = load_any(path)
    return model

def train(
    epochs: int = 10,
    kind: str = "lite",
    save: bool = True,
    bs: int = 1,
    training_size: int = 150,
    val_size: int = 50,
    crop_size: int = 8
):
    model, cfg = from_scratch(
        epochs=epochs,
        kind=kind,
        save=save,
        bs=bs,
        training_size=training_size,
        val_size=val_size,
        crop_size=crop_size
    )

    return model

if __name__ == "__main__":
    # Basic usage

    # Init model and cfg (config) to None(s)
    model = None

    # Loading a saved model from training
    model = load("models/lite_10_150_50_8_mid_model.pt")

    # Train a model, default hyperparameters are ones used in training our best model
    # model = train()

    # List of images from the `filament/test` data folder
    # Example: ["src/data/filament/test/test_images/20210730044930Lh.jpeg", ...]
    test_images = ["src/data/filament/test/test_images/20210730044930Lh.jpeg"]

    if model is None:
        raise ValueError("Model should not be `None`, either load a model or train one")

    # Perform some segmentation predictions
    test_segmentation(
        test_images=test_images,
        model=model,
    )