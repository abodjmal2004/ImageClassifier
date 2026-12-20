from pathlib import Path

import joblib
import numpy as np
import pytest
from PIL import Image
from sklearn.svm import SVC

from predict import predict_image
from utils import load_image


def test_predict_writes_preview_for_bundled_model(tmp_path: Path) -> None:
    image_size = (6, 6)
    samples = []
    for value in (0, 20, 230, 255):
        image = tmp_path / f"sample-{value}.png"
        Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(image)
        samples.append(load_image(image, image_size).ravel())

    model = SVC(kernel="linear").fit(samples, [0, 0, 1, 1])
    bundle = tmp_path / "model.joblib"
    joblib.dump({"model": model, "categories": ["dark", "light"], "image_size": image_size}, bundle)
    preview = tmp_path / "results" / "preview.png"

    result = predict_image(tmp_path / "sample-230.png", bundle, preview)

    assert result["prediction"] == "light"
    with Image.open(preview) as rendered:
        assert rendered.format == "PNG"
        rendered.verify()


def test_missing_model_explains_how_to_train(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Run train.py before predicting"):
        predict_image(tmp_path / "input.png", tmp_path / "missing.joblib", tmp_path / "out.png")
