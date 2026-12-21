from pathlib import Path

import pytest
from PIL import Image

from train import build_parser, train


@pytest.mark.parametrize(("folds", "required"), [(2, 6), (3, 5)])
def test_too_few_samples_for_inner_calibration(tmp_path: Path, folds: int, required: int) -> None:
    # The split leaves four per class. The outer folds are possible, but
    # the smallest training fold has only two examples of one class.
    for category in ("cat", "dog"):
        folder = tmp_path / category
        folder.mkdir()
        for i in range(5):
            Image.new("RGB", (8, 8), (i, 64, 0)).save(folder / f"{i}.png")
    args = build_parser().parse_args(
        ["--data-dir", str(tmp_path), "--quick", "--cv", str(folds)]
    )
    with pytest.raises(ValueError, match=rf"calibration.*at least {required} training images"):
        train(args)
