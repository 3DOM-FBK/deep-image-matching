import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

import deep_image_matching as dim
from deep_image_matching import matchers
from deep_image_matching.io.h5 import get_features, get_matches
from deep_image_matching.matchers.matcher_base import matcher_loader

has_flexglue = importlib.util.find_spec("flexglue") is not None
needs_flexglue = pytest.mark.skipif(
    not has_flexglue, reason="needs the flexglue package"
)

IMG0, IMG1 = "DSC_6466.jpg", "DSC_6467.jpg"


def run_flexglue(data_dir, **kwargs):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+flexglue",
        "strategy": "bruteforce",
        "tiling": "none",
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
        **kwargs,
    }
    return dim.ImageMatcher(dim.Config(prm)).run()


@pytest.mark.skipif(has_flexglue, reason="the flexglue package is installed")
def test_flexglue_without_package_raises_clear_error():
    with pytest.raises(ImportError, match="github.com/cvg/FlexGlue"):
        matcher_loader(matchers, "flexglue")


@needs_flexglue
def test_flexglue_rotated_image(data_dir):
    # The second image is the first one rotated, so the true matches are known
    image_dir = Path(data_dir) / "images"
    for path in image_dir.iterdir():
        if path.name != IMG0:
            path.unlink()
    image = cv2.imread(str(image_dir / IMG0))
    cv2.imwrite(str(image_dir / IMG1), cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))

    feature_path, match_path = run_flexglue(data_dir)

    matches = get_matches(match_path, IMG0, IMG1)
    kpts0 = get_features(feature_path, IMG0)["keypoints"][matches[:, 0]]
    kpts1 = get_features(feature_path, IMG1)["keypoints"][matches[:, 1]]
    expected = np.stack([image.shape[0] - 1 - kpts0[:, 1], kpts0[:, 0]], axis=-1)
    errors = np.linalg.norm(kpts1 - expected, axis=-1)
    assert len(matches) > 100
    assert np.mean(errors < 3) > 0.95


@needs_flexglue
def test_flexglue_tiling(data_dir):
    (Path(data_dir) / "images" / "DSC_6468.jpg").unlink()
    config_file = Path(data_dir) / "config.yaml"
    config_file.write_text("general:\n  tile_size: [400, 300]\n")

    feature_path, match_path = run_flexglue(
        data_dir, tiling="preselection", config_file=config_file
    )

    matches = get_matches(match_path, IMG0, IMG1)
    assert len(matches) > 100
    for col, name in enumerate((IMG0, IMG1)):
        assert matches[:, col].max() < len(
            get_features(feature_path, name)["keypoints"]
        )
