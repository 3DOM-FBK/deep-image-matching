import inspect

import numpy as np
import pytest

from deep_image_matching import GeometricVerification
from deep_image_matching.config import conf_general
from deep_image_matching.matchers.matcher_base import gv_threshold_scale
from deep_image_matching.utils.geometric_verification import geometric_verification


@pytest.fixture
def tie_points():
    # Create two numpy array with shape (100, 2)
    rng = np.random.default_rng(12345)
    kpts0 = rng.random((100, 2))
    kpts1 = rng.random((100, 2))

    return kpts0, kpts1


def test_valid_inputs(tie_points):
    kpts0, kpts1 = tie_points
    method = GeometricVerification.PYDEGENSAC
    result = geometric_verification(
        kpts0=kpts0,
        kpts1=kpts1,
        method=method,
    )
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], np.ndarray)
    assert isinstance(result[1], np.ndarray)


def test_valid_method_name(tie_points):
    kpts0, kpts1 = tie_points
    method = "pydegensac"
    result = geometric_verification(
        kpts0=kpts0,
        kpts1=kpts1,
        method=method,
    )
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], np.ndarray)
    assert isinstance(result[1], np.ndarray)


def test_pydegensac_missing_falls_back_to_magsac(tie_points, monkeypatch):
    import importlib

    real_import = importlib.import_module

    def no_pydegensac(name, *args, **kwargs):
        if name == "pydegensac":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", no_pydegensac)
    kpts0, kpts1 = tie_points
    F, mask = geometric_verification(kpts0=kpts0, kpts1=kpts1, method="pydegensac")
    assert mask.dtype == bool and len(mask) == len(kpts0)


def test_invalid_method_name(tie_points):
    kpts0, kpts1 = tie_points
    method = "invalid_method"
    with pytest.raises(ValueError):
        geometric_verification(kpts0=kpts0, kpts1=kpts1, method=method)


@pytest.mark.parametrize(
    "image_size, tile_size, expected",
    [
        (1500, 864, 1),  # smaller than two tiles: the factor must not be 0
        (1500, 1200, 1),
        (1728, 864, 1),
        (4000, 864, 2),
        (8000, 864, 4),
    ],
)
def test_gv_threshold_scale_is_at_least_one(image_size, tile_size, expected):
    assert gv_threshold_scale(image_size, tile_size) == expected


if __name__ == "__main__":
    pytest.main([__file__])


def test_default_method_is_magsac():
    default = inspect.signature(geometric_verification).parameters["method"].default
    assert default == "magsac"
    assert conf_general["geom_verification"] == GeometricVerification.MAGSAC
