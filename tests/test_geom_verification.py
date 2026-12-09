import numpy as np
import pytest

from deep_image_matching import GeometricVerification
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


if __name__ == "__main__":
    pytest.main([__file__])
