from pathlib import Path

import pytest
import yaml

import deep_image_matching as dim

# def run_pipeline(cmd, verbose: bool = False) -> None:
#     # Run the script using subprocess
#     process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
#     stdout, stderr = process.communicate()

#     if verbose:
#         print(stdout.decode("utf-8"))

#     # Check if the process exited successfully (return code 0)
#     assert process.returncode == 0, f"Script execution failed with error: {stderr.decode('utf-8')}"


# @pytest.fixture
# def script():
#     return (Path(__file__).parents[1] / "main.py").resolve()


@pytest.fixture
def config_file_tiling(data_dir):
    config = {"general": {"tile_size": (400, 300)}}
    config_file = Path(data_dir) / "config.yaml"
    return create_config_file(config, config_file)


def create_config_file(config: dict, path: Path) -> Path:
    def tuple_representer(dumper, data):
        return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)

    yaml.add_representer(tuple, tuple_representer)

    with open(path, "w") as f:
        yaml.dump(config, f)
        return Path(path)


# Test matching strategies
def test_sp_lg_bruteforce(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "bruteforce",
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


def test_sp_lg_sequential(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


def test_sp_lg_matching_lowres(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "matching_lowres",
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


# Test using a custom configuration file
def test_sp_lg_custom_config(data_dir):
    config = {
        "extractor": {
            "name": "superpoint",
            "max_keypoints": 1000,
        }
    }
    config_file = Path(__file__).parents[1] / "temp.yaml"
    config_file = create_config_file(config, config_file)
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "config_file": config_file,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()
    config_file.unlink()


# Test pycolmap reconstruction
def test_pycolmap(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": False,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    dim.io.export_to_colmap(
        img_dir=config.general["image_dir"],
        feature_path=feature_path,
        match_path=match_path,
        database_path=config.general["output_dir"] / "database.db",
        camera_config_path=config.general["camera_options"],
    )
    model = dim.reconstruction.incremental_reconstruction(
        database_path=config.general["output_dir"] / "database.db",
        sfm_dir=config.general["output_dir"],
        image_dir=config.general["image_dir"],
        refine_intrinsics=False,
    )
    assert feature_path.exists()
    assert match_path.exists()
    assert model is not None


# Test Quality
def test_sp_lg_quality_medium(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


# Test tiling
def test_tiling_preselection(data_dir, config_file_tiling):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "tiling": "preselection",
        "config_file": config_file_tiling,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()
    config_file_tiling.unlink()


def test_tiling_grid(data_dir, config_file_tiling):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "tiling": "grid",
        "config_file": config_file_tiling,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()
    config_file_tiling.unlink()


def test_loftr_tiling(data_dir, config_file_tiling):
    prm = {
        "dir": data_dir,
        "pipeline": "loftr",
        "strategy": "sequential",
        "overlap": 1,
        "tiling": "preselection",
        "config_file": config_file_tiling,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


def test_tiling_exhaustive(data_dir, config_file_tiling):
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "tiling": "exhaustive",
        "config_file": config_file_tiling,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()
    config_file_tiling.unlink()


# Test different matching methods with sequential strategy (faster)
def test_disk_lg(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "disk+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


def test_aliked_lg(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "aliked+lightglue",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


def test_orb(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "orb+kornia_matcher",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


def test_sift(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "sift+kornia_matcher",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


def test_keynet(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "keynetaffnethardnet+kornia_matcher",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


@pytest.mark.gpu
def test_dedode_nn(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "dedode+kornia_matcher",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


# Test semi-dense matchers
def test_loftr(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "loftr",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


@pytest.mark.gpu
def test_roma(data_dir):
    prm = {
        "dir": data_dir,
        "pipeline": "roma",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


@pytest.mark.gpu
def test_roma_tiling(data_dir, config_file_tiling):
    prm = {
        "dir": data_dir,
        "pipeline": "roma",
        "strategy": "sequential",
        "overlap": 1,
        "tiling": "preselection",
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()
    config_file_tiling.unlink()


def test_se2loftr_without_extra_raises_clear_error():
    import importlib.util

    from deep_image_matching import matchers
    from deep_image_matching.matchers.matcher_base import matcher_loader

    if importlib.util.find_spec("e2cnn") and importlib.util.find_spec("yacs"):
        pytest.skip("the se2loftr extra is installed")
    with pytest.raises(ImportError, match="se2loftr"):
        matcher_loader(matchers, "se2loftr")


@pytest.mark.gpu
def test_se2loftr(data_dir):
    pytest.importorskip("e2cnn", reason="needs the se2loftr extra")
    prm = {
        "dir": data_dir,
        "pipeline": "se2loftr",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


if __name__ == "__main__":
    pytest.main([f"{__file__}"])


# Test rotation-invariant SuperPoint+LightGlue pair matcher
def test_rotate_keypoints_roundtrip() -> None:
    import numpy as np

    from deep_image_matching.matchers.superpoint_lightglue_pair import (
        rotate_image_90,
        rotate_keypoints_90,
        rotate_keypoints_back,
    )

    shape = (6, 10)  # (H, W)
    img = np.zeros(shape, dtype=np.uint8)
    kpt = np.array([[7.0, 2.0]], dtype=np.float32)  # (x, y)
    img[2, 7] = 1
    for k in range(1, 4):
        rot_img = rotate_image_90(img, k)
        rot_kpt = rotate_keypoints_90(kpt, shape, k)
        x, y = rot_kpt[0].astype(int)
        assert rot_img[y, x] == 1  # keypoint follows the pixel
        np.testing.assert_allclose(rotate_keypoints_back(rot_kpt, shape, k), kpt)


def test_sp_lg_pair_bruteforce(data_dir) -> None:
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint+lightglue_pair",
        "strategy": "bruteforce",
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
        "force_cpu": True,
    }
    config = dim.Config(prm)
    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()


def test_superpoint_open_runs_on_current_device(data_dir) -> None:
    """SuperPoint-open must not require CUDA (it used to call .cuda() unconditionally)."""
    prm = {
        "dir": data_dir,
        "pipeline": "superpoint_open+kornia_matcher",
        "strategy": "sequential",
        "overlap": 1,
        "skip_reconstruction": True,
        "graph": False,
        "force": True,
    }
    matcher = dim.ImageMatcher(dim.Config(prm))
    feature_path, match_path = matcher.run()
    assert feature_path.exists()
    assert match_path.exists()
