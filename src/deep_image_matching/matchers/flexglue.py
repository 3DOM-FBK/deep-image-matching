from collections import OrderedDict
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window

from .matcher_base import FeaturesDict, MatcherBase

try:
    from flexglue import FlexGlue
    from flexglue.utils import pack_matches
except ImportError as err:
    raise ImportError(
        "The FlexGlue matcher needs the 'flexglue' package, which is not on PyPI: "
        "pip install git+https://github.com/cvg/FlexGlue.git"
    ) from err


class FlexGlueMatcher(MatcherBase):
    """
    Match the keypoints of two images with FlexGlue in its sparse mode, which returns
    mutual nearest neighbors between the keypoints.

    FlexGlue computes its own descriptors from the images, so only the keypoints of the
    local features are used.
    """

    _default_conf = {
        "n_layers": 9,  # number of transformer layers, fewer is faster
        "filter_threshold": 0.1,  # match threshold
        "max_distance_px": 3.0,  # maximum distance between mutual nearest neighbors, in pixels of the 512x512 input
        "min_covisibility": 0.0,  # reject image pairs below this covisibility score
    }
    required_inputs = []
    min_matches = 20
    max_feat_no_tiling = 200000
    tile_margin = 32  # pixels added around the keypoints of a tile
    cache_size = 16  # number of described images (or tiles) kept in memory

    def __init__(self, config) -> None:
        """Initializes a FlexGlueMatcher"""
        super().__init__(config)

        cfg = {k: self.config["matcher"][k] for k in self._default_conf}
        mp = "float16" if self._device.type == "cuda" else None
        self._matcher = FlexGlue(mp=mp, **cfg).eval().to(self._device)
        self._images = None
        self._by_tile = False
        self._cache = OrderedDict()

    def match(
        self, feature_path: Path, matches_path: Path, img0: Path, img1: Path, **kwargs
    ):
        # _match_pairs receives only the features, but FlexGlue also needs the images
        self._images = (Path(img0), Path(img1))
        return super().match(feature_path, matches_path, img0, img1, **kwargs)

    def _match_by_tile(self, *args, **kwargs) -> np.ndarray:
        self._by_tile = True
        try:
            return super()._match_by_tile(*args, **kwargs)
        finally:
            self._by_tile = False

    @torch.no_grad()
    def _match_pairs(self, feats0: FeaturesDict, feats1: FeaturesDict) -> np.ndarray:
        kpts0, kpts1 = feats0["keypoints"], feats1["keypoints"]
        if len(kpts0) == 0 or len(kpts1) == 0:
            return np.empty((0, 2), dtype=np.int64)

        data0 = self._describe(self._images[0], kpts0)
        data1 = self._describe(self._images[1], kpts1)
        pred = pack_matches(self._matcher.match(data0, data1, sparse=True))

        return pred["matches"][0].cpu().numpy()

    def _describe(self, path: Path, kpts: np.ndarray) -> dict:
        """Compute the dense features of an image and the descriptors of its keypoints."""
        # FlexGlue resizes its input to 512x512, so describe only the part of the image
        # covered by the keypoints when matching by tile
        window = self._keypoints_window(kpts) if self._by_tile else None
        key = (path, window, len(kpts))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        image, origin = load_image(path, window)
        # FlexGlue puts the origin at the corner of the first pixel, not at its center
        kpts = torch.from_numpy(kpts - origin + 0.5).float()[None].to(self._device)
        data = self._matcher.descriptor.describe(image.to(self._device), kpts)
        del data["image"]  # used only by the refiner

        self._cache[key] = data
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return data

    def _keypoints_window(self, kpts: np.ndarray) -> tuple[int, int, int, int]:
        """Bounding box (x0, y0, x1, y1) of the keypoints, with a margin."""
        x0, y0 = np.floor(kpts.min(axis=0)).astype(int) - self.tile_margin
        x1, y1 = np.ceil(kpts.max(axis=0)).astype(int) + 1 + self.tile_margin
        return int(x0), int(y0), int(x1), int(y1)


def load_image(
    path: Path, window: tuple[int, int, int, int] | None = None
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Load an image, or a window of it, as a (3, H, W) tensor in [0, 1].

    The image is read with rasterio as in the feature extraction, so that the EXIF
    orientation is ignored in both.

    Returns:
        The image and the (x, y) origin of the window in the full image.
    """
    with rasterio.open(str(path)) as src:
        x0, y0, x1, y1 = window or (0, 0, src.width, src.height)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, src.width), min(y1, src.height)
        bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        image = src.read(bands, window=Window(x0, y0, x1 - x0, y1 - y0))
    scale = np.iinfo(image.dtype).max if image.dtype.kind in "iu" else 255.0
    image = torch.from_numpy(image.astype(np.float32) / scale)
    return image, np.array([x0, y0], dtype=np.float32)
