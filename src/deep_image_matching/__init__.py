import importlib
import logging
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from pathlib import Path
from time import time

# The version is defined only in pyproject.toml (bump it with `uv version --bump`)
try:
    __version__ = _package_version("deep-image-matching")
except (
    PackageNotFoundError
):  # not installed (e.g., PYTHONPATH): read it from the source tree
    try:
        import tomllib

        _pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        __version__ = tomllib.loads(_pyproject.read_text())["project"]["version"]
    except Exception:
        __version__ = "unknown"

time_dict = OrderedDict()
time_dict["start"] = time()

try:
    importlib.import_module("pycolmap")
    NO_PYCOLMAP = False
except ImportError:
    logging.warning(
        "pycolmap is not installed. Some functionalities will be unavailable. "
        "Use the `skip-reconstruction` parameter to run DIM without reconstruction. "
        "For installing pycolmap, follow the instructions at https://colmap.github.io/pycolmap/index.html."
    )
    NO_PYCOLMAP = True

# Import submodules
from . import (
    extractors,
    graph,
    io,
    matchers,
    thirdparty,
    utils,
    visualization,
)

if not NO_PYCOLMAP:
    # If pycolmap is available, import reconstruction and triangulation module
    from . import reconstruction, triangulation

# Import Config class and constants
from .config import Config
from .constants import *

# Import classes and variables
from .image_matching import ImageMatcher
from .pairs_generator import PairsGenerator
from .parser import parse_cli

print(
    "Deep Image Matching loaded in {:.3f} seconds.".format(time() - time_dict["start"])
)
