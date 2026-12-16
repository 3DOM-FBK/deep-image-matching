<div align="center">

[![Static Badge](https://img.shields.io/badge/Matches_for-COLMAP-red)](https://github.com/colmap/colmap) [![Static Badge](https://img.shields.io/badge/Matches_for-OpenMVG-red)](https://github.com/openMVG/openMVG) [![Static Badge](https://img.shields.io/badge/Matches_for-MICMAC-red)](https://github.com/micmacIGN/micmac) ![Static Badge](https://img.shields.io/badge/Matches_for-Metashape-red)

[![Static Badge](https://img.shields.io/badge/Powered_by-Kornia-green)](https://github.com/kornia/kornia) [![Static Badge](https://img.shields.io/badge/Powered_by-hloc-green)](https://github.com/cvg/Hierarchical-Localization) [![GitHub Release](https://img.shields.io/github/v/release/3DOM-FBK/deep-image-matching)](https://github.com/3DOM-FBK/deep-image-matching/releases) [![Static Badge](https://img.shields.io/badge/docs-DeepImageMatcher-blue)](https://3dom-fbk.github.io/deep-image-matching/)

</div>

# DEEP-IMAGE-MATCHING

| SIFT                                                  | DISK                                                    | IMAGES ORIENTATION                                        | DENSE WITH ROMA                                     |
| ----------------------------------------------------- | ------------------------------------------------------- | --------------------------------------------------------- | --------------------------------------------------- |
| <img src='docs/assets/matches_sift.gif' height="100"> | <img src='docs/assets/matches_joined.gif' height="100"> | <img src='docs/assets/orientation_deep.gif' height="100"> | <img src='docs/assets/roma_dense.gif' height="100"> |

Multiview matcher for SfM software. It supports deep-learning and hand-crafted local features and matchers, and exports keypoints and matches to a COLMAP database, to Agisoft Metashape (Bundler format), OpenMVG and MicMac. Feel free to collaborate!

Documentation: <https://3dom-fbk.github.io/deep-image-matching/> (updated for the master branch).

**`deep-image-matching` is under active development**; if you find a bug, please open an issue. **For the licence of each local feature and matcher, refer to the authors' original projects.**

Key features:

- Multiview matching, with graph-based clustering
- Large format images (tiling)
- State-of-the-art deep-learning and hand-crafted features
- Support for rotated images (upright rotation, rotation-invariant pipelines)
- Image retrieval with deep-learning local features
- Compatibility with several SfM software; SfM can also be run directly in DIM with pycolmap

### Supported Extractors

| Algorithm       | Year | Paper link   | Github link | Notes |
| ---------       | ---- | -----------   | ---------- | ----- |
| RIPE            | 2025 | [link](https://arxiv.org/abs/2507.04839) | [link](https://github.com/fraunhoferhhi/RIPE) | supported |
| RDD sparse      | 2025 | [link](https://arxiv.org/abs/2505.08013) | [link](https://github.com/xtcpete/rdd) | supported |
| LiftFeat        | 2025 | [link](https://www.arxiv.org/abs/2505.03422) | [link](https://github.com/lyp-deeplearning/LiftFeat) | supported |
| XFeat           | 2024 | [link](https://arxiv.org/abs/2404.19174) | [link](https://github.com/verlab/accelerated_features) | supported |
| DeDoDe          | 2024 | [link](https://arxiv.org/abs/2308.08479) | [link](https://github.com/Parskatt/DeDoDe) | only GPU  |
| ALIKED          | 2023 | [link](https://arxiv.org/pdf/2304.03608) | [link](https://github.com/Shiaoming/ALIKED) | **default** (`aliked+lightglue`), BSD-3 |
| DISK            | 2020 | [link](https://arxiv.org/abs/2006.13566) | [link](https://github.com/cvlab-epfl/disk) | supported |
| SuperPoint      | 2018 | [link](https://arxiv.org/abs/1712.07629) | [link](https://github.com/magicleap/SuperPointPretrainedNetwork) | supported |
| SuperPoint-open | 2018 | [link](https://arxiv.org/abs/1712.07629) | [link](https://github.com/rpautrat/SuperPoint) | open-source (MIT) SuperPoint |
| SIFT            | 2004 | [link](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html) | [link](https://www.cs.ubc.ca/~lsigal/425_2024W1/ijcv04.pdf) | from OpenCV |
| ORB             | 2011 | [link](https://ieeexplore.ieee.org/document/6126544) | [link](https://docs.opencv.org/4.x/d1/d89/tutorial_py_orb.html) | from OpenCV |


### Supported Matchers

| Algorithm | Year | Paper link | Github link | Notes |
| --------- | ---- | ----------- | ---------- | ----- |
| LightGlue | 2023 | [link](https://arxiv.org/pdf/2306.13643) | [link](https://github.com/cvg/LightGlue) | with SuperPoint, DISK, and ALIKED; `superpoint+lightglue_pair` also tries 4 image rotations |
| LighterGlue | 2023 | [link](https://arxiv.org/pdf/2306.13643) | [link](https://github.com/cvg/LightGlue) | with XFeat |
| RoMa | 2023 | [link](https://arxiv.org/abs/2305.15404) | [link](https://github.com/Parskatt/RoMa) | dense |
| SE2-LoFTR | 2022 | [link](https://arxiv.org/abs/2204.10144) | - | rotation-invariant LoFTR; needs the `se2loftr` extra |
| SRIF | - | - | - | rotation-invariant, runs the SRIF executable; needs the `degensac` extra |
| Nearest Neighbor | - | - | - | from Kornia |

Older pipelines (LoFTR, KeyNet+HardNet) still work but are deprecated and may be removed in a future release.

> **SuperGlue has been removed** (version after 2.1.0): it is replaced by [LightGlue](https://github.com/cvg/LightGlue), a more recent and better matcher (faster, with the same SuperPoint features), and its non-commercial licence was incompatible with the rest of the package. Use `aliked+lightglue` (the new default and recommended pipeline) or `superpoint+lightglue` instead of `superpoint+superglue`.

### Supported SfM software

- [COLMAP](https://github.com/colmap/colmap)
- [OpenMVG](https://github.com/openMVG/openMVG)
- [MicMac](https://github.com/micmacIGN/micmac)
- [Agisoft Metashape](https://www.agisoft.com/)
- any software that reads the Bundler format

## Colab demo and notebooks

Want to run on a sample dataset? ➡️ [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/3DOM-FBK/deep-image-matching/blob/master/notebooks/colab_run_from_bash_example.ipynb)

Want to run on your images? ➡️ [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/3DOM-FBK/deep-image-matching/blob/master/notebooks/colab_run_from_bash_custom_images.ipynb)

DIM can be used from the command line or as a Python library. Quick examples:

- `demo.py` - Simple script demonstrating the basic workflow
- `demo.ipynb` - Interactive notebook version of the demo
- `notebooks/sfm_pipeline.ipynb` - Complete SfM pipeline with detailed explanations

## Local Installation

Deep-image-matching requires **Python 3.11 to 3.13** (Python 3.14 is not supported yet, because the locked PyTorch has no wheels for it). We recommend [uv](https://docs.astral.sh/uv/), which creates the environment and installs the locked dependencies in one command:

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/3DOM-FBK/deep-image-matching.git
cd deep-image-matching

# Create .venv and install DIM (editable) with its locked dependencies
uv sync --python 3.12
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

Pass `--python 3.12` (or 3.11 or 3.13): without it uv may pick a newer Python installed on your system, and the installation fails with "torch only has wheels with ABI tags cp311, cp312, cp313". Alternatively, write the version in a `.python-version` file.

`uv sync` installs DIM and its runtime dependencies, including `pycolmap` (4.2 or newer). Optional dependencies are extras; the tools for working on the code are a dependency group:

| What | Command |
|---|---|
| DIM and its runtime dependencies only | `uv sync` |
| Add pydegensac (DEGENSAC geometric verification) | `uv sync --extra degensac` |
| Development tools: pytest, ruff, ipykernel, pre-commit, mkdocs and pydegensac (group `dev`) | `uv sync --group dev` |

`uv sync` makes the environment match exactly what you ask for, so a later `uv sync` with different options removes the packages installed before. Use `uv sync --inexact` to keep them, or repeat the options.

To use DIM from another project, without cloning it, install it with extras in the same way: `uv pip install "deep-image-matching[degensac] @ git+https://github.com/3DOM-FBK/deep-image-matching.git"`. This does not use the lock file, so the dependency versions may differ from the tested ones.

- pycolmap: if you have any issues, install it following the official instructions [here](https://colmap.github.io/pycolmap/index.html).
- pydegensac is optional. The default geometric verification is MAGSAC (OpenCV); `PYDEGENSAC` falls back to it with a warning when the extra is missing.

To verify that deep-image-matching is correctly installed, you can try to import the package in a Python shell:

```python
import deep_image_matching as dim
```

To run the tests (the ones that need a CUDA GPU are skipped without one):

```bash
uv sync --python 3.12 --group dev
uv run pytest
```

For more information, check the [documentation](https://3dom-fbk.github.io/deep-image-matching/installation/).

### Conda/pip installation

If you prefer conda or a global installation, create an environment and install DIM from source with pip:

```bash
git clone https://github.com/3DOM-FBK/deep-image-matching.git
cd deep-image-matching

conda create -n deep-image-matching python=3.12
conda activate deep-image-matching
pip install -e .            # or, with extras: pip install -e ".[degensac]"
```

With pip, the locked versions in `uv.lock` are not used and the development tools are not installed (`pip install pytest` to run the tests).

### Docker Installation

Environment image and compose files for CPU and NVIDIA GPU: see [Using Docker](https://3dom-fbk.github.io/deep-image-matching/installation/#using-docker) in the documentation.

## Usage instructions

### Quick start with the demo

The default pipeline is **`aliked+lightglue`** (ALIKED features matched with LightGlue); `--pipeline` can be omitted. `demo.py` (and the equivalent `demo.ipynb`) runs the complete pipeline, from feature extraction to 3D reconstruction, on the example dataset:

```bash
python demo.py --dir assets/example_cyprus --pipeline aliked+lightglue
```

### Command Line Interface

Use the following command to see all the available options from the CLI:

```bash
python -m deep_image_matching --help
```

For example, to run the matching with SuperPoint and LightGlue on the example_cyprus dataset:

```bash
python -m deep_image_matching --dir assets/example_cyprus --pipeline aliked+lightglue
```

The `--dir` parameter defines the processing directory, where all the results are saved. It must contain a subfolder named **images** with the images to process. Use `--gpu <index>` to choose a GPU (default: GPU 0 if available, otherwise CPU). For images rotated by multiples of 90°, try `--pipeline superpoint+lightglue_pair`.

### Library usage

DIM can also be used as a Python library: see `notebooks/sfm_pipeline.ipynb` for the complete SfM pipeline and the [documentation](https://3dom-fbk.github.io/deep-image-matching/getting_started) for options and configurations.

## Advanced usage

See the [documentation](https://3dom-fbk.github.io/deep-image-matching/) and the `scripts` directory.

### Merging databases with different local features

To run the matching with different local features or matchers and merge the results, use `scripts/join_databases.py` to merge the COLMAP databases.

```bash
python scripts/join_databases.py --help
python scripts/join_databases.py --input path/to/dir/with/databases --output path/to/output/dir
```

### Exporting the solution to Metashape

Suggested solution: run SfM directly in Metashape with the 2D observations extracted by DIM. Use `scripts/export_to_bundler.py` to create a fake Bundler file; in Metashape import the images and the camera poses from that file, select all images, reset the alignment, then right-click and align the selected cameras (see [issue #94](https://github.com/3DOM-FBK/deep-image-matching/issues/94)).

Other solutions:

- Import a Bundler export from the Metashape GUI (File → Import → Import Cameras), selecting the Bundler file (e.g. `bundler.out`) and the image list (e.g. `bundler_list.txt`).
- `scripts/export_to_metashape.py` creates a Metashape project from a reconstruction in Bundler format. It needs Metashape as a Python module and a valid licence, see [franioli/metashape](https://github.com/franioli/metashape).

## How to contribute

Contributions are welcome: see the [contributing guidelines](./CONTRIBUTING.md).

## To Do List

Planned features and improvements: see the [TODO list and roadmap](plans/README.md).

## References

If you find the repository useful for your work consider citing the papers:

```bibtex
@article{morelli2024_deep_image_matching,
  AUTHOR = {Morelli, L. and Ioli, F. and Maiwald, F. and Mazzacca, G. and Menna, F. and Remondino, F.},
  TITLE = {DEEP-IMAGE-MATCHING: A TOOLBOX FOR MULTIVIEW IMAGE MATCHING OF COMPLEX SCENARIOS},
  JOURNAL = {The International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences},
  VOLUME = {XLVIII-2/W4-2024},
  YEAR = {2024},
  PAGES = {309--316},
  DOI = {10.5194/isprs-archives-XLVIII-2-W4-2024-309-2024}
}
```

```bibtex
@article{morelli2022photogrammetry,
  title={PHOTOGRAMMETRY NOW AND THEN--FROM HAND-CRAFTED TO DEEP-LEARNING TIE POINTS--},
  author={Morelli, Luca and Bellavia, Fabio and Menna, Fabio and Remondino, Fabio},
  journal={The International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences},
  volume={48},
  pages={163--170},
  year={2022},
  publisher={Copernicus GmbH}
}
```

```bibtex
@article{ioli2024,
  title={Deep Learning Low-cost Photogrammetry for 4D Short-term Glacier
Dynamics Monitoring},
  author={Ioli, Francesco and Dematteis, Nicolò and Giordan, Daniele and Nex, Francesco and Pinto Livio},
  journal={PFG – Journal of Photogrammetry, Remote Sensing and Geoinformation Science},
  year={2024},
  DOI = {10.1007/s41064-023-00272-w}
}
```

Depending on the options used, consider citing the corresponding work of:

- [KORNIA](https://github.com/kornia/kornia)
- [HLOC](https://github.com/cvg/Hierarchical-Localization)
- [COLMAP](https://github.com/colmap/colmap)
- [OpenMVG](https://github.com/openMVG/openMVG)
- [MICMAC](https://github.com/micmacIGN/micmac)
- used local features and matchers
