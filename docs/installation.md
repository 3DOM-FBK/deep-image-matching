# Installation

## Requirements

Deep-image-matching requires `Python 3.11` to `3.13` (Python 3.14 is not supported yet, because the locked PyTorch has no wheels for it). It is strongly recommended to have a NVIDIA GPU with at least 8GB of memory for optimal performance with deep learning models.

All the dependencies are listed in the `pyproject.toml` file and managed with `uv.lock`.

## Installation with uv (Recommended)

[uv](https://docs.astral.sh/uv/) creates the environment and installs the locked dependencies in one command:

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/3DOM-FBK/deep-image-matching.git
cd deep-image-matching

# Create .venv and install DIM (editable) with its locked dependencies
uv sync --python 3.12
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

!!! warning
    Pass `--python 3.12` (or 3.11 or 3.13), or write the version in a `.python-version` file. Without it, uv may pick a newer Python installed on your system (e.g. 3.14) and fail with `torch only has wheels with the following Python ABI tags: cp311, cp312, cp313`.

`uv sync` installs the package in editable mode with its runtime dependencies, including `pycolmap` (4.2 or newer, required for the 3D reconstruction).

### Optional dependencies

Optional dependencies are *extras*, selected with `--extra`. The tools for working on the code is a dependency *group*, selected with `--group`:

| What | Command |
|---|---|
| DIM and its runtime dependencies only | `uv sync` |
| Add pydegensac (DEGENSAC geometric verification) | `uv sync --extra degensac` |
| Add the dependencies of the SE2-LoFTR matcher | `uv sync --extra se2loftr` |
| Several extras, or all of them | `uv sync --extra degensac --extra se2loftr`, `uv sync --all-extras` |
| Development tools: pytest, ruff, ipykernel, pre-commit, mkdocs and pydegensac (group `dev`) | `uv sync --group dev` |

`uv sync` makes the environment match exactly what you ask for: a later `uv sync` with different options removes the packages installed before. Repeat the options, or use `uv sync --inexact` to keep them.

The extras have these roles:

- `degensac`: [pydegensac](https://github.com/ducha-aiki/pydegensac). Without it, deep-image-matching uses MAGSAC from OpenCV (the default `geom_verification`), and a request for `PYDEGENSAC` falls back to MAGSAC with a warning.
- `se2loftr`: `e2cnn` and `yacs`, needed only by the SE2-LoFTR matcher.
- [FlexGlue](https://github.com/cvg/FlexGlue), needed only by the `superpoint+flexglue` pipeline, is not on PyPI and therefore not an extra. Install it in the environment of DIM with `uv pip install git+https://github.com/cvg/FlexGlue.git`. The next `uv sync` removes it, unless it is run with `--inexact`. The weights (about 570 MB) are downloaded at the first use. They contain the DINOv3 backbone, which has [its own license](https://github.com/cvg/FlexGlue/blob/main/DINOv3_LICENSE.md).
- The `dev` group is not part of the published package: it only exists in a clone of the repository.

### Using DIM from another project

To install DIM without cloning it, from another environment:

```bash
uv pip install "deep-image-matching[degensac] @ git+https://github.com/3DOM-FBK/deep-image-matching.git"
```

This does not use `uv.lock`, so the dependency versions may differ from the tested ones.

### Verify the installation

To verify that deep-image-matching is correctly installed, you can try to import the package in a Python shell:

```python
import deep_image_matching as dim
```

To test most of the functionality, install the development tools and run the tests (tests that need a CUDA GPU are skipped without one):

```bash
uv sync --python 3.12 --group dev
uv run pytest tests
```

<details>
<summary>Why uv?</summary>

DIM uses <a href="https://docs.astral.sh/uv/">uv</a> instead of conda/pip because it resolves and installs dependencies much faster, and <code>uv.lock</code> gives reproducible environments across machines and operating systems, with Python version and virtual environment management built in.

</details>

## Conda/pip installation

If you have any issue with uv, you prefer to have a global installation of DIM, or you have any other problem with the installation, you can use conda/mamba to create an environment and install DIM from source using pip:

```bash
git clone https://github.com/3DOM-FBK/deep-image-matching.git
cd deep-image-matching

conda create -n deep-image-matching python=3.12
conda activate deep-image-matching
pip install -e .            # or, with extras: pip install -e ".[degensac]"
```

With pip, the locked versions in `uv.lock` are not used and the development tools are not installed (`pip install pytest` to run the tests).

## Docker Installation

For Docker installation, see the [Docker Installation](#using-docker) section below.

## Notes and troubleshooting

#### Pytorch

If you run into any troubles installing Pytorch (and its related packages, such as Kornia), please check the official website ([https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)) and follow the instructions for your system and CUDA architecture. Then, try to install again deep-image-matching.

#### Pydegensac and SE2-LoFTR

Both are optional (see [Optional dependencies](#optional-dependencies)). pydegensac 0.3.1 and newer have wheels for Python 3.8 to 3.15 on Linux, macOS and Windows; only the old 0.1.x releases required Python 3.11 or older. Selecting the `se2loftr` pipeline without its extra raises an error that names the extra.

#### Pycolmap

Deep-image-matching uses [pycolmap](https://github.com/colmap/pycolmap) (4.2 or newer), which is installed by default on Linux, macOS and Windows. It automates the 3D reconstruction (without the need to use COLMAP by GUI or CLI) and creates the cameras from EXIF metadata in the COLMAP database. If you have any issue with the pip package, install it following the [official instructions](https://colmap.github.io/pycolmap/index.html).

## Using Docker

The Docker image contains the locked dependencies only; the repository is mounted into the container, so the code you run and test is the code you are editing, and edits apply without rebuilding. The image is based on `python:3.12-slim` and does not include CUDA: the PyTorch wheels bring their own CUDA libraries, so on a GPU machine only the NVIDIA driver (and, on Linux, the NVIDIA Container Toolkit) is needed on the host.

### Quick start

```bash
git clone https://github.com/3DOM-FBK/deep-image-matching.git && cd deep-image-matching
cp .env.example .env          # set UID/GID (id -u, id -g) and DATA_DIR
mkdir -p data                 # or point DATA_DIR at an existing folder with your datasets
docker compose build          # the first time it downloads PyTorch, a few minutes

docker compose run --rm dim                                   # shell in the container (CPU)
docker compose run --rm dim pytest                            # tests (CPU)
docker compose run --rm dim python -m deep_image_matching --dir /data/my_images --pipeline superpoint+lightglue
```

There are two services with the same image: `dim` (CPU) and `dim-gpu` (NVIDIA GPU, see below). Use `dim-gpu` instead of `dim` in the commands above to run on the GPU.

Inside the container the repository is at `/workspace` and your data at `/data`. Files written there stay on the host.

### NVIDIA GPU

Run the `dim-gpu` service instead of `dim`:

```bash
docker compose run --rm dim-gpu pytest
docker compose run --rm dim-gpu python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It needs the NVIDIA driver on the host and, on Linux, the NVIDIA Container Toolkit (on Windows: Docker Desktop with WSL2; run everything inside the WSL distribution). Tests marked `gpu` fail instead of being skipped when the GPU is not visible (`DIM_REQUIRE_GPU=1`). Compose cannot fall back to the CPU automatically: on a machine without a GPU, `dim-gpu` fails to start with `no known GPU vendor found` or `could not select device driver`, so use `dim` there. The same image is used by both services.

### Running on a remote GPU machine

To use a GPU workstation from your laptop, update the branch on the workstation and run Docker Compose there over SSH:

```bash
ssh workstation "cd deep-image-matching && git fetch && git switch my-branch && git pull && docker compose run --rm -T dim-gpu pytest"
```

(`-T` disables the terminal, which is not available in a non-interactive SSH command.) The repository and the data are bind-mounted on the machine where Docker runs, so they have to be there. A remote Docker context (`docker context create ... --docker host=ssh://...`) only works if the repository has the same absolute path on both machines, because Compose sends the local path to the remote daemon.

### Settings

All are set in `.env` (see `.env.example`) or in the shell for one command.

| Variable | Used at | Default | Meaning |
|---|---|---|---|
| `UID`, `GID` | build | 1000 | host user, so that files in the mounts belong to you |
| `DATA_DIR` | run | `./data` | datasets, mounted at `/data`; the folder must exist |
| `TORCH_CACHE` | run | `torch-cache` | model weights: a Docker volume name, or the path of an existing host folder |
| `SYNC_ARGS` | build | `--group dev --extra degensac` | dependencies in the image, as arguments of `uv sync` |
| `PYTHON_VERSION` | build | `3.12` | Python version of the image |

Rebuild (`docker compose build`) after changing `pyproject.toml`, `uv.lock`, the Dockerfile or a build setting. Nothing to do after editing the code, the data or the run settings. Run `python`, `pytest` and the other tools directly in the container; do not use `uv sync` there, since the environment is built into the image.

### Docker troubleshooting

#### Linux

On Linux you may face some issues when running the container on the GPU.

1. If you get the following error.

   ```bash
   docker: Error response from daemon: failed to create task for container: failed to create shim task: OCI runtime create failed: runc create failed: unable to start container process: error during container init: error running hook #0: error running hook: exit status 1, stdout: , stderr: Auto-detected mode as 'legacy'
   nvidia-container-cli: initialization error: load library failed: libnvidia-ml.so.1: cannot open shared object file: no such file or directory: unknown.
   ```

   Try running the docker commands with `sudo`, or add your user to the `docker` group.

2. If you get the following error.

   ```bash
   docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]].
   ```

   You need the NVIDIA Container Toolkit. Install it following the [official documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html#installing-on-ubuntu-and-debian), then register it with Docker and restart it:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

3. If you get `bind source path does not exist`, create the folder set in `DATA_DIR` (`mkdir -p data`).
