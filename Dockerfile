# syntax=docker/dockerfile:1
#
# deep-image-matching: an environment image to run and test DIM on the CPU or an
# NVIDIA GPU. It contains the locked dependencies (uv.lock) and nothing else: the
# repository is bind-mounted at /workspace when the container runs (see
# docker-compose.yml), so the code in the container is always the code you are
# editing, and the tests run in the container, where a GPU is visible. The CUDA
# libraries come with the PyPI torch wheels; only the NVIDIA driver on the host is
# needed. Details: docs/installation.md.

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.13.5

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm

# Arguments of `uv sync` for the environment: dependency groups and extras of
# pyproject.toml. Add `--extra se2loftr` for the deprecated SE2-LoFTR matcher.
ARG SYNC_ARGS="--group dev --extra degensac"
# Host user, so that files written to the bind mounts belong to you.
ARG UID=1000
ARG GID=1000

# Shared libraries needed by opencv-python.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

RUN (getent group "${GID}" || groupadd -g "${GID}" app) && \
    useradd -m -u "${UID}" -g "${GID}" -s /bin/bash app && \
    mkdir -p /opt/venv /workspace /home/app/.cache/torch && \
    chown -R "${UID}:${GID}" /opt/venv /workspace /home/app

COPY --from=uv /uv /usr/local/bin/uv

# UV_NO_SYNC: `uv run` uses the environment as it is instead of syncing it.
# PYTHONPATH: DIM is imported from the mounted repository, it is not installed.
# TORCH_HOME: where the model weights are downloaded (a volume in the compose file).
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH} \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_SYNC=1 \
    UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/src \
    TORCH_HOME=/home/app/.cache/torch

USER app
WORKDIR /workspace

COPY --chown=app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project ${SYNC_ARGS} && \
    python -c "import torch, kornia, cv2, pycolmap; print('torch', torch.__version__, '| pycolmap', pycolmap.__version__)"

CMD ["bash"]
