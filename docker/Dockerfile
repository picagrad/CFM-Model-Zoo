# syntax=docker/dockerfile:1
# CFM-Model-Zoo: a minimal runtime image with PyTorch 2.6.0 (CUDA 12.4), MMCV 2.1.0 with its CUDA ops,
# MMDetection 3.3.0, MMSegmentation 1.2.2 and this library, at the versions the README verifies.
#
#   docker build -t cfm-model-zoo:<version>-cu124 --build-arg ZOO_REF=<tag or commit> - < docker/Dockerfile
#
# Two stages. The build stage compiles MMCV on NVIDIA's CUDA development image and installs everything into
# /opt/venv; the runtime stage copies only that environment (and the Python it runs on) onto NVIDIA's minimal
# CUDA base image, so no compiler, CUDA toolkit or build cache ships. PyTorch's wheels carry their own CUDA
# libraries; the host needs only an NVIDIA driver (docker run --gpus all, or apptainer --nv).
#
# The repository is cloned into /opt/CFM-Model-Zoo (the working directory) and installed editable, so its README,
# scripts and docs are in the image and `git pull` updates it. No weights are included: configs and checkpoints
# download on first use into the mim cache. Mount one:
#   docker run --gpus all -v ~/.cache/mim:/root/.cache/mim ghcr.io/picagrad/cfm-model-zoo:<version>-cu124 python ...
#
# The image contains NVIDIA software from the CUDA base image, under the NVIDIA Deep Learning Container License
# (its text is in the image at /NGC-DL-CONTAINER-LICENSE) and the CUDA EULA. This software contains source code
# provided by NVIDIA Corporation.

ARG CUDA_VERSION=12.4.1
ARG UV_VERSION=0.9.5

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---- build -------------------------------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS build
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install --no-install-recommends -y git ca-certificates build-essential ninja-build && \
    rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv

# uv installs a standalone Python 3.12 under /opt/python and the environment under /opt/venv; both are copied
# to the runtime stage at the same paths, so the venv's interpreter link stays valid.
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1 \
    VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH CUDA_HOME=/usr/local/cuda
RUN uv venv /opt/venv --python 3.12 --seed && \
    uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 && \
    uv pip install setuptools==69.5.1 wheel ninja

# MMCV 2.1.0 with its CUDA ops, built for Turing, Ampere and Hopper (no GPU is needed to build)
ARG MMCV_VERSION=2.1.0
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;9.0"
ARG MAX_JOBS=12
RUN git clone --depth 1 --branch v${MMCV_VERSION} https://github.com/open-mmlab/mmcv.git /tmp/mmcv && \
    cd /tmp/mmcv && \
    MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS=${MAX_JOBS} \
        uv pip install --no-build-isolation . && \
    cd / && rm -rf /tmp/mmcv

# The repository, cloned at ZOO_REF into /opt/CFM-Model-Zoo and installed editable from there, with the verified
# versions, pinned (constraints-pinned.txt)
ARG ZOO_REPO=https://github.com/picagrad/CFM-Model-Zoo.git
ARG ZOO_REF=main
RUN git clone ${ZOO_REPO} /opt/CFM-Model-Zoo && cd /opt/CFM-Model-Zoo && git checkout -B main ${ZOO_REF} && \
    uv pip install mmdet==3.3.0 mmsegmentation==1.2.2 -c constraints-pinned.txt && \
    uv pip install --no-build-isolation -e ".[detection,segmentation]" -c constraints-pinned.txt && \
    cd /

# ---- runtime -----------------------------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu22.04
ARG DEBIAN_FRONTEND=noninteractive
# OpenCV's shared-library needs, and certificates for the mim downloads
RUN apt-get update && \
    apt-get install --no-install-recommends -y libgl1 libglib2.0-0 ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/CFM-Model-Zoo /opt/CFM-Model-Zoo
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1

ARG ZOO_REF=main
ARG VERSION=0.1.1
LABEL org.opencontainers.image.title="cfm-model-zoo" \
      org.opencontainers.image.description="CFM-Model-Zoo: split vision models for compression for machines, on PyTorch 2.6.0 (CUDA 12.4), MMCV 2.1.0, MMDetection 3.3.0 and MMSegmentation 1.2.2" \
      org.opencontainers.image.source="https://github.com/picagrad/CFM-Model-Zoo" \
      org.opencontainers.image.revision="${ZOO_REF}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="LicenseRef-CFM-Model-Zoo-Academic-Use"
# git, so the cloned repo can be updated in place
RUN apt-get update && apt-get install --no-install-recommends -y git && rm -rf /var/lib/apt/lists/*
# the shipped image imports everything, with MMCV's compiled ops
RUN python -c "import mmcv, mmdet, mmseg, cfm_model_zoo; from mmcv.ops import get_compiling_cuda_version as v; \
print('mmcv', mmcv.__version__, 'cuda', v(), 'mmdet', mmdet.__version__, 'mmseg', mmseg.__version__)"
WORKDIR /opt/CFM-Model-Zoo
CMD ["python"]
