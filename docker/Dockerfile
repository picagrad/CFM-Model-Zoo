# syntax=docker/dockerfile:1
# CFM-Model-Zoo: a minimal runtime image with PyTorch 2.6.0 (CUDA 12.4), MMCV 2.1.0 with its CUDA ops,
# MMDetection 3.3.0, MMSegmentation 1.2.2, MMPretrain 1.2.0, MMPose 1.3.2, MMAction2 1.2.0 (with decord for its
# video files) and this library, at the versions the README verifies.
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
# download on first use into the cache. Mount one, and run as your own user so the downloads are yours:
#   mkdir -p ~/.cache/mim
#   docker run --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e CFM_MODEL_ZOO_CACHE_DIR=/cache \
#     -v ~/.cache/mim:/cache ghcr.io/picagrad/cfm-model-zoo:<version>-cu124 python ...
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

# MMPretrain (this package's classification extra), MMPose and MMAction2, as the README installs them: MMPose and
# MMAction2 without their declared dependencies (MMPose's chumpy does not build on Python 3.12; MMAction2 asks for
# opencv-contrib-python beside MMCV's opencv-python), MMAction2 from its repository (its PyPI release lacks one of its
# own modules), then the dependencies they need here, decord for MMAction2's video pipelines among them
ARG MMACTION2_VERSION=1.2.0
RUN cd /opt/CFM-Model-Zoo && \
    uv pip install --no-build-isolation -e ".[classification]" -c constraints-pinned.txt && \
    uv pip install --no-deps mmpose==1.3.2 && \
    uv pip install json-tricks munkres matplotlib scipy cython -c constraints-pinned.txt && \
    uv pip install --no-build-isolation xtcocotools -c constraints-pinned.txt && \
    git clone --depth 1 --branch v${MMACTION2_VERSION} https://github.com/open-mmlab/mmaction2.git /opt/mmaction2 && \
    rm -rf /opt/mmaction2/.git && \
    uv pip install --no-deps -e /opt/mmaction2 && \
    python scripts/link_mmaction2_index.py && \
    uv pip install einops decord timm -c constraints-pinned.txt && \
    cd /
# The README runs the image as the caller's user (docker run --user), so that downloaded weights in the mounted cache
# are the caller's, not root's: the repo is made writable by any user here, in the build stage, where it costs no
# extra layer (COPY keeps the permissions)
RUN chmod -R a+rwX /opt/CFM-Model-Zoo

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
COPY --from=build /opt/mmaction2 /opt/mmaction2
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1

ARG ZOO_REF=main
ARG VERSION=1.1.0
LABEL org.opencontainers.image.title="cfm-model-zoo" \
      org.opencontainers.image.description="CFM-Model-Zoo: split vision models for compression for machines, on PyTorch 2.6.0 (CUDA 12.4), MMCV 2.1.0, MMDetection 3.3.0, MMSegmentation 1.2.2, MMPretrain 1.2.0, MMPose 1.3.2 and MMAction2 1.2.0" \
      org.opencontainers.image.source="https://github.com/picagrad/CFM-Model-Zoo" \
      org.opencontainers.image.revision="${ZOO_REF}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="LicenseRef-CFM-Model-Zoo-Academic-Use"
# git, so the cloned repo can be updated in place, also by a caller who is not root (docker run --user): git accepts
# the repo although its files belong to root. COPY made /opt/CFM-Model-Zoo itself (root, 755) without the build
# stage's chmod, which reached everything inside it: the folder is made writable here (metadata only)
RUN apt-get update && apt-get install --no-install-recommends -y git && rm -rf /var/lib/apt/lists/* && \
    git config --system --add safe.directory /opt/CFM-Model-Zoo && chmod a+rwx /opt/CFM-Model-Zoo
# the shipped image imports everything, with MMCV's compiled ops
RUN python -c "import cfm_model_zoo, mmcv, mmdet, mmseg, mmpretrain, mmpose, mmaction, decord; \
from mmcv.ops import get_compiling_cuda_version as v; import mmpretrain.models, mmpose.models, mmaction.models; \
print('mmcv', mmcv.__version__, 'cuda', v(), 'mmdet', mmdet.__version__, 'mmseg', mmseg.__version__, \
'mmpretrain', mmpretrain.__version__, 'mmpose', mmpose.__version__, 'mmaction', mmaction.__version__, \
'decord', decord.__version__)"
# MMAction2's model index is found (scripts/link_mmaction2_index.py), so its models build from their config names
RUN python -c "from mim import get_model_info; n = 'tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb'; \
print('mmaction2 index:', get_model_info('mmaction2', configs=[n], shown_fields=['weight'], to_dict=True)[n]['weight'])"
WORKDIR /opt/CFM-Model-Zoo
CMD ["python"]
