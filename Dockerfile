# biv-me: CMR DICOMs -> view selection -> nnU-Net segmentation -> guidepoints -> biventricular meshes.
# Build:  docker build -t biv-me .
# Usage:  see docker/README.md

# ---- Stage 1: deep learning weights ------------------------------------------------------------
# The upstream models repo (Git LFS) has exhausted its LFS budget, so the weights come from the
# Dropbox mirror linked in the README and are checked against the sha256 oids of the LFS pointers
# at the submodule commit pinned by this repo (docker/weights.sha256).
FROM python:3.11-slim-trixie AS weights
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG WEIGHTS_URL="https://www.dropbox.com/scl/fo/s17x4ebv4c7yy5k100apl/AAIRP130Hy24hLp65ZO0h4Y?rlkey=qk1oe9wqd4godov3nntjhc8vb&dl=1"
COPY docker/weights.sha256 /tmp/weights.sha256
# Download and extract in one step so the 1.75 GB zip never lands in a layer.
# The download may contain a nested zip; extract everything, then keep the folder holding ViewSelection/.
RUN curl -fL --retry 3 -o /tmp/weights.zip "$WEIGHTS_URL" \
    && python -m zipfile -e /tmp/weights.zip /tmp/x && rm /tmp/weights.zip \
    && find /tmp/x -name '*.zip' -exec sh -c 'python -m zipfile -e "$1" "$(dirname "$1")" && rm "$1"' _ {} \; \
    && mv "$(dirname "$(find /tmp/x -type d -name ViewSelection | head -n1)")" /opt/models \
    && cd /opt/models && sha256sum -c /tmp/weights.sha256

# ---- Stage 2: runtime ---------------------------------------------------------------------------
FROM python:3.11-slim-trixie
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# libGL/X libs: opencv + pyvista/VTK; libtk8.6: Tk view-correction GUI (imported even in automatic
# mode); build-essential: pyezzi Cython extension (wall thickness).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libxrender1 libxext6 libsm6 libx11-6 libtk8.6 build-essential \
    && rm -rf /var/lib/apt/lists/*

# PyTorch built for CUDA 12.8 (required for Blackwell GPUs); falls back to CPU without a GPU.
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

WORKDIR /opt/biv-me
COPY requirements.txt .
RUN pip install -r requirements.txt
# Install nnU-Net after torch (README step 5); keep requirements.txt pins.
RUN pip install nnunetv2==2.8.1 jupyterlab==4.6.7 -c requirements.txt

COPY --from=weights /opt/models src/bivme/preprocessing/dicom/models
COPY . .
RUN pip install -e . && python src/pyezzi/setup.py build_ext --inplace

# Container config: same as the demo config, but paths under /data and automatic view correction.
# Replaces the repo default inside the image only, so main.py and the notebook both use it.
COPY docker/config.toml src/bivme/configs/config.toml

# Allow running as the host user (--user): writable HOME/caches; notebook folder writable for Jupyter.
# USER is set because an arbitrary UID has no /etc/passwd entry, and getpass.getuser() (called by torch
# when importing torchvision) falls back to that lookup and fails.
ENV HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib USER=biv-me
RUN chmod a+w src/bivme src/bivme/main_interactive.ipynb

WORKDIR /opt/biv-me/src/bivme
EXPOSE 8888
ENTRYPOINT ["/opt/biv-me/docker/entrypoint.sh"]
CMD ["python", "main.py", "-config", "configs/config.toml"]
