# CooperTrace environment: PyTorch 2.1.1, CUDA 12.1, mmengine 0.10.7, mmcv 2.1.0, mmdet 3.3.0, spconv 2.3.6.
# Build from the repository root:   docker build -f docker/Dockerfile -t coopertrace .
FROM pytorch/pytorch:2.1.1-cuda12.1-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9+PTX"

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ninja-build build-essential libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY docker/constraints.txt /opt/constraints.txt
ENV PIP_CONSTRAINT=/opt/constraints.txt
RUN pip install --no-cache-dir -U openmim \
    && mim install "mmengine==0.10.7" "mmcv==2.1.0" "mmdet==3.3.0" \
    && pip install --no-cache-dir spconv-cu120 einops easydict

WORKDIR /workspace/CooperTrace
COPY . .
RUN pip install --no-cache-dir -e . \
    && python projects/BEVFusion/setup.py develop

ENV PYTHONPATH=/workspace/CooperTrace
CMD ["bash"]
