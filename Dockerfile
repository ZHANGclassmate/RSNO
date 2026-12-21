FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    cmake \
    ninja-build \
    git \
    ca-certificates \
    pkg-config \
    libomp-dev \
    python3 \
    python3-numpy \
    python3-scipy \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
