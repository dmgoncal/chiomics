# R 4.6.1 with mixOmics (Bioconductor 3.23), Python 3.10.13 and torch 2.5.1 (CUDA 12.4).
FROM rocker/r-ver:4.6.1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglpk40 libxml2 \
    && rm -rf /var/lib/apt/lists/*
RUN R -q -e 'install.packages("BiocManager")' \
         -e 'BiocManager::install(version = "3.23", ask = FALSE)' \
         -e 'BiocManager::install("mixOmics", ask = FALSE, update = FALSE)' \
         -e 'library(mixOmics)'

COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN uv venv --python 3.10.13 /opt/venv \
    && uv pip install --no-cache -r /tmp/requirements.txt

ENV PYTHONPATH=/work/src \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /work
