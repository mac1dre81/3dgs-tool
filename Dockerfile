# syntax=docker/dockerfile:1
# SplatSqueeze 1.0.0 - self-contained 3DGS PLY compressor.
# Base image includes Python 3.11, PyTorch 2.8.0 and CUDA 12.8 runtime libraries.
# Supports Turing through Blackwell GPUs; the tool falls back to CPU when no GPU is visible.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

LABEL org.opencontainers.image.title="SplatSqueeze" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.description="One-command 3DGS PLY compressor to PlayCanvas compressed PLY (CUDA + CPU fallback)" \
      org.opencontainers.image.licenses="Commercial"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /opt/splatsqueeze

# Install the package first so source edits do not invalidate the wheel layer.
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir . && \
    python -c "import splatsqueeze, torch; print('SplatSqueeze', splatsqueeze.__version__, '| torch', torch.__version__, '| CUDA build', torch.version.cuda)"

# Bundled sample input and expected output for a quick self-check.
COPY samples ./samples

# Run as an unprivileged user. Override with --user "$(id -u):$(id -g)" so files
# written into a bind mount are owned by the host user.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin buyer && \
    mkdir -p /data && \
    chown -R buyer:buyer /opt/splatsqueeze /data
USER 10001:10001

WORKDIR /data
ENTRYPOINT ["splatsqueeze"]
CMD ["--help"]
