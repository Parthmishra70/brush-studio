# Brush Studio - CPU only, self-contained web app.
# Build:  docker build -t brush-studio:1.0.0 .
# Run:    docker run -d --name brush-studio -p 3000:3000 \
#           -v brush-data:/data -v brush-models:/models brush-studio:1.0.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/models \
    BRUSH_STUDIO_DATA=/data \
    PORT=3000 \
    HOST=0.0.0.0 \
    SAM2_BUILD_CUDA=0

# Small system libraries needed by OpenCV and the CPU build of PyTorch.
# git is needed to install SAM2 from Meta's official repository.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Some company networks and antivirus tools inspect HTTPS traffic with their
# own certificate. pip then fails with "self-signed certificate in certificate
# chain". Trust only these package hosts, or override the list with
# --build-arg PIP_TRUSTED_HOSTS="pypi.org files.pythonhosted.org".
ARG PIP_TRUSTED_HOSTS="download.pytorch.org pypi.org files.pythonhosted.org"

# Install Python packages in a separate layer, so code changes rebuild fast.
COPY requirements-torch.txt requirements.txt ./
RUN set -eu; \
    trusted=""; \
    for host in $PIP_TRUSTED_HOSTS; do trusted="$trusted --trusted-host $host"; done; \
    pip install --disable-pip-version-check $trusted -r requirements-torch.txt; \
    pip install --disable-pip-version-check $trusted setuptools wheel; \
    pip install --disable-pip-version-check $trusted --no-build-isolation -r requirements.txt

COPY server.py ./
COPY web ./web
COPY lama_inpaint ./lama_inpaint
COPY assets ./assets
COPY README.md THIRD_PARTY_NOTICES.md ./
COPY licenses ./licenses

# /data keeps projects (videos, brush marks, results).
# /models keeps the LaMa weights (about 196 MB, downloaded on first start).
# The SAM2 checkpoint (about 156 MB) downloads and verifies on first start.
RUN mkdir -p /data /models /app/checkpoints
VOLUME ["/data", "/models"]

EXPOSE 3000

# The page answers at once. The model loads (or downloads) in the background.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3000/', timeout=4)" || exit 1

CMD ["python", "server.py", "3000", "0.0.0.0"]
