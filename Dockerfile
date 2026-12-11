# ---------------------------------------------------------------------------
# AI Threat Detection API - production-style runtime image
#
# Pinned to Python 3.10 per the project requirement.  The image installs only
# runtime dependencies, copies the pre-trained artifacts, and runs as an
# unprivileged user.
# ---------------------------------------------------------------------------
FROM python:3.10-slim

# Unbuffered stdout/stderr for container logs, no .pyc files, keep the image
# small by never storing a pip download cache.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp1 provides the OpenMP runtime that scikit-learn's native extensions
# link against; the slim base image does not ship it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Requirements first so the dependency layer is cached across source changes.
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

# Application code and the pre-trained artifacts it loads at startup.
COPY src/ ./src/
COPY model.pkl scaler.pkl metadata.json ./

# Run as an unprivileged user.  /app is chowned so lazy-loaded artifacts and
# any future runtime cache remain writable by uid 10001 only.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# curl is not installed in the slim image, so probe /health with the standard
# library.  A non-2xx response or connection error makes the process exit
# non-zero, which Docker reports as unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys, urllib.request; response = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); sys.exit(0 if response.getcode() == 200 else 1)"

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
