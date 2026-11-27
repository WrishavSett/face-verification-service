# syntax=docker/dockerfile:1

# Face Verification Service: FastAPI + InsightFace (CPU), served by uvicorn.
#
#   docker build -t face-verification-service .
#   docker run -p 8000:8000 -v student-photos:/app/storage face-verification-service
#
# The InsightFace model pack named in .config is downloaded at build time and
# baked into the image, so the container starts without internet access.

# "3.11" tracks the latest 3.11.x patch release. Development used 3.11.2;
# patch releases are ABI-compatible and carry security fixes.
ARG PYTHON_VERSION=3.11
ARG DEBIAN_RELEASE=trixie


# -----------------------------------------------------------------------------
# Stage 1: install the Python dependencies into a virtualenv.
# insightface 0.7.3 is published only as a source distribution and compiles a
# C++ (Cython) extension, so this stage needs a compiler. The compiler stays in
# this stage and never reaches the final image.
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE} AS builder

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN python -m venv /opt/venv

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt


# -----------------------------------------------------------------------------
# Stage 2: find out which model pack the app will load, using the app's own
# settings loader, so the baked-in model always matches .config. Only the name
# is passed on, so changing other settings in .config does not trigger a new
# 275 MB model download on rebuild. An invalid .config fails the build here.
# -----------------------------------------------------------------------------
FROM builder AS model-name

WORKDIR /src
COPY .config ./
COPY app/ ./app/
RUN python -c "from app.core.config import settings; print(settings.INSIGHTFACE_MODEL)" > /model-name


# -----------------------------------------------------------------------------
# Stage 3: runtime image.
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE} AS runtime

# UID/GID of the user the service runs as. Match them to a host user if you
# bind-mount a host directory on /app/storage instead of using a named volume.
ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HOME=/home/app

RUN groupadd --gid "${APP_GID}" app \
 && useradd --uid "${APP_UID}" --gid app --create-home --home-dir /home/app \
            --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

# PHOTO_DIR defaults to storage/student_photos, relative to /app. The directory
# is created here, owned by the service user, so a named volume mounted on
# /app/storage starts out with the right ownership.
RUN mkdir -p /app/storage/student_photos \
 && chown -R app:app /app/storage

USER app

# Download the model pack to ~/.insightface/models and load it once. Loading it
# also checks that onnxruntime, OpenCV and the compiled extension work in this
# image. InsightFace keeps the downloaded zip, so it is deleted (~275 MB).
COPY --from=model-name /model-name /tmp/model-name
RUN MODEL="$(cat /tmp/model-name)" \
 && python -c "import sys; from insightface.app import FaceAnalysis; FaceAnalysis(name=sys.argv[1], providers=['CPUExecutionProvider'])" "$MODEL" \
 && rm -f "$HOME/.insightface/models/$MODEL.zip"

# Application code and settings stay owned by root, so the service cannot
# modify them. .config must sit in the working directory, where the app reads it.
COPY .config ./
COPY app/ ./app/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# Same command as in the README, without --reload (development only).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
