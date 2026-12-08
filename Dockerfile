# syntax=docker/dockerfile:1

# Face Verification Service: FastAPI + YuNet + AuraFace (CPU), served by uvicorn.
#
#   docker build -t face-verification-service .
#   docker run -p 8000:8000 -v student-photos:/app/storage face-verification-service
#
# The face models pinned in app/utils/model_files.py are downloaded at build
# time, checked against their SHA-256 hashes and baked into the image, so the
# container starts without internet access.

# "3.11" tracks the latest 3.11.x patch release. Development used 3.11.2;
# patch releases are ABI-compatible and carry security fixes.
ARG PYTHON_VERSION=3.11
ARG DEBIAN_RELEASE=trixie


# -----------------------------------------------------------------------------
# Stage 1: install the Python dependencies into a virtualenv.
# Every dependency is installed from a prebuilt wheel, so no compiler is needed.
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE} AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN python -m venv /opt/venv

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt


# -----------------------------------------------------------------------------
# Stage 2: runtime image.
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

# Download the models and their licence texts to ~/.face_models. Only the
# download module is mounted here, so code changes do not trigger a new
# ~260 MB download on rebuild; changing a pinned model does.
RUN --mount=type=bind,source=app/utils/model_files.py,target=/tmp/model_files.py \
    python /tmp/model_files.py "$HOME/.face_models"

# Application code and settings stay owned by root, so the service cannot
# modify them. .config must sit in the working directory, where the app reads it.
COPY .config THIRD_PARTY_NOTICES.md ./
COPY app/ ./app/

# Load both models once, which checks that onnxruntime and OpenCV work in this
# image and that the settings in .config are valid.
RUN python -c "from app.services.face_service import load_models; load_models()"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# Same command as in the README, without --reload (development only).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
