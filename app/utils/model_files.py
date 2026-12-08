"""Pinned face model files: where they come from and how they are downloaded.

Both models are pinned to a fixed upstream revision and checked against a
SHA-256 hash, so the service can only ever load these exact files. Their
licence texts are downloaded next to them. Only `glintr100.onnx` is taken
from the AuraFace repository: the other model files there are InsightFace
models for non-commercial research only.

This module imports nothing from the app, so the Dockerfile can run it on its
own to bake the models into the image:

    python app/utils/model_files.py [target_dir]
"""

import hashlib
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODEL_DIR = Path.home() / ".face_models"
LICENSE_DIR_NAME = "licenses"

_YUNET_REVISION = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
_AURAFACE_REVISION = "af6d057c9b0ec4071d4c49c80e3539258798b609"


@dataclass(frozen=True)
class ModelFile:
    """A pinned model file and its licence.

    Attributes:
        name: Human-readable model name, reported by the health check.
        filename: Local file name in the model directory.
        url: Download URL, fixed to one upstream revision.
        sha256: Expected SHA-256 hash of the downloaded file.
        license_filename: Local file name of the licence text.
        license_url: Download URL of the licence text, at the same revision.
    """

    name: str
    filename: str
    url: str
    sha256: str
    license_filename: str
    license_url: str


DETECTOR = ModelFile(
    name="YuNet 2023mar",
    filename="face_detection_yunet_2023mar.onnx",
    url=(
        "https://github.com/opencv/opencv_zoo/raw/"
        f"{_YUNET_REVISION}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    license_filename="YuNet-LICENSE.txt",
    license_url=(
        "https://raw.githubusercontent.com/opencv/opencv_zoo/"
        f"{_YUNET_REVISION}/models/face_detection_yunet/LICENSE"
    ),
)

RECOGNIZER = ModelFile(
    name="AuraFace v1",
    filename="auraface_v1_glintr100.onnx",
    url=f"https://huggingface.co/fal/AuraFace-v1/resolve/{_AURAFACE_REVISION}/glintr100.onnx",
    sha256="a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60",
    license_filename="AuraFace-LICENSE.md",
    license_url=f"https://huggingface.co/fal/AuraFace-v1/resolve/{_AURAFACE_REVISION}/LICENSE.md",
)

MODEL_FILES = (DETECTOR, RECOGNIZER)


def ensure_model(model: ModelFile, model_dir: Path = MODEL_DIR) -> Path:
    """Return the local path of a model, downloading it and its licence if missing.

    Args:
        model: The pinned model file.
        model_dir: Directory the models are stored in.

    Returns:
        Path to the model file.

    Raises:
        RuntimeError: If the downloaded file does not match its pinned hash.
    """
    path = model_dir / model.filename
    if not path.exists():
        _download(model.url, path, expected_sha256=model.sha256)

    license_path = model_dir / LICENSE_DIR_NAME / model.license_filename
    if not license_path.exists():
        _download(model.license_url, license_path)

    return path


def _download(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    """Download a file to a temporary name, check its hash, then move it into place.

    The file only appears under its final name once it is complete and
    verified, so an interrupted download is never mistaken for a model.

    Args:
        url: Source URL.
        dest: Final path of the file.
        expected_sha256: Hash the file must have, or `None` to skip the check.

    Raises:
        RuntimeError: If the file's hash does not match `expected_sha256`.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as tmp, urllib.request.urlopen(url, timeout=60) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                tmp.write(chunk)

        if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
            raise RuntimeError(
                f"Downloaded {url} has SHA-256 {digest.hexdigest()}, "
                f"expected {expected_sha256}"
            )

        os.replace(tmp_name, dest)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else MODEL_DIR
    for model_file in MODEL_FILES:
        print(f"{model_file.name}: {ensure_model(model_file, target)}")
