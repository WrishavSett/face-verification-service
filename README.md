# Face Verification Service

Face verification API for examination centres. Compares a webcam snapshot
against an enrolled reference photo and returns a verification decision.

---

## Requirements

- Python 3.10 to 3.12 (the pinned `numpy` and `onnxruntime` versions do not support 3.13)
- Internet access on first start, to download the face models (about 260 MB)

---

## Setup

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

Settings are read from the `.config` file in the project root. The defaults
work as they are; see [Configuration](#configuration) to change them.

---

## Running

Start the service from the project root, so that `.config` and the photo
directory are found:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

On first start, the service downloads the face models (YuNet for detection,
AuraFace v1 for embeddings, about 260 MB together) and their licence texts to
`~/.face_models`. Each model is checked against a pinned SHA-256 hash before
use. Later starts load them from there.

Interactive API docs available at: `http://localhost:8000/docs`

---

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/enroll` | Enroll a student's reference photo |
| POST | `/api/v1/verify` | Verify a student against their reference photo |
| GET | `/health` | Service health check |

Both POST endpoints take a multipart form with two fields:

| Field | Description |
|-------|-------------|
| `student_id` | University identification number of the student |
| `image` | JPEG or PNG image, up to 5 MB, showing exactly one face |

The image must be sent with the content type `image/jpeg` or `image/png`.
`curl` sets this from the file extension.

---

## Enroll

Stores the student's reference photo after checking that it shows exactly one
face. If the student already has a reference photo, it is replaced.

```bash
curl -X POST http://localhost:8000/api/v1/enroll \
  -F "student_id=STU-2024-00123" \
  -F "image=@/path/to/passport_photo.jpg"
```

Response:
```json
{
  "enrolled": true,
  "student_id": "STU-2024-00123",
  "message": "Reference photo enrolled successfully for student STU-2024-00123"
}
```

---

## Verify

Compares the snapshot with the student's reference photo. `score` is the
cosine similarity of the two faces, from 0.0 to 1.0. `verified` is `true`
when the score is at or above `SIMILARITY_THRESHOLD`.

```bash
curl -X POST http://localhost:8000/api/v1/verify \
  -F "student_id=STU-2024-00123" \
  -F "image=@/path/to/snapshot.jpg"
```

Response:
```json
{
  "verified": true,
  "score": 0.7842,
  "student_id": "STU-2024-00123"
}
```

The flow of a verify request is shown in [docs/Logic flow.png](docs/Logic%20flow.png).

---

## Health

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "ok",
  "model": "YuNet 2023mar + AuraFace v1",
  "threshold": 0.6
}
```

---

## Error Responses

All errors follow a uniform schema:

```json
{
  "error": "ERROR_CODE",
  "detail": "Human-readable explanation"
}
```

| Status | Error Code | Endpoint | Cause |
|--------|-----------|----------|-------|
| 400 | `INVALID_REQUEST` | Both | A form field is missing or invalid, e.g. `body.image: Field required` |
| 400 | `INVALID_IMAGE` | Both | File type is not JPEG or PNG, file is larger than 5 MB, or the file cannot be decoded as an image |
| 404 | `STUDENT_NOT_FOUND` | Verify | No reference photo for the given `student_id` |
| 422 | `NO_FACE_DETECTED` | Both | No face found in the uploaded image |
| 422 | `MULTIPLE_FACES_DETECTED` | Both | More than one face found in the uploaded image |
| 422 | `INVALID_REFERENCE_IMAGE` | Verify | The stored reference photo cannot be decoded |
| 422 | `NO_FACE_IN_REFERENCE` | Verify | No face found in the stored reference photo |
| 422 | `MULTIPLE_FACES_IN_REFERENCE` | Verify | More than one face found in the stored reference photo |
| 500 | `INTERNAL_SERVER_ERROR` | Any | Unexpected server-side failure |

Other HTTP errors use the same schema, with the status name as the error code,
e.g. `NOT_FOUND` for an unknown path or `METHOD_NOT_ALLOWED` for a wrong method.

The three reference photo errors point to bad stored data, not a bad request.
Re-enroll the student to fix them.

---

## Configuration

Settings are read from `.config` in the project root. Environment variables with
the same names take priority over the file.

| Variable | Default | Description |
|----------|---------|-------------|
| `DET_SIZE` | `[320, 320]` | Size images are scaled to fit inside, keeping their aspect ratio, before face detection. YuNet detects faces between about 10 and 300 pixels across at this scale |
| `SIMILARITY_THRESHOLD` | `0.50` | Minimum score to return `verified: true` |
| `PHOTO_DIR` | `storage/student_photos` | Reference photo directory, relative to the directory the service is started from |
| `API_V1_PREFIX` | `/api/v1` | Route prefix for the API endpoints |
| `PROJECT_NAME` | `Face Verification Service` | Service name shown in the API docs and logs |

Only these keys may appear in `.config`. Any other key stops the service from
starting.

`SIMILARITY_THRESHOLD` should be tuned on real data: compare scores for pairs
of photos of the same student and of different students, and choose a value
that separates them. The default of `0.60` was chosen for the previous model
(InsightFace `buffalo_l`) and has not yet been calibrated for AuraFace.

---

## Storage

Each enrolled student has one reference photo in `PHOTO_DIR`, named
`<student_id>.jpg` or `<student_id>.png`. The `storage/` directory is excluded
from Git; never commit reference photos.

---

## Project Structure

```
app/
  main.py                   Application entry point and health check
  api/v1/routes/
    enroll.py               POST /enroll
    verify.py               POST /verify
  core/
    config.py               Settings loaded from .config
    error_handlers.py       Uniform JSON error responses
    exceptions.py           Application errors and their status codes
    logger.py               Logging configuration
  models/                   Request and response schemas
  services/
    face_service.py         Face detection (YuNet), alignment and embedding (AuraFace)
    similarity_service.py   Similarity score and threshold decision
    storage_service.py      Reference photo storage
  utils/
    image_utils.py          Image validation and decoding
    model_files.py          Pinned model files, their hashes and download
docs/
  Logic flow.png            Verify request flow
THIRD_PARTY_NOTICES.md      Licences and sources of the face models
```

---

## Models and Licences

| Model | Used for | Licence |
|-------|----------|---------|
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (`2023mar`) | Face detection and five landmarks | MIT |
| [AuraFace v1](https://huggingface.co/fal/AuraFace-v1) (`glintr100.onnx` only) | Face embeddings | Apache-2.0 |

Both are pinned to a fixed revision and SHA-256 hash in
`app/utils/model_files.py`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for sources and notices. Do not add the other model files from the AuraFace
repository: they are InsightFace models for non-commercial research only.