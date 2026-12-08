# Third-Party Notices

The service uses two pretrained models. Both are pinned to a fixed upstream
revision and checked against a SHA-256 hash in `app/utils/model_files.py`.
Their licence texts are downloaded with them to `~/.face_models/licenses/`
(in the Docker image: `/home/app/.face_models/licenses/`).

| Model | Used for | Licence | Source | Pinned revision | File SHA-256 |
|-------|----------|---------|--------|-----------------|--------------|
| YuNet (`face_detection_yunet_2023mar.onnx`) | Face detection and five landmarks | MIT, Copyright (c) 2020 Shiqi Yu | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | `48b10fa505aeb51fbd127fc60a5c660040e823b7` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| AuraFace v1 (`glintr100.onnx`, saved as `auraface_v1_glintr100.onnx`) | Face embeddings | Apache-2.0, by fal | [fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) | `af6d057c9b0ec4071d4c49c80e3539258798b609` | `a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60` |

Only `glintr100.onnx` is used from the AuraFace repository. The other model
files there (`scrfd_10g_bnkps.onnx`, `1k3d68.onnx`, `2d106det.onnx`,
`genderage.onnx`) are InsightFace models released for non-commercial research
only, and must not be added to this service.

AuraFace's `glintr100.onnx` is a different file from InsightFace's
non-commercial model of the same name (from the antelopev2 pack), whose SHA-256
is `4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf`.

The face alignment in `app/services/face_service.py` uses the published
ArcFace landmark template, as InsightFace's MIT-licensed code does. No
InsightFace code or model is used.

Python dependencies are listed in `requirements.txt`; each is distributed under
its own licence.
