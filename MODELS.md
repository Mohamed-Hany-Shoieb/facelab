# Models

Everything in `facelab` runs on three pretrained ONNX networks from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo). No model is trained or
fine-tuned in this repository.

| Key | File | Size | Task | Licence | Source |
|-----|------|------|------|---------|--------|
| `yunet` | `face_detection_yunet_2023mar.onnx` | 0.23 MB | face boxes + 5 landmarks | MIT (c) Shiqi Yu | [face_detection_yunet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| `emotion` | `facial_expression_recognition_mobilefacenet_2022july.onnx` | 4.79 MB | 7 expressions | Apache-2.0 | [facial_expression_recognition](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition) |
| `recognition` | `face_recognition_sface_2021dec.onnx` | 38.7 MB | 128-d face embedding | Apache-2.0 | [face_recognition_sface](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |

`yunet` and `emotion` ship inside the package in `facelab/models_data/`, so
detection and expression recognition work on a fresh clone with no download.
`recognition` is 38.7 MB and is fetched on demand:

```bash
python -m facelab models --download recognition
```

## Integrity

Every download is verified against a SHA-256 recorded in `facelab/models.py`:

```
yunet       8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
emotion     4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9
recognition 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79
```

If upstream republishes a file, the download fails loudly with a checksum
mismatch instead of quietly using a different model. To move to a new version,
update the URL and hash together in `facelab/models.py`.

## Where models live

1. `$FACELAB_MODEL_DIR`, if set (also the download target)
2. `facelab/models_data/` inside the package
3. `~/.cache/facelab/models/` (or `$XDG_CACHE_HOME/facelab/models`)

`python -m facelab info` prints the resolved path of each model.

## Upstream accuracy

Quoted from upstream, not measured here:

* Expression model: 88.27% on RAF-DB (Progressive Teacher, MobileFaceNet backbone).
* SFace: see the paper and the OpenCV Zoo README for the LFW / MegaFace numbers.

These are numbers on academic benchmarks with clean, aligned, front-facing
faces. They do not transfer to arbitrary photos, webcams, or CCTV. See
`docs/limitations.md`.
