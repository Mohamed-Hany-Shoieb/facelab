# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [semantic versioning](https://semver.org/spec/v2.0.0.html).
Pre-1.0, the public API may change in a minor release; the changelog will say
what moved.

## [Unreleased]

Nothing yet.

## [0.1.0] - 2026-12-06

First release. Three stages over pretrained OpenCV Zoo models, no training
anywhere in the repository.

### Added

- `FaceDetector` on YuNet: boxes, confidence and five landmarks, clipped to the
  frame.
- Five-point alignment to a 112x112 crop, the layout both downstream models were
  trained on.
- `EmotionRecognizer` over the RAF-DB MobileFaceNet classifier, seven labels,
  with `EmotionSmoother` for per-face exponential smoothing in video.
- `FaceRecognizer` producing 128-d SFace embeddings, and `Gallery`: nearest
  neighbour over JSON, threshold `0.363`, `unknown` below it.
- `FacePipeline` wiring the stages, with `EnrollmentReport` and `FaceAnalysis`.
- CLI: `models`, `info`, `detect`, `analyze`, `enroll`, `gallery`, `video`,
  `evaluate`, `demo`, each with `--json` where output is worth piping.
- `facelab evaluate`: leave-one-out accuracy over a directory of photos, with a
  threshold sweep, so accuracy is measured on your data instead of quoted.
- Bundled `yunet` and `emotion` models; `recognition` downloaded on demand and
  verified against a pinned SHA-256.
- Documentation: `MODELS.md` for model sources and licences, `docs/` for
  architecture, evaluation protocol and known failure modes.
- 36 pytest tests covering detection, alignment, both models, the gallery, the
  pipeline, the evaluation harness and the CLI.

[Unreleased]: https://github.com/Mohamed-Hany-Shoieb/facelab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Mohamed-Hany-Shoieb/facelab/releases/tag/v0.1.0
