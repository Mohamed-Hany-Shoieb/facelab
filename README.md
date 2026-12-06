# facelab

[![tests](https://github.com/Mohamed-Hany-Shoieb/facelab/actions/workflows/tests.yml/badge.svg)](https://github.com/Mohamed-Hany-Shoieb/facelab/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.9%20%7C%203.11%20%7C%203.13-blue)](pyproject.toml)
[![pypi](https://img.shields.io/pypi/v/facelab.svg)](https://pypi.org/project/facelab/)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

Face detection, face recognition and facial expression recognition in one small
Python package, built on OpenCV's DNN module.

Version 0.1.0, pre-1.0: the public API may change in a minor release, and the
numbers below are the only ones this project claims.

```
  image
    |
    v
  YuNet detector ......... boxes, confidence, 5 landmarks
    |
    v
  5-point alignment ...... 112x112 aligned crop
    |                        \
    v                        v
  expression model        SFace embedding ...... 128-d vector
  7 labels                                        |
                                                  v
                                          gallery match: name or unknown
```

Three stages, each replaceable. Detection and expression recognition work on a
fresh clone. Recognition needs one 39 MB model download and a gallery of faces
you enrol yourself, which is how the pipeline stays useful for a new person
without retraining anything.

## Quickstart

```bash
python -m pip install -r requirements.txt

python -m facelab demo                            # detection + expression
python -m facelab models --download recognition   # 39 MB, once
python -m facelab demo                            # adds the recognition stage
```

`demo` writes `out/demo.jpg` and `out/demo_recognised.jpg` and prints:

```
stage 1+3: detection and expression on the bundled sample
.../facelab/data/sample_face.jpg  512x512  1 face
    #1  box 178,63 90x113  score 0.93  emotion happy (100%)

stage 2: recognition
  enrolled 1 embedding(s) as 'eileen_collins'
.../facelab/data/sample_face.jpg  512x512  1 face
    #1  box 178,63 90x113  score 0.93  emotion happy (100%)  identity eileen_collins (1.00)
```

That is real output, not a mock-up: box, landmarks, the enrolled name and its
similarity, and the expression label, on the bundled NASA portrait.

![facelab output on the bundled sample: a green box around the face labelled eileen_collins 1.00, happy 100%](docs/demo_output.jpg)

Install as a package if you want the `facelab` command on your PATH:

```bash
python -m pip install facelab                                                    # from PyPI

python -m pip install -e .                                                       # from a clone

python -m pip install "git+https://github.com/Mohamed-Hany-Shoieb/facelab.git"    # from GitHub

facelab analyze photo.jpg --json
```

The PyPI release is 0.1.0. The git line gives you the newest commit instead of
the last release.

## Commands

| Command | What it does |
|---------|--------------|
| `facelab models [--download all\|yunet\|emotion\|recognition]` | list models, or fetch one |
| `facelab info` | versions, and where each model resolved from |
| `facelab detect IMAGES... [-o OUT]` | boxes and landmarks only, no models beyond the detector |
| `facelab analyze IMAGES... [-o OUT] [--gallery G] [--json]` | the full chain |
| `facelab enroll --name NAME IMAGES... [--gallery G]` | add a person's photos to a gallery |
| `facelab gallery [G] [--remove NAME] [--json]` | inspect or edit a gallery |
| `facelab video INPUT -o OUT.mp4 [--gallery G] [--max-frames N]` | annotate a video, with expression smoothing |
| `facelab evaluate DIR [--thresholds 0.2,0.36,0.5]` | leave-one-out recognition accuracy on your own photos |
| `facelab demo [-o out]` | everything, on the bundled sample image |

`--json` prints one object (or one list, for several images) and suppresses the
human-readable summary, so it can be piped into `jq`:

```json
{
  "image": "photo.jpg",
  "width": 512,
  "height": 512,
  "faces": [
    {
      "box": {"x": 178, "y": 63, "width": 90, "height": 113},
      "detection_score": 0.9316,
      "landmarks": [[200.2, 101.7], "..."],
      "emotion": {"label": "happy", "confidence": 1.0, "scores": {"happy": 1.0, "...": 0.0}},
      "identity": {"name": "alice", "similarity": 0.82, "matched": true}
    }
  ]
}
```

## Recognising people

Recognition is nearest-neighbour over a gallery, not a classifier. There is
nothing to train, and adding a person is one command:

```bash
facelab enroll --name alice --gallery gallery.json photos/alice/*.jpg
facelab analyze photos/group.jpg --gallery gallery.json -o out/group.jpg
```

What that does, per photo: detect the largest face, align it, store the
128-d SFace embedding under the label. At query time the cosine similarity
against every stored embedding is computed and the best identity above the
threshold wins; below it, the face is reported as `unknown`.

Two or three photos per person, taken in different light and slightly different
angles, are worth much more than one. A single enrolment photo gives the matcher
exactly one point to compare against, and it will be brittle.

The default threshold is **0.363**, the value OpenCV publishes for SFace cosine
distance. Treat it as a starting point: on your own data, run
`facelab evaluate` and look at the gap between genuine and impostor
similarities before trusting it.

The gallery is plain JSON:

```json
{
  "version": 1,
  "model": "sface-2021dec",
  "threshold": 0.363,
  "identities": {
    "alice": {"embeddings": [[0.031, -0.044, "... 128 values ..."]]}
  }
}
```

It diffs and merges, and you can read it without this library.

## Python API

```python
from facelab import FacePipeline, Gallery

gallery = Gallery("gallery.json")            # empty gallery if the file is absent
pipeline = FacePipeline(gallery=gallery)

image, results = pipeline.analyze_file("photo.jpg")
for result in results:
    print(result.face.box, result.emotion.label, result.identity)
    # (178, 63, 90, 113) 'happy' Match(name='alice', similarity=0.82, matched=True)

annotated = pipeline.render(image, results)
```

Every stage is usable on its own:

```python
from facelab import FaceDetector, EmotionRecognizer, FaceRecognizer

detector = FaceDetector()
faces = detector.detect(image)
emotion = EmotionRecognizer().predict(image, faces[0])
embedding = FaceRecognizer().embed(image, faces[0])
```

## How each stage works

**Detection** (`facelab/detector.py`). YuNet, 0.23 MB, run through
`cv2.FaceDetectorYN`. Returns a box, a confidence and five landmarks: eyes, nose
tip, both mouth corners. Boxes are clipped to the frame, so a face at the edge
cannot produce an out-of-bounds crop later.

**Alignment** (`facelab/align.py`). A partial affine transform maps the five
landmarks onto a fixed 112x112 reference layout, the same one the two
downstream models were trained on. This is the step that makes the difference
between "works on the test photo" and "works on the next photo": without it,
head roll and distance from the camera leak straight into the models.

**Expression** (`facelab/emotion.py`). A MobileFaceNet classifier trained with
the Progressive Teacher method on RAF-DB, seven labels: angry, disgust,
fearful, happy, neutral, sad, surprised. The aligned crop is converted to RGB,
scaled to [-1, 1], and run through `cv2.dnn`; the logits are softmaxed into a
distribution. For video, `EmotionSmoother` keeps an exponential moving average
per face index so a single noisy frame does not flip the label.

**Recognition** (`facelab/recognizer.py`). SFace maps an aligned crop to a
128-d embedding, L2-normalised here so matching is a dot product. The gallery
holds every enrolled embedding per identity and takes the best score.

## Models

| Key | Size | Task | Licence |
|-----|------|------|---------|
| `yunet` | 0.23 MB | face detection | MIT |
| `emotion` | 4.79 MB | 7-way expression | Apache-2.0 |
| `recognition` | 38.7 MB | 128-d embeddings | Apache-2.0 |

All three are pretrained OpenCV Zoo networks. Nothing in this repository trains
a model. Downloads are verified against pinned SHA-256 hashes. Details, source
links and how to move to a newer version: [MODELS.md](MODELS.md).

## Speed

Measured on a single-core x86-64 container, OpenCV 5.1, CPU only:

| Work | 512x512 | 1920x1920 |
|------|---------|-----------|
| detect + expression | 18 ms | 204 ms |
| detect + expression + recognition | 33 ms | ~220 ms |

Detection runs at the resolution you give it, so a 4K frame is roughly 16x the
work of a 1080p one. Resize before analysis if you need throughput; a face needs
roughly 60 pixels of width for the expression model to be worth trusting.

## Accuracy: what is measured here, what is not

The test suite (36 tests) checks that the pipeline runs and behaves: detection
finds the face in the sample image, the expression distribution sums to 1, the
same face at two scales matches above threshold, a different person does not, a
gallery round-trips through JSON, the CLI produces parseable output.

That is plumbing, not accuracy. **No benchmark number is claimed in this
repository.** The upstream models report 88.27% on RAF-DB (expressions) and
their own LFW/MegaFace figures (recognition); those are clean, aligned,
front-facing academic benchmarks and they do not transfer to a webcam in a dim
room.

`facelab evaluate` exists so you can measure your own data instead of guessing:

```bash
facelab evaluate data/people --thresholds 0.2,0.28,0.363,0.45,0.55
```

It enrols all but one photo per identity, probes with the held-out photo, and
reports top-1 accuracy plus the mean genuine and mean impostor similarity. If
those two means overlap, no threshold will save the setup, and the fix is better
photos. Protocol and interpretation: [docs/evaluation.md](docs/evaluation.md).

## Known failure modes

Short version, with the detail in [docs/limitations.md](docs/limitations.md):

* Small faces (below roughly 40 px), heavy blur, and extreme head yaw are missed
  or misaligned, and everything downstream inherits the error.
* Sunglasses, masks and hands over the face break the five landmarks, which
  breaks alignment, which breaks both models at once.
* Expression labels are coarse. "Neutral" absorbs boredom, contempt and
  concentration; posed smiles read as happy. The softmax scores are not
  calibrated probabilities, so a 100% happy is not a 100% claim.
* Recognition has no liveness check. A printed photo or a phone screen will
  match. Do not use it for access control.
* Accuracy varies across skin tones, ages and genders because the training data
  does. Measure before deploying.

## Privacy and responsible use

Face embeddings are biometric data. In the EU they are special-category data
under GDPR; in Illinois, BIPA requires written consent and a retention policy;
Egypt's PDPL (Law 151/2020) treats biometric data as sensitive. If you process
other people's faces, you need a lawful basis, a retention rule, and a way to
delete an identity (`facelab gallery --remove NAME` removes the embeddings, and
that is the whole record).

This project is not a surveillance tool and is not built for one. It does not
identify people by name out of the box: an identity exists only because someone
enrolled it.

## Repository layout

```
facelab/
├── .github/             CI, issue forms, pull request template, dependabot
├── facelab/
│   ├── detector.py      YuNet wrapper, Face dataclass
│   ├── align.py         5-point similarity alignment
│   ├── emotion.py       expression model + video smoothing
│   ├── recognizer.py    SFace embeddings + JSON gallery
│   ├── pipeline.py      the three stages wired together
│   ├── evaluate.py      leave-one-out accuracy measurement
│   ├── viz.py           drawing
│   ├── models.py        model registry, download, checksums
│   ├── cli.py           command line
│   ├── models_data/     bundled yunet + expression models
│   └── data/            bundled sample image
├── tests/               36 pytest tests
├── examples/            sample photos and their credits
├── docs/                architecture, limitations, evaluation
├── MODELS.md            model sources and licences
├── CONTRIBUTING.md      setup, tests, what a pull request should carry
├── CHANGELOG.md         what changed, per version
├── SECURITY.md          how to report, and what is out of scope
└── pyproject.toml
```

## Development

```bash
git clone https://github.com/Mohamed-Hany-Shoieb/facelab.git
cd facelab
python -m pip install -e ".[dev]"
python -m pytest
```

On a clean checkout that is 29 passed and 7 skipped in under a second: the
seven that need the recognition stage skip until the SFace model is there. To run all
of them, `python -m facelab models --download recognition` first, then
`python -m pytest` prints **36 passed**. CI runs the same suite on Python 3.9,
3.11 and 3.13, and builds a wheel to check the bundled models are inside it.

Setup details, the conventions the code follows, and how to add a model:
[CONTRIBUTING.md](CONTRIBUTING.md).

## Contributing

Bug reports, failure modes with a sample, and measurements from
`facelab evaluate` on your own data are all welcome. What the project will not
take, and why, is in [CONTRIBUTING.md](CONTRIBUTING.md). This project follows
the [Contributor Covenant](CODE_OF_CONDUCT.md).

## Provenance

This repository was written in December 2026 with AI assistance: the code, tests
and documentation were generated by Anthropic's Claude in a working session,
then run and tested (36 tests, Python 3.10, OpenCV 5.1, Linux). It is an
integration and documentation project built on three pretrained models, not a
research contribution, and the README says so on purpose.

If you fork it, keep that paragraph honest about what you changed.

## Publishing it

```bash
git init
git add .
git commit -m "facelab: face detection, recognition and expression recognition"
git branch -M main
git remote add origin https://github.com/<your-user>/facelab.git
git push -u origin main
```

The two small models are committed with the repository, so a clone runs
`facelab demo` immediately. The 39 MB recognition model is downloaded on demand
and is not in git.

## Licence

MIT for the code (see [LICENSE](LICENSE)). The models keep their own licences,
listed in [MODELS.md](MODELS.md). The example photographs are public-domain US
government works, credited in [examples/README.md](examples/README.md).

## Citing it

If you use this in something you write up, link the repository rather than
citing it as a paper: the models are the contribution, the pipeline is glue
around them. Point at [MODELS.md](MODELS.md) for the upstream sources.
