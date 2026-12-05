# Architecture

## Data flow

```
                       numpy BGR frame
                              |
                    FaceDetector.detect()
                              |
                     list[Face]  (box, score, landmarks 5x2)
                              |
        +---------------------+----------------------+
        |                                            |
 align_face(landmarks)                       FaceRecognizer.embed()
        |                                            |
   112x112 crop                               128-d vector, L2 normalised
        |                                            |
 EmotionRecognizer.predict_aligned()          Gallery.match(vector)
        |                                            |
  EmotionResult(label, scores)                Match(name, similarity, matched)
        +---------------------+----------------------+
                              |
                       FaceAnalysis
                              |
                      viz.annotate() -> image
```

`FacePipeline` is the only place that knows about all three stages. Everything
else is independently usable.

## Modules

| Module | Responsibility | Depends on |
|--------|----------------|------------|
| `config.py` | model search paths, cache dir, bundled data paths | - |
| `models.py` | model registry, download with SHA-256 verification, resolution order | `config` |
| `detector.py` | YuNet wrapper, `Face` dataclass, frame clipping | `models` |
| `align.py` | 5-point similarity transform to a 112x112 template | - |
| `emotion.py` | expression model, softmax, EMA smoother for video | `models`, `align`, `detector` |
| `recognizer.py` | SFace embeddings, JSON gallery, matching and thresholding | `models`, `detector` |
| `pipeline.py` | wiring, lazy component loading, enrolment, rendering | all of the above |
| `evaluate.py` | leave-one-out accuracy and threshold sweep | `detector`, `recognizer` |
| `viz.py` | boxes, landmarks, labels | - |
| `cli.py` | argument parsing, output formatting, exit codes | everything |

## Decisions and trade-offs

**Pretrained models, not trained here.** Training a face recogniser that
generalises needs millions of identities; training an expression model that
generalises needs tens of thousands of labelled faces and careful handling of
label noise. Both exist, openly licensed, in OpenCV Zoo. The useful engineering
is the glue, the failure-mode documentation and the measurement harness, so
that is what this repository spends its lines on.

**Metric learning plus a gallery, not a classifier.** The classic alternative
(LBPH, an SVM on top of features) needs a training pass and gets worse every
time the label set changes. An embedding plus nearest-neighbour handles the
open-set case naturally: an unknown face is a face whose best score is below
threshold, which a closed-set classifier cannot express at all. Adding a person
is appending a vector, and removing one is deleting it, which also happens to be
what a deletion request needs.

**Alignment as a first-class step, not a detail.** Both downstream models were
trained on crops produced by exactly this transform. Feeding them a raw
bounding-box crop works well enough on a frontal passport photo and degrades
quickly with head roll or distance. Doing the alignment once, in one place,
means the two models cannot disagree about what they are looking at.

**Lazy components.** `facelab detect` should not pay 4.8 MB of model loading,
and recognition should not require the 38.7 MB file to exist. Components are
built on first use, so each command loads only what it needs. The cost is that a
missing model surfaces at call time rather than at construction; `ModelNotFoundError`
carries the exact command that fixes it.

**JSON gallery.** SQLite or `.npz` would be faster and smaller. JSON diffs,
merges, survives a text editor, and can be inspected without the library, which
matters more at the scale of a few dozen identities. Each embedding is rounded
to six decimals, which is well below the noise floor of the model and keeps the
file readable.

**Explicit failure, not silent fallback.** A missing model raises with the
download command; a wrong gallery version raises; an unreadable image raises.
The alternative (silently skipping a stage) produces output that looks fine and
is wrong, which is the worst outcome for anyone downstream.

## Extension points

* **Another detector.** Anything that returns `list[Face]` (box, score, five
  landmarks) drops into `FacePipeline.detector`. MediaPipe or RetinaFace both
  fit; the landmarks are the contract.
* **Another embedder.** `FaceRecognizer` only needs `embed(image, face) ->
  np.ndarray`; the gallery stores whatever dimension you give it.
* **GPU or a different backend.** `cv2.dnn` models accept
  `setPreferableBackend` / `setPreferableTarget`; YuNet accepts them in its
  constructor. The pipeline does not expose flags for this yet.
* **Tracking.** `EmotionSmoother` is keyed by an arbitrary string; a real
  tracker supplying stable ids per face would improve video stability more than
  any model change. Right now the key is the detection index, which is only
  stable while the number and order of faces do not change.
* **Batch processing.** `analyze` handles one frame at a time. A directory walk
  with a thread pool would help throughput on multi-core machines; `cv2.dnn`
  inference releases the GIL, so threads are enough.

## Failure containment

Errors are separated by stage on purpose:

* detection returns an empty list, never an exception, when nothing is found;
* alignment raises only if the transform cannot be estimated (degenerate
  landmarks), which the pipeline does not catch, because continuing with a
  garbage crop is worse than stopping;
* recognition returns `Match(name=None, matched=False)` for anything below
  threshold, so an unknown face is a normal result rather than an error.
