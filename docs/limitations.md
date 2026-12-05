# Limitations

Written down on purpose. A pipeline that only documents what works is a demo,
not a tool.

## Detection

* **Small faces.** YuNet runs at the resolution it is given. A face narrower
  than roughly 40 px is unreliable; below 20 px it is usually missed. In a
  4000-px-wide group photo, faces near the back are in that range. Crop or tile
  the image if that matters.
* **Head yaw.** Up to about 45 degrees works. Full profile is usually missed.
* **Occlusion.** Masks, sunglasses, hands, hair across the face: the box may
  still be found, but the five landmarks drift, and drift here is expensive
  because alignment depends on them.
* **Blur and low light.** Motion blur and heavy noise both drop the confidence
  score. The 0.6 default threshold was picked to keep false positives down on
  ordinary photos; lower it for dim scenes and expect more boxes on textures.
* **Very large images.** Detection time grows with pixel count (see the table in
  the README). A 4K frame is about 200 ms of detection on one core before any
  other stage runs.

## Expression recognition

* **Seven coarse labels.** Angry, disgust, fearful, happy, neutral, sad,
  surprised. Contempt, boredom, concentration, embarrassment and every blended
  expression are forced into the nearest of those seven. "Neutral" carries most
  of that error.
* **Label noise upstream.** RAF-DB labels come from human annotators; a
  meaningful fraction of "angry" and "disgust" samples in FER-style datasets are
  contested. Upstream reports 88.27% on RAF-DB; the ceiling on ambiguous faces
  is lower than that number suggests.
* **Scores are not calibrated probabilities.** The softmax is confidently wrong
  on out-of-distribution input. A 100% happy on the bundled sample is not a
  100% claim about the person; it is the model being sure relative to its own
  other options. Do not threshold on confidence for decisions.
* **Posed versus spontaneous.** The training data is dominated by posed,
  front-facing, well-lit faces. Spontaneous expressions in motion, at an angle,
  or partly occluded are harder, and the model has no notion of dynamics or
  micro-expressions.
* **Culture and individuals.** Facial expression display varies across cultures
  and individuals; a model trained on a web photo distribution encodes that
  distribution's conventions. Treat the label as a hint, never as a statement
  about how someone feels.
* **Not an affect or mental-state measurement.** Do not use this to infer
  emotion, honesty, attention or intent about a person.

## Face recognition

* **One photo per person is weak.** Enrol two or three, ideally in different
  light and at slightly different angles. One photo means one point in embedding
  space and no margin.
* **The threshold is not universal.** 0.363 is OpenCV's published cosine value
  for SFace. It is a reasonable default for clean, frontal photos and the wrong
  number for webcams in a hallway. Measure with `facelab evaluate`.
* **Look-alikes and twins.** Genetically similar faces, siblings, and heavy
  makeup or beards sit close together. A single threshold cannot separate every
  pair.
* **Ageing and appearance change.** Embeddings drift over months and years.
  Re-enrol periodically if this is used long term.
* **Demographic bias.** SFace was trained on a large but imbalanced web-scale
  dataset (MS1M-family). Accuracy is generally lower for under-represented
  groups and for children and the elderly. Measure per group before deploying
  anything that affects people.
* **No liveness detection.** A printed photo or an image on a phone screen will
  match. There is no anti-spoofing here at all. Do not use it for access
  control, attendance, or identity verification of any kind.
* **Gallery poisoning.** Whoever can write to the gallery controls who matches.
  Protect the file like the biometric data it is.
* **Open-set by design.** Anyone not enrolled is `unknown`. That is the honest
  behaviour, and it means a missed enrolment looks exactly like a stranger.

## Operational

* **CPU only, single frame at a time.** No batching, no GPU path exposed, no
  thread pool. Fine for a few hundred images; not a streaming server.
* **Video smoothing is keyed by detection index.** If faces enter, leave, or
  swap order, the smoother can blend two people's scores for a frame or two. A
  real tracker fixes this; nothing here implements one.
* **No tests on Windows or macOS.** Developed and tested on Linux, Python 3.10,
  OpenCV 5.1. The code uses nothing platform-specific, but that is an untested
  claim.

## Legal and ethical

* Face embeddings are biometric data. GDPR treats them as special-category
  (Art. 9); Illinois BIPA requires written consent, a published retention
  schedule and a deletion path; Egypt's PDPL (Law 151/2020) treats biometric
  data as sensitive. Processing other people's faces without a lawful basis is
  not a technical problem, it is a legal one.
* Emotion recognition is specifically restricted in several jurisdictions when
  used in workplaces and schools. Do not deploy it there.
* The example photographs are public-domain US government works, included so
  the tests have real faces. They are not training data.
