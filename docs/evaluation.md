# Evaluation

No accuracy number is claimed in this repository, because none was measured on a
dataset worth quoting. What follows is how to get one that means something.

## Recognition: leave-one-out on your own photos

Lay out a folder with one directory per person:

```
data/people/
├── alice/   01.jpg 02.jpg 03.jpg
├── bob/     01.jpg 02.jpg
└── carol/   01.jpg 02.jpg 03.jpg
```

Then:

```bash
facelab evaluate data/people --thresholds 0.2,0.28,0.363,0.45,0.55
```

Every photo is used as a probe exactly once, matched against the remaining
photos of the same person plus every photo of everyone else. An identity with a
single photo cannot be probed and is skipped. It reports:

* **top-1 accuracy** - how often the best match is the right person
* **mean genuine similarity** - average score of correct matches
* **mean impostor similarity** - average score of the best wrong identity
* **accuracy by threshold** - how many probes stay correct above each cut-off

Read the two similarity means first. If genuine sits at 0.55 and impostor at
0.48, no threshold separates them cleanly and the honest conclusion is that the
photos, not the threshold, need work: more light, front-facing, no sunglasses,
two or three per person.

Sample size matters. Twenty probes gives you a number with a confidence interval
about 20 points wide. A hundred is the minimum worth quoting, and it should
include people the system is *not* enrolled to see, to measure false accepts.

## What "false accept" costs you

For a fixed threshold, two error rates move in opposite directions:

* raising the threshold lowers false accepts and raises false rejects;
* lowering it does the reverse.

Which one hurts depends on the application. A photo organiser can tolerate a
false accept; anything gated on identity cannot. Pick the threshold from the
measured curve, not from a README.

## Expression: what would a real evaluation look like

The upstream model reports 88.27% on RAF-DB. To reproduce anything comparable
you need the dataset (RAF-DB requires a request; FER+ is on Kaggle) and the exact
preprocessing:

1. detect the face, take the five landmarks;
2. align to the 112x112 ArcFace template (`facelab.align.align_face`);
3. convert BGR to RGB, scale to [0, 1], then to [-1, 1];
4. run the ONNX model, argmax over the seven logits.

Any deviation, especially skipping alignment or feeding BGR as RGB, costs
several points and makes the comparison meaningless.

For a small sanity check on your own set, label a hundred crops by hand, run
`facelab analyze --json` over them, and look at the confusion matrix. Expect
"neutral" to absorb a lot of everything, and expect low accuracy on anything
that is not a clear posed expression. That is the model behaving as documented,
not a bug.

## What the test suite covers

`tests/` (36 tests) checks behaviour, not accuracy:

* the detector finds exactly one face in the sample image, and its box and
  landmarks stay inside the frame;
* the expression scores form a distribution and sum to one;
* the sample portrait reads as happy (a regression guard on the preprocessing
  pipeline, not a claim about the model);
* the same face at two scales scores above threshold, a different person scores
  below it;
* a gallery round-trips through JSON, rejects a bad version, and honours a
  threshold;
* enrolment skips images with no face and reports why;
* every CLI subcommand exits with the documented status and `--json` output
  parses;
* leave-one-out evaluation separates two identities built from real photos.

If a change breaks the preprocessing order, the happy-portrait test fails. That
is what it is for.
