# Contributing

Thanks for looking. This is a small project with a simple bar: a change keeps
the tests green, and the README stays honest about what the code actually does.

## Setting up

Python 3.9 or newer. `pip` installs an OpenCV wheel, so there is nothing to
compile.

```bash
git clone https://github.com/Mohamed-Hany-Shoieb/facelab.git
cd facelab
python -m pip install -e ".[dev]"
```

`make dev` does the same thing, and `make test` runs the suite.

## Running the tests

```bash
python -m pytest
```

On a clean checkout that is 29 passed and 7 skipped in under a second: the
seven that need the recognition stage skip because the 38.7 MB SFace model is
not there yet. To run all of them:

```bash
python -m facelab models --download recognition
python -m pytest
```

Expected: **36 passed**, about 2 seconds, CPU only, on Python 3.10 with OpenCV
5.1. CI runs the same suite on Python 3.9, 3.11 and 3.13, and also builds a
wheel and checks the two bundled models are inside it.

If a test that needs a face fails on your machine, `python -m facelab info`
prints the versions and the model paths; put that in the issue.

## What is worth a pull request

- **A failure mode with a reproduction.** The resolution, the framing, the
  lighting where detection or alignment breaks. `docs/limitations.md` lists the
  ones already known; a new one with a sample is useful.
- **A measurement.** Numbers from `facelab evaluate` on data you may report on,
  with the protocol you used, or before/after timings for a faster path through
  a stage, with the machine they were measured on.
- **A documentation fix.** The README makes specific claims about thresholds,
  failure modes and speed. If one of them is wrong, that is a bug.
- **A smaller change to a stage.** Each of detection, alignment, expression and
  embedding is a separate module with a small surface; replacing one should not
  need to touch the others.

## What this project will not take

- An accuracy claim that cannot be reproduced from the repository. There is no
  benchmark number in the README on purpose.
- A model file whose licence does not permit redistribution, or one added
  without a pinned SHA-256.
- Anything that turns the pipeline into a surveillance tool: bulk
  identification of people who never enrolled, or a scraper that builds a face
  dataset from other people's images.

## Adding or updating a model

Every model is declared in one place, `facelab/models.py`, as a `ModelSpec` with
a URL, a SHA-256, a size and a licence. To add one:

1. Add the entry to `MODELS`.
2. Run `python -m facelab models --download <key>` once. The download refuses a
   file whose hash does not match, so this is the check.
3. Add the row to `MODELS.md` with its licence and upstream source.
4. Add the file to `facelab/models_data/` only if it is small enough to ship;
   anything over a few megabytes stays a download.

## Style

No formatter is enforced. Match the file you are editing:

- `from __future__ import annotations` at the top of every module.
- Type hints on public functions and dataclasses for anything crossing a module
  boundary.
- Docstrings that say why a thing is done that way; the signature already says
  what it is.
- Comments only where the arithmetic or the threshold is not obvious.

Keep the public surface small. `facelab/__init__.py` lists what is exported, and
that list is deliberate.

## Pull requests

Small and single-purpose reviews faster than large and mixed. In the
description: what changed, how you tested it, and what you did not test. If your
change moves a number the README states (speed, threshold, test count, model
size), update it in the same commit.

## Licence

By contributing you agree that your contribution is licensed under the MIT
licence in [LICENSE](LICENSE).
