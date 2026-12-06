# Security policy

## Reporting a problem

Report privately, not in a public issue. Either open a
[private security advisory](https://github.com/Mohamed-Hany-Shoieb/facelab/security/advisories/new)
on this repository, or email the maintainer using the contact details on his
GitHub profile.

This is a single-maintainer project, so expect a first reply within about a
week. If the report is confirmed, the fix goes out as a patch release with a
CHANGELOG entry that credits you unless you ask otherwise.

## What counts as a security issue here

- A crafted image or video that crashes the interpreter, exhausts memory, or
  writes outside the output path given on the command line.
- A model download that can be redirected to an unverified file. Downloads are
  checked against a SHA-256 pinned in `facelab/models.py`, so a mismatch that
  gets through is a bug.
- A gallery file that makes `Gallery.load` run code instead of reading JSON, or
  a path traversal in `facelab gallery --remove`.
- A dependency with a published advisory that this project pins into.

## What this project does not defend against

These are documented behaviour, not vulnerabilities to report:

- **No liveness or anti-spoofing check.** A printed photo, a phone screen or a
  video replay will match an enrolled face.
- **Embeddings are stored in plain JSON** in the gallery file you choose. The
  file is as sensitive as the faces in it; treat it as biometric data.
- **No access control, identity verification or attendance use.** The library
  is not built for it and the README says so.

## Supported versions

`0.x` releases get fixes on the latest version only. Once there is a `1.0`, the
previous minor version will get security fixes for six months.
