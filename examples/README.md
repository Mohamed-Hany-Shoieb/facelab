# Example images

| File | What it is | Source and licence |
|------|------------|--------------------|
| `sample_face.jpg` | Portrait used by `facelab demo` and the test suite | NASA portrait of astronaut Eileen Collins, public domain (NASA). Resized to 512x512. |
| `obama_portrait.jpg` | Second identity, used to show a rejected match | Official White House portrait of Barack Obama by Pete Souza, public domain. Resized to 500x624. |

Both are public-domain US government works, included so the tests and the demo
have real faces to work with. They are not part of the pipeline's training data
(nothing here trains anything).

To try recognition on your own photos:

```bash
python -m facelab enroll --name alice --gallery gallery.json photos/alice/*.jpg
python -m facelab analyze photos/group.jpg --gallery gallery.json -o out/group.jpg
```
