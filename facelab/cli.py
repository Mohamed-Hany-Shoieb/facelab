"""Command line interface: ``python -m facelab`` or the ``facelab`` script."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from . import __version__, config, models
from .evaluate import DEFAULT_THRESHOLD_GRID, evaluate_directory
from .pipeline import FaceAnalysis, FacePipeline, read_image
from .recognizer import DEFAULT_THRESHOLD, Gallery

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _error(message: str, code: int = 1) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def _summarise(path: Path, image, results: list[FaceAnalysis], recognition: bool) -> None:
    height, width = image.shape[:2]
    count = len(results)
    print(f"{path}  {width}x{height}  {count} face{'s' if count != 1 else ''}")
    for index, analysis in enumerate(results, start=1):
        face = analysis.face
        parts = [
            f"#{index}",
            f"box {face.x},{face.y} {face.width}x{face.height}",
            f"score {face.score:.2f}",
        ]
        if analysis.emotion is not None:
            parts.append(f"emotion {analysis.emotion.label} ({analysis.emotion.confidence:.0%})")
        if recognition and analysis.identity is not None:
            identity = analysis.identity
            label = identity.name if identity.matched else "unknown"
            parts.append(f"identity {label} ({identity.similarity:.2f})")
        print("    " + "  ".join(parts))


def _write_image(path: Path, image) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")
    return path


def _gallery_from_args(args: argparse.Namespace) -> Gallery | None:
    if not getattr(args, "gallery", None):
        return None
    gallery = Gallery(Path(args.gallery).expanduser(), threshold=args.threshold)
    if not gallery.path.is_file():
        raise FileNotFoundError(
            f"gallery {gallery.path} does not exist yet; create it with:\n"
            f"  facelab enroll --name <person> --gallery {gallery.path} <photos...>"
        )
    return gallery


def _output_for(output: Path | None, source: Path, many: bool) -> Path | None:
    if output is None:
        return None
    if many or output.suffix.lower() not in IMAGE_SUFFIXES:
        return output / f"{source.stem}_annotated.jpg"
    return output


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def cmd_models(args: argparse.Namespace) -> int:
    if not args.download:
        rows = models.status()
        print(f"{'model':<13}{'size':>8}  {'license':<12}{'source':<9}path")
        print("-" * 78)
        for row in rows:
            source = "bundled" if row["bundled"] else ("cache" if row["path"] else "missing")
            print(
                f"{row['key']:<13}{row['size_mb']:>7.2f}M  {row['license']:<12}"
                f"{source:<9}{row['path'] or '-'}"
            )
        print("\ndownload with: facelab models --download all")
        return 0

    keys = list(models.MODELS) if args.download == "all" else [args.download]
    for key in keys:
        models.download(key, force=args.force)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    import numpy

    print(f"facelab      {__version__}")
    print(f"python       {sys.version.split()[0]}")
    print(f"opencv       {cv2.__version__}")
    print(f"numpy        {numpy.__version__}")
    print(f"model dir    {config.download_dir()}")
    print()
    for row in models.status():
        state = "bundled" if row["bundled"] else ("downloaded" if row["path"] else "missing")
        print(f"{row['key']:<13}{state:<11}{row['path'] or '-'}")
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    pipeline = FacePipeline(
        score_threshold=args.score_threshold, detect_emotion=False, detect_identity=False
    )
    payload = []
    for source in args.images:
        path = Path(source)
        image, results = pipeline.analyze_file(path)
        if not args.json:
            _summarise(path, image, results, recognition=False)
        target = _output_for(args.output, path, many=len(args.images) > 1)
        if target is not None:
            _write_image(target, pipeline.render(image, results))
            if not args.json:
                print(f"    wrote {target}")
        payload.append(
            {
                "image": str(path),
                "faces": [analysis.as_dict(index) for index, analysis in enumerate(results)],
            }
        )
    if args.json:
        print(json.dumps(payload, indent=2))
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    gallery = _gallery_from_args(args)
    pipeline = FacePipeline(
        gallery=gallery,
        score_threshold=args.score_threshold,
        detect_emotion=not args.no_emotion,
        detect_identity=not args.no_recognition and gallery is not None,
        recognition_threshold=args.threshold,
    )
    payload = []
    for source in args.images:
        path = Path(source)
        image, results = pipeline.analyze_file(path)
        if not args.json:
            _summarise(path, image, results, recognition=pipeline.uses_recognition)
        target = _output_for(args.output, path, many=len(args.images) > 1)
        if target is not None:
            _write_image(target, pipeline.render(image, results))
            if not args.json:
                print(f"    wrote {target}")
        height, width = image.shape[:2]
        payload.append(
            {
                "image": str(path),
                "width": width,
                "height": height,
                "faces": [analysis.as_dict(index) for index, analysis in enumerate(results)],
            }
        )
    if args.json:
        print(json.dumps(payload[0] if len(payload) == 1 else payload, indent=2))
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    gallery = Gallery(Path(args.gallery).expanduser(), threshold=args.threshold)
    pipeline = FacePipeline(
        gallery=gallery, detect_emotion=False, detect_identity=False,
        recognition_threshold=args.threshold,
    )
    report = pipeline.enroll(args.name, [Path(item) for item in args.images], args.gallery)
    print(f"enrolled {report.added} image(s) for {report.name!r} in {gallery.path}")
    print(f"gallery now holds {len(gallery)} embedding(s) across {len(gallery.names())} identit(y/ies)")
    for path, reason in report.skipped:
        print(f"  skipped {path}: {reason}", file=sys.stderr)
    return 0 if report.added else 2


def cmd_gallery(args: argparse.Namespace) -> int:
    gallery = Gallery(Path(args.path).expanduser(), threshold=args.threshold)
    if not gallery.path.is_file():
        return _error(f"gallery {gallery.path} does not exist")
    if args.remove:
        removed = gallery.remove(args.remove)
        if removed:
            gallery.save()
            print(f"removed {args.remove!r} from {gallery.path}")
            return 0
        return _error(f"{args.remove!r} is not in {gallery.path}")

    if args.json:
        print(
            json.dumps(
                {
                    "path": str(gallery.path),
                    "threshold": gallery.threshold,
                    "identities": {name: gallery.count(name) for name in gallery.names()},
                },
                indent=2,
            )
        )
        return 0
    print(f"{gallery.path}  ({len(gallery)} embeddings, threshold {gallery.threshold})")
    for name in gallery.names():
        print(f"  {name:<24}{gallery.count(name)} embedding(s)")
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    gallery = _gallery_from_args(args)
    pipeline = FacePipeline(
        gallery=gallery,
        score_threshold=args.score_threshold,
        detect_emotion=not args.no_emotion,
        detect_identity=not args.no_recognition and gallery is not None,
        recognition_threshold=args.threshold,
    )
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        return _error(f"could not open video {args.input}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        return _error(f"could not open a video writer for {output}")

    frames = 0
    faces_seen = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            results = pipeline.analyze(frame, smooth=True)
            faces_seen += len(results)
            writer.write(pipeline.render(frame, results))
            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        capture.release()
        writer.release()
    average = faces_seen / frames if frames else 0.0
    print(f"processed {frames} frame(s), {average:.1f} face(s) per frame -> {output}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    grid = (
        tuple(float(value) for value in args.thresholds.split(","))
        if args.thresholds
        else DEFAULT_THRESHOLD_GRID
    )
    report = evaluate_directory(args.data)
    if args.json:
        print(json.dumps(report.as_dict(grid), indent=2))
        return 0
    print(
        f"{report.root}: {len(report.identities)} identities, "
        f"{report.enrolled} enrolled embeddings, {len(report.probes)} probes"
    )
    print(f"  top-1 accuracy     {report.accuracy:.1%}")
    print(f"  mean genuine sim   {report.mean_genuine:.3f}")
    print(f"  mean impostor sim  {report.mean_impostor:.3f}")
    print("  accuracy by threshold")
    for row in report.threshold_table(grid):
        print(f"    {row['threshold']:.3f}  {row['accuracy']:.1%}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    image = read_image(config.SAMPLE_FACE)

    pipeline = FacePipeline(detect_emotion=True, detect_identity=False)
    results = pipeline.analyze(image)
    print("stage 1+3: detection and expression on the bundled sample")
    _summarise(config.SAMPLE_FACE, image, results, recognition=False)
    _write_image(output / "demo.jpg", pipeline.render(image, results))

    print("\nstage 2: recognition")
    try:
        gallery_path = output / "demo_gallery.json"
        gallery_path.unlink(missing_ok=True)  # rebuild it each run
        gallery = Gallery(gallery_path)
        enroll_pipeline = FacePipeline(
            gallery=gallery, detect_emotion=False, detect_identity=False
        )
        report = enroll_pipeline.enroll("eileen_collins", [config.SAMPLE_FACE], gallery.path)
        print(f"  enrolled {report.added} embedding(s) as 'eileen_collins'")
        full = FacePipeline(gallery=gallery, detect_emotion=True, detect_identity=True)
        _, full_results = full.analyze_file(config.SAMPLE_FACE)
        _summarise(config.SAMPLE_FACE, image, full_results, recognition=True)
        _write_image(output / "demo_recognised.jpg", full.render(image, full_results))
    except models.ModelNotFoundError as exc:
        print(f"  skipped: {exc}", file=sys.stderr)

    print(f"\nwrote {output / 'demo.jpg'}")
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facelab",
        description="Face detection, recognition and expression recognition.",
    )
    parser.add_argument("--version", action="version", version=f"facelab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("models", help="list models, or download one")
    p_models.add_argument("--download", choices=[*models.MODELS, "all"], default=None)
    p_models.add_argument("--force", action="store_true", help="re-download even if present")
    p_models.set_defaults(func=cmd_models)

    p_info = sub.add_parser("info", help="versions and model locations")
    p_info.set_defaults(func=cmd_info)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("images", nargs="+", help="image files")
        p.add_argument("-o", "--output", type=Path, default=None, help="annotated output path")
        p.add_argument("--score-threshold", type=float, default=0.6)
        p.add_argument("--json", action="store_true", help="print machine-readable JSON")

    p_detect = sub.add_parser("detect", help="detect faces and draw boxes")
    add_common(p_detect)
    p_detect.set_defaults(func=cmd_detect)

    p_analyze = sub.add_parser("analyze", help="full pipeline: detect, expression, identity")
    add_common(p_analyze)
    p_analyze.add_argument("--gallery", type=Path, default=None, help="gallery JSON to match against")
    p_analyze.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                           help="cosine similarity needed to accept a match")
    p_analyze.add_argument("--no-emotion", action="store_true")
    p_analyze.add_argument("--no-recognition", action="store_true")
    p_analyze.set_defaults(func=cmd_analyze)

    p_enroll = sub.add_parser("enroll", help="add a person's photos to a gallery")
    p_enroll.add_argument("--name", required=True, help="identity label")
    p_enroll.add_argument("--gallery", type=Path, default=Path("gallery.json"))
    p_enroll.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_enroll.add_argument("images", nargs="+", help="photos of that person")
    p_enroll.set_defaults(func=cmd_enroll)

    p_gallery = sub.add_parser("gallery", help="inspect or edit a gallery")
    p_gallery.add_argument("path", nargs="?", default="gallery.json")
    p_gallery.add_argument("--remove", metavar="NAME", default=None)
    p_gallery.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_gallery.add_argument("--json", action="store_true")
    p_gallery.set_defaults(func=cmd_gallery)

    p_video = sub.add_parser("video", help="annotate a video file")
    p_video.add_argument("input", help="input video")
    p_video.add_argument("-o", "--output", type=Path, default=Path("out/annotated.mp4"))
    p_video.add_argument("--gallery", type=Path, default=None)
    p_video.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_video.add_argument("--score-threshold", type=float, default=0.6)
    p_video.add_argument("--max-frames", type=int, default=None)
    p_video.add_argument("--no-emotion", action="store_true")
    p_video.add_argument("--no-recognition", action="store_true")
    p_video.set_defaults(func=cmd_video)

    p_evaluate = sub.add_parser(
        "evaluate", help="leave-one-out recognition accuracy on a folder of identities"
    )
    p_evaluate.add_argument("data", help="directory of <identity>/<images>")
    p_evaluate.add_argument(
        "--thresholds", default=None, help="comma separated thresholds to sweep"
    )
    p_evaluate.add_argument("--json", action="store_true")
    p_evaluate.set_defaults(func=cmd_evaluate)

    p_demo = sub.add_parser("demo", help="run everything on the bundled sample image")
    p_demo.add_argument("-o", "--output", type=Path, default=Path("out"))
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except models.ModelNotFoundError as exc:
        return _error(str(exc))
    except (FileNotFoundError, ValueError) as exc:
        return _error(str(exc))
    except KeyboardInterrupt:  # pragma: no cover
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
