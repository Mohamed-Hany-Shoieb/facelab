"""Drawing results onto an image.

Kept deliberately plain: boxes, landmarks, a two-line label with a filled
background so the text stays readable on both bright and dark photos.
"""

from __future__ import annotations

import cv2
import numpy as np

EMOTION_COLORS: dict[str, tuple[int, int, int]] = {
    "angry": (60, 60, 220),
    "disgust": (60, 140, 60),
    "fearful": (150, 60, 180),
    "happy": (60, 190, 60),
    "neutral": (180, 180, 180),
    "sad": (210, 150, 60),
    "surprised": (40, 180, 230),
}
MATCH_COLOR = (60, 190, 60)
UNKNOWN_COLOR = (150, 150, 150)
LANDMARK_COLOR = (0, 255, 255)


def _label(
    image: np.ndarray, origin: tuple[int, int], lines: list[str], color: tuple[int, int, int]
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    width = max(size[0] for size in sizes) + 8
    line_height = max(size[1] for size in sizes) + 6
    height = line_height * len(lines) + 4

    x, y = origin
    height_img, width_img = image.shape[:2]
    x = max(0, min(x, width_img - width))
    y = max(0, min(y, height_img - height))
    cv2.rectangle(image, (x, y), (x + width, y + height), color, -1)
    for index, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (x + 4, y + 4 + line_height * (index + 1) - 6),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def annotate(
    image: np.ndarray,
    results: list["FaceAnalysis"],  # noqa: F821 - forward reference, see pipeline
    show_identity: bool = True,
    show_emotion: bool = True,
    show_landmarks: bool = True,
    thickness: int = 2,
) -> np.ndarray:
    """Return a copy of ``image`` with every analysed face drawn on it."""
    output = image.copy()
    for analysis in results:
        face = analysis.face
        identity = analysis.identity
        # When recognition runs, the box colour answers "is this a match?".
        # Otherwise it carries the expression, so the two are never confused.
        if identity is not None:
            colour = MATCH_COLOR if identity.matched else UNKNOWN_COLOR
        elif show_emotion and analysis.emotion is not None:
            colour = EMOTION_COLORS.get(analysis.emotion.label, UNKNOWN_COLOR)
        else:
            colour = UNKNOWN_COLOR

        cv2.rectangle(
            output,
            (face.x, face.y),
            (face.x + face.width, face.y + face.height),
            colour,
            thickness,
        )
        if show_landmarks:
            for point in face.landmarks:
                cv2.circle(
                    output, (int(point[0]), int(point[1])), 2, LANDMARK_COLOR, -1, cv2.LINE_AA
                )

        lines: list[str] = []
        if show_identity and identity is not None:
            if identity.matched and identity.name:
                lines.append(f"{identity.name}  {identity.similarity:.2f}")
            else:
                lines.append(f"unknown  {identity.similarity:.2f}")
        if show_emotion and analysis.emotion is not None:
            lines.append(f"{analysis.emotion.label}  {analysis.emotion.confidence:.0%}")
        if lines:
            _label(output, (face.x, face.y - (len(lines) * 24 + 4)), lines, colour)
    return output
