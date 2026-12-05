"""Five-point alignment, the preprocessing every face model here expects.

Detection gives us five landmarks (eyes, nose, mouth corners).  Warping those
onto a fixed reference layout removes most of the in-plane rotation and scale
variation, which is what the expression and recognition models were trained on.
Skipping this step is the most common reason a pipeline "works" on one photo
and falls apart on the next.
"""

from __future__ import annotations

import cv2
import numpy as np

ALIGNED_SIZE = 112

# The ArcFace reference layout used by the OpenCV Zoo models (112x112).
REFERENCE_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],  # right eye
        [73.5318, 51.5014],  # left eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # right mouth corner
        [70.7299, 92.2041],  # left mouth corner
    ],
    dtype=np.float32,
)


def align_face(image: np.ndarray, landmarks: np.ndarray, size: int = ALIGNED_SIZE) -> np.ndarray:
    """Warp ``image`` so ``landmarks`` land on the reference layout."""
    points = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(
        points, REFERENCE_LANDMARKS, method=cv2.LMEDS
    )
    if matrix is None:
        raise ValueError("could not estimate an alignment transform from the landmarks")
    return cv2.warpAffine(
        image,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
