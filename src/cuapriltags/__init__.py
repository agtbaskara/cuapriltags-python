"""Python binding for NVIDIA cuAprilTags: CUDA AprilTag (tag36h11) detection.

    with cuapriltags.Detector(1920, 1080) as det:
        for tag in det.detect(rgb):           # (H, W, 3) uint8 RGB
            print(tag.id, tag.corners)

Arguments, fields and conventions: see the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from . import _cuapriltags as _c

__all__ = ["Detector", "Detection"]


@dataclass(frozen=True)
class Detection:
    """One detected tag (NVIDIA's cuAprilTagsID_t).

    id: tag36h11 id (0..586).
    hamming_error: bits corrected (0..2).
    corners: (4, 2) float32 pixels (x, y): bottom-right, bottom-left, top-left, top-right.
    orientation: (9,) float32 column-major rotation, ``reshape(3, 3, order="F")``, None without intrinsics.
    translation: (3,) float32 tag centre in camera coordinates, unit of tag_size, None without intrinsics.
    """

    id: int
    hamming_error: int
    corners: np.ndarray
    orientation: Optional[np.ndarray] = None
    translation: Optional[np.ndarray] = None


class Detector:
    """cuAprilTags detector for one image size (nvCreateAprilTagsDetector).

    Args:
        width, height: image size in pixels.
        tile_size: adaptive threshold window (Isaac ROS default 4).
        max_tags: most tags returned per image.
        intrinsics: optional (fx, fy, cx, cy) in pixels, enables the pose.
        tag_size: edge of the tag's black square, also the unit of the translation.
    """

    def __init__(
        self,
        width: int,
        height: int,
        tile_size: int = 4,
        max_tags: int = 64,
        intrinsics: Optional[Sequence[float]] = None,
        tag_size: float = 1.0,
    ):
        self._det = _c.Detector(width, height, tile_size=tile_size, max_tags=max_tags,
                                intrinsics=intrinsics, tag_size=tag_size)

    @property
    def width(self) -> int:
        return self._det.width

    @property
    def height(self) -> int:
        return self._det.height

    @property
    def closed(self) -> bool:
        return self._det.closed

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect tags in an (H, W, 3) uint8 RGB image (cuAprilTagsDetect). Order is not stable."""
        raw = self._det.detect(image)
        orientation, translation = raw["orientation"], raw["translation"]
        return [
            Detection(
                id=int(raw["id"][i]),
                hamming_error=int(raw["hamming_error"][i]),
                corners=raw["corners"][i],
                orientation=None if orientation is None else orientation[i],
                translation=None if translation is None else translation[i],
            )
            for i in range(len(raw["id"]))
        ]

    def close(self) -> None:
        """Free the detector and its GPU memory (cuAprilTagsDestroy). Safe to call twice."""
        self._det.close()

    def __enter__(self) -> "Detector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<cuapriltags.Detector {self.width}x{self.height} {'closed' if self.closed else 'open'}>"
