"""Shared test helpers: synthetic tag scenes, corner matching, fixtures, CLI options.

Most tests do not need a camera. They render tag36h11 tags with OpenCV at a known
position, run the GPU detector, and compare the result with the ground truth.

Coordinate convention used by every helper here: pixel (x, y) is the *center* of
pixel column x / row y, so a pixel's left edge is at x - 0.5. Ground-truth corners
are the outer corners of the tag's black square in that convention.
"""

import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytest

import cuapriltags

DICT_36H11 = cv2.aruco.DICT_APRILTAG_36h11


# ---------------------------------------------------------------------------
# Command-line options (used by test_camera.py)
# ---------------------------------------------------------------------------

def pytest_addoption(parser):
    parser.addoption("--tag-id", type=int, default=None,
                     help="expected tag id shown on the remote screen (camera tests)")
    parser.addoption("--video-device", default="/dev/video0", help="capture device for camera tests")


# ---------------------------------------------------------------------------
# Scene rendering
# ---------------------------------------------------------------------------

@dataclass
class Scene:
    """A synthetic image plus ground truth for every tag drawn into it."""

    image: np.ndarray                                # (H, W, 3) uint8 RGB
    ids: list = field(default_factory=list)          # tag ids, in drawing order
    corners: list = field(default_factory=list)      # per tag: (4, 2) TL, TR, BR, BL of the black square


def tag_image(tag_id: int, side: int, dictionary=DICT_36H11) -> np.ndarray:
    """Grayscale image of one tag, `side` pixels wide, black border included (no white margin)."""
    d = cv2.aruco.getPredefinedDictionary(dictionary)
    return cv2.aruco.generateImageMarker(d, tag_id, side, borderBits=1)


def square_corners(cx, cy, side, angle_deg=0.0) -> np.ndarray:
    """TL, TR, BR, BL corners of a square centered at (cx, cy), rotated by angle_deg.

    "TL" here means the tag's own top-left corner: after a 90 degree rotation it
    is no longer at the top-left of the image, which is the point of the
    rotation tests.
    """
    h = side / 2.0
    pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=np.float64)
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ rot.T + [cx, cy]


def add_tag(scene: Scene, tag_id: int, dst_corners, dictionary=DICT_36H11, record=True) -> None:
    """Draw a tag so its black square's TL, TR, BR, BL land exactly on dst_corners.

    Works for any quadrilateral (rotation, perspective) via a homography. Tags are
    combined with np.minimum, so they must not overlap.
    """
    dst = np.asarray(dst_corners, dtype=np.float64)

    # Render the source tag at roughly the destination size (a multiple of 8 =
    # 6 data cells + 2 border cells for tag36h11) to avoid aliasing when warping.
    longest_edge = np.max(np.linalg.norm(dst - np.roll(dst, 1, axis=0), axis=1))
    side = int(max(8, np.ceil(longest_edge / 8) * 8))
    pad = side // 4  # white quiet zone around the tag, needed for detection
    tag = cv2.copyMakeBorder(tag_image(tag_id, side, dictionary), pad, pad, pad, pad,
                             cv2.BORDER_CONSTANT, value=255)

    # Outer edges of the black square in the source image, in pixel-center coordinates.
    lo, hi = pad - 0.5, pad + side - 0.5
    src = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=np.float64)
    H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))

    h, w = scene.image.shape[:2]
    warped = cv2.warpPerspective(tag, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    scene.image[:] = np.minimum(scene.image, warped[:, :, None])  # paint dark pixels only
    if record:
        scene.ids.append(tag_id)
        scene.corners.append(dst.astype(np.float32))


def make_scene(width=1920, height=1080, tags=(), background=255) -> Scene:
    """Render a scene. `tags` is an iterable of (tag_id, dst_corners)."""
    scene = Scene(np.full((height, width, 3), background, np.uint8))
    for tag_id, corners in tags:
        add_tag(scene, tag_id, corners)
    return scene


def grid_tags(ids, width, height, side, cols=None):
    """Place tags of size `side` on a grid, centers 1.6 * side apart (leaves a quiet zone).

    Returns [(tag_id, corners), ...] ready for make_scene(). Fails loudly if the
    grid does not fit, rather than silently drawing tags off-screen.
    """
    margin, spacing = 0.9 * side, 1.6 * side
    cols = cols or max(1, int((width - 2 * margin) // spacing) + 1)
    out = []
    for k, tag_id in enumerate(ids):
        r, c = divmod(k, cols)
        cx, cy = margin + c * spacing, margin + r * spacing
        assert cx + 0.8 * side <= width and cy + 0.8 * side <= height, "grid does not fit"
        out.append((tag_id, square_corners(cx, cy, side)))
    return out


# ---------------------------------------------------------------------------
# Comparing detections with ground truth
# ---------------------------------------------------------------------------

def expected_detector_order(gt_tl_tr_br_bl) -> np.ndarray:
    """Reorder ground-truth corners (TL, TR, BR, BL) into cuAprilTags' order (BR, BL, TL, TR)."""
    return np.roll(np.asarray(gt_tl_tr_br_bl), -2, axis=0)


def corner_error(det_corners, gt_tl_tr_br_bl) -> float:
    """Largest corner distance in pixels, assuming the documented corner order."""
    diff = np.asarray(det_corners, np.float64) - expected_detector_order(gt_tl_tr_br_bl)
    return float(np.max(np.linalg.norm(diff, axis=1)))


def match_corners(det_corners, gt_corners):
    """Order-agnostic corner comparison.

    Tries all 4 cyclic shifts in both winding directions and returns
    (max_error_px, (shift, reversed)) for the best one. Use it to compare
    detectors whose corner conventions differ (e.g. OpenCV vs cuAprilTags).
    Use corner_error() when the order itself should be checked.
    """
    best = (np.inf, None)
    det = np.asarray(det_corners, np.float64)
    gt = np.asarray(gt_corners, np.float64)
    for reversed_, order in ((False, det), (True, det[::-1])):
        for shift in range(4):
            err = np.max(np.linalg.norm(np.roll(order, -shift, axis=0) - gt, axis=1))
            if err < best[0]:
                best = (err, (shift, reversed_))
    return best


def by_id(detections):
    """{id: Detection}. Detection order is not stable, so tests look tags up by id."""
    return {d.id: d for d in detections}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def det1080():
    """One 1920x1080 detector shared by the whole session (creation costs ~0.1 s)."""
    with cuapriltags.Detector(1920, 1080) as d:
        yield d


@pytest.fixture(scope="session")
def tag_id_option(request):
    """Expected live tag id from --tag-id or the APRILTAG_ID env var (None = don't check)."""
    v = request.config.getoption("--tag-id")
    if v is None and os.environ.get("APRILTAG_ID"):
        v = int(os.environ["APRILTAG_ID"])
    return v
