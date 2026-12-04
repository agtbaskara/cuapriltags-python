"""Pose estimation (R, t) against synthetic renders with a known camera and tag pose.

Ground truth is built in OpenCV's convention: the tag frame has x right, y down,
z into the tag. cuAprilTags reports the tag frame rotated 180 degrees about z
(x left, y up, z into the tag), so R_detected = R_gt @ diag(-1, -1, 1).
Translation is the tag center either way, so it is compared directly.

`orientation` is returned exactly as NVIDIA stores it: 9 floats, column-major.
rotation_matrix() below is the documented way to turn it into a 3x3 matrix, so
these tests also check that the documentation is right.
"""

import cv2
import numpy as np
import pytest

import cuapriltags
from conftest import make_scene

# Virtual pinhole camera, no lens distortion (the library expects undistorted images).
W, H = 1920, 1080
FX = FY = 1400.0
CX, CY = W / 2, H / 2
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], np.float64)
TAG_SIZE = 0.2  # metres, black-square edge

# Black-square corners in the tag frame (OpenCV convention), in TL, TR, BR, BL
# order, the order add_tag() expects.
TAG_CORNERS_3D = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float64) * TAG_SIZE / 2

# The library's tag frame relative to ours: 180 degrees about z.
LIBRARY_FRAME = np.diag([-1.0, -1.0, 1.0])

POSES = [
    # (rotation vector in degrees about x, y, z), (translation in metres)
    ((0, 0, 0), (0.0, 0.0, 1.0)),          # facing the camera, 1 m away
    ((20, 0, 0), (0.05, -0.03, 1.2)),
    ((0, -25, 10), (-0.10, 0.05, 0.9)),
    ((15, 20, -30), (0.12, 0.08, 1.5)),
]


def render(rotation_deg, translation):
    """Project the tag with the given pose and draw it. Returns (scene, R_gt, t_gt)."""
    rvec = np.deg2rad(np.asarray(rotation_deg, np.float64))
    R, _ = cv2.Rodrigues(rvec)
    tvec = np.asarray(translation, np.float64)
    img_pts, _ = cv2.projectPoints(TAG_CORNERS_3D, rvec, tvec, K, None)
    return make_scene(W, H, tags=[(8, img_pts.reshape(4, 2))]), R, tvec


def rotation_matrix(tag):
    """3x3 rotation from the raw column-major orientation (as documented in cuapriltags)."""
    return tag.orientation.reshape(3, 3, order="F").astype(np.float64)


def rotation_error_deg(R_a, R_b):
    """Angle of the rotation that takes R_a to R_b."""
    cos = (np.trace(R_a.T @ R_b) - 1) / 2
    return np.rad2deg(np.arccos(np.clip(cos, -1, 1)))


@pytest.fixture(scope="module")
def pose_det():
    with cuapriltags.Detector(W, H, intrinsics=(FX, FY, CX, CY), tag_size=TAG_SIZE) as d:
        yield d


@pytest.mark.parametrize("rotation_deg,translation", POSES)
def test_pose(pose_det, rotation_deg, translation):
    scene, R_gt, t_gt = render(rotation_deg, translation)
    (tag,) = pose_det.detect(scene.image)
    R = rotation_matrix(tag)
    # A proper rotation (orthonormal, det +1)...
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-3)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-3)
    # ...matching the ground truth. A transposed (row-major) reading would fail here.
    err = rotation_error_deg(R_gt @ LIBRARY_FRAME, R)
    assert err < 2.0, f"rotation error {err:.2f} deg"
    rel_err = np.linalg.norm(tag.translation - t_gt) / np.linalg.norm(t_gt)
    assert rel_err < 0.02, f"t={tag.translation} gt={t_gt} relative error {rel_err:.2%}"


def test_translation_scales_with_tag_size():
    """tag_size only sets the unit: the same image with tag_size in mm gives t in mm."""
    scene, _, t_gt = render(*POSES[1])
    with cuapriltags.Detector(W, H, intrinsics=(FX, FY, CX, CY), tag_size=TAG_SIZE * 1000) as d:
        (tag,) = d.detect(scene.image)
    np.testing.assert_allclose(tag.translation, t_gt * 1000, rtol=0.02)
