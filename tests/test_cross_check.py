"""Compare cuAprilTags (GPU) with OpenCV's CPU AprilTag detector on the same images.

An independent implementation guards against errors in our own ground-truth
rendering. The two libraries order corners differently, so corners are compared
with the order-agnostic match_corners().
"""

import cv2
import numpy as np
import pytest

from conftest import by_id, grid_tags, make_scene, match_corners, square_corners


def cpu_detect(rgb):
    """OpenCV tag36h11 detection -> {id: (4, 2) corners}."""
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                                       cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


SCENES = {
    "grid": lambda: make_scene(tags=grid_tags([1, 50, 100, 200, 300, 400], 1920, 1080, 220)),
    "rotated": lambda: make_scene(tags=[(33, square_corners(600, 500, 300, 25)),
                                        (34, square_corners(1300, 500, 260, -60))]),
    "tilted": lambda: make_scene(tags=[(35, np.array([[700, 350], [1250, 420], [1200, 760], [740, 700]]))]),
}


@pytest.mark.parametrize("name", list(SCENES))
def test_matches_opencv(det1080, name):
    scene = SCENES[name]()
    gpu = by_id(det1080.detect(scene.image))
    cpu = cpu_detect(scene.image)
    assert set(gpu) == set(cpu) == set(scene.ids)      # same tags found by both, and all of them
    for tag_id in gpu:
        assert match_corners(gpu[tag_id].corners, cpu[tag_id])[0] < 2.0
