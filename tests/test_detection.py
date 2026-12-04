"""Detection correctness on synthetic images (GPU required, no camera).

Each test renders tags at known positions (see conftest.py) and checks ids,
corners, and the absence of false positives.
"""

import cv2
import numpy as np
import pytest

import cuapriltags
from conftest import Scene, add_tag, by_id, corner_error, grid_tags, make_scene, square_corners

# The detector places corners ~1 px inside the black border (sqrt(2) px diagonally),
# so 2 px is the tightest tolerance that is not flaky.
CORNER_TOL_PX = 2.0


def detect_one(det, scene):
    """Detect and require exactly one tag."""
    tags = det.detect(scene.image)
    assert len(tags) == 1, f"expected 1 tag, got {[t.id for t in tags]}"
    return tags[0]


# --- ids and corners -------------------------------------------------------

@pytest.mark.parametrize("tag_id", [0, 1, 293, 586])  # first, second, middle, last id of the family
def test_single_tag_id(det1080, tag_id):
    scene = make_scene(tags=[(tag_id, square_corners(960, 540, 300))])
    t = detect_one(det1080, scene)
    assert t.id == tag_id
    assert t.hamming_error == 0    # clean render: no bit errors to correct
    assert t.orientation is None and t.translation is None   # no intrinsics -> no pose


@pytest.mark.parametrize("flipped_cells,expected", [
    ([], [(77, 0)]),
    ([(2, 2)], [(77, 1)]),
    ([(2, 2), (4, 5)], [(77, 2)]),
    ([(2, 2), (4, 5), (5, 3)], []),        # measured: the library corrects at most 2 bits
])
def test_hamming_error(det1080, flipped_cells, expected):
    """Damage data cells on purpose: hamming_error must report how many bits were corrected."""
    side, cx, cy = 320, 960, 540              # 8 cells of 40 px: border, 6 data cells, border
    cell = side // 8
    x0, y0 = cx - side // 2, cy - side // 2
    img = make_scene(tags=[(77, square_corners(cx - 0.5, cy - 0.5, side))]).image
    for row, col in flipped_cells:
        block = img[y0 + row * cell: y0 + (row + 1) * cell, x0 + col * cell: x0 + (col + 1) * cell]
        block[:] = 255 - block                # invert one cell = flip one bit
    assert [(t.id, t.hamming_error) for t in det1080.detect(img)] == expected


def test_corner_accuracy(det1080):
    # Non-integer center to make sure we are not only accurate on the pixel grid.
    scene = make_scene(tags=[(7, square_corners(800.3, 450.7, 260))])
    t = detect_one(det1080, scene)
    assert corner_error(t.corners, scene.corners[0]) < CORNER_TOL_PX
    np.testing.assert_allclose(t.corners.mean(axis=0), scene.corners[0].mean(axis=0), atol=1.0)


@pytest.mark.parametrize("angle", [0, 90, 180, 270, 30, -30])
def test_corner_order_convention(det1080, angle):
    """corners = BR, BL, TL, TR of the tag itself at any rotation (docs/API.md).

    corner_error() assumes that order, so a different order shows up as a large error.
    """
    scene = make_scene(tags=[(42, square_corners(960, 540, 300, angle))])
    t = detect_one(det1080, scene)
    assert t.id == 42
    assert corner_error(t.corners, scene.corners[0]) < CORNER_TOL_PX


def test_multiple_tags(det1080):
    ids = [3, 17, 99, 150, 200, 311, 400, 455, 512, 586]
    scene = make_scene(tags=grid_tags(ids, 1920, 1080, 180))
    tags = det1080.detect(scene.image)
    assert sorted(t.id for t in tags) == sorted(ids)   # each exactly once
    found = by_id(tags)
    for tag_id, gt in zip(scene.ids, scene.corners):
        assert corner_error(found[tag_id].corners, gt) < CORNER_TOL_PX


def test_perspective_tilt(det1080):
    # An irregular quadrilateral, as seen when the tag is tilted away from the camera.
    dst = np.array([[700, 350], [1250, 420], [1200, 760], [740, 700]], np.float64)
    scene = make_scene(tags=[(123, dst)])
    t = detect_one(det1080, scene)
    assert t.id == 123
    assert corner_error(t.corners, dst) < CORNER_TOL_PX


# --- size and image quality --------------------------------------------------

SIZES = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256, 512, 900]   # black-square edge, px
MIN_RELIABLE_SIDE = 40  # measured: 24 px is the smallest detected, assert with margin


def test_scale_sweep(det1080, capsys):
    detected = {}
    for side in SIZES:
        scene = make_scene(tags=[(5, square_corners(960, 540, side))])
        detected[side] = [t.id for t in det1080.detect(scene.image)] == [5]
    with capsys.disabled():  # informational, shows up even without -s
        smallest = min((s for s, ok in detected.items() if ok), default=None)
        print(f"\n  scale sweep: {detected}  -> smallest detected side: {smallest}px")
    for side, ok in detected.items():
        if side >= MIN_RELIABLE_SIDE:
            assert ok, f"tag of side {side}px not detected"


def test_noise_and_blur(det1080):
    rng = np.random.default_rng(0)
    scene = make_scene(tags=grid_tags([10, 11, 12], 1920, 1080, 200))
    img = cv2.GaussianBlur(scene.image, (5, 5), 1.2).astype(np.float32)
    img += rng.normal(0, 12, img.shape)              # sensor-like noise, sigma 12 grey levels
    img = np.clip(img, 0, 255).astype(np.uint8)
    assert sorted(t.id for t in det1080.detect(img)) == [10, 11, 12]


def test_low_contrast(det1080):
    scene = make_scene(tags=[(77, square_corners(960, 540, 300))])
    img = (scene.image.astype(np.float32) * 0.35 + 90).astype(np.uint8)  # black=90, white=179
    assert [t.id for t in det1080.detect(img)] == [77]


# --- things that must NOT be detected ---------------------------------------

def test_no_false_positives(det1080):
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    yy, xx = np.indices((1080, 1920))
    checkerboard = (((yy // 40) + (xx // 40)) % 2 * 255).astype(np.uint8)  # 40 px squares
    checkerboard = np.repeat(checkerboard[:, :, None], 3, axis=2)
    for name, img in (("noise", noise), ("checkerboard", checkerboard)):
        assert det1080.detect(img) == [], name


def test_inverted_tag_not_detected(det1080):
    # White-on-black tags are a different (non-standard) target and must be ignored.
    scene = make_scene(tags=[(9, square_corners(960, 540, 300))])
    assert [t.id for t in det1080.detect(scene.image)] == [9]   # sanity: normal tag is found
    assert det1080.detect(255 - scene.image) == []


@pytest.mark.parametrize("family", [cv2.aruco.DICT_4X4_50, cv2.aruco.DICT_APRILTAG_25h9,
                                    cv2.aruco.DICT_APRILTAG_16h5],
                         ids=["aruco4x4", "tag25h9", "tag16h5"])
def test_other_families_ignored(det1080, family):
    scene = Scene(np.full((1080, 1920, 3), 255, np.uint8))
    for k, (_, corners) in enumerate(grid_tags(range(6), 1920, 1080, 200)):
        add_tag(scene, k, corners, dictionary=family)
    # Sanity: the markers are really there (OpenCV finds them in their own family),
    # otherwise "nothing detected" below would prove nothing.
    cpu = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(family))
    _, cpu_ids, _ = cpu.detectMarkers(cv2.cvtColor(scene.image, cv2.COLOR_RGB2GRAY))
    assert cpu_ids is not None and len(cpu_ids) == 6
    assert det1080.detect(scene.image) == []


def test_no_stale_results(det1080):
    """Results must come from the current frame, never left over from the previous one."""
    with_tag = make_scene(tags=[(31, square_corners(960, 540, 300))]).image
    blank = np.full((1080, 1920, 3), 255, np.uint8)
    for _ in range(3):
        assert [t.id for t in det1080.detect(with_tag)] == [31]
        assert det1080.detect(blank) == []


# --- detector options --------------------------------------------------------

def test_max_tags_limit():
    ids = list(range(20))
    scene = make_scene(tags=grid_tags(ids, 1920, 1080, 120))
    with cuapriltags.Detector(1920, 1080) as full:
        assert len(full.detect(scene.image)) == 20   # sanity: all 20 are detectable
    # Expect the library to print "Tags array full" to stderr here.
    with cuapriltags.Detector(1920, 1080, max_tags=5) as d:
        tags = d.detect(scene.image)
        assert len(tags) == 5
        assert set(t.id for t in tags) <= set(ids)
        # The detector must keep working normally after overflowing.
        tags = d.detect(make_scene(tags=[(1, square_corners(960, 540, 300))]).image)
        assert [t.id for t in tags] == [1]


@pytest.mark.parametrize("w,h", [(640, 480), (1280, 720), (1920, 1080), (2560, 1080), (3840, 2160)])
def test_resolutions(w, h):
    side = min(w, h) // 3
    scene = make_scene(w, h, tags=[(55, square_corners(w / 2, h / 2, side))])
    with cuapriltags.Detector(w, h) as d:
        t = d.detect(scene.image)
    assert [x.id for x in t] == [55]
    assert corner_error(t[0].corners, scene.corners[0]) < CORNER_TOL_PX


# --- channel order -------------------------------------------------------------

def colour_tag_scene():
    """A tag whose visibility depends on the channel order.

    Dark cells are pure blue, light cells pure red. As RGB, red is brighter than
    blue in the library's grayscale conversion, so the tag reads correctly. With
    R and B swapped the contrast inverts and the tag disappears.
    """
    scene = make_scene(tags=[(64, square_corners(960, 540, 300))])
    dark = scene.image[:, :, 0] < 128
    rgb = np.empty_like(scene.image)
    rgb[dark] = (0, 0, 255)
    rgb[~dark] = (255, 0, 0)
    return rgb


def test_input_is_interpreted_as_rgb(det1080):
    """The library expects RGB. BGR input (e.g. raw OpenCV frames) must be converted by the caller."""
    rgb = colour_tag_scene()
    assert [t.id for t in det1080.detect(rgb)] == [64]
    assert det1080.detect(np.ascontiguousarray(rgb[:, :, ::-1])) == []   # same pixels as BGR -> lost
