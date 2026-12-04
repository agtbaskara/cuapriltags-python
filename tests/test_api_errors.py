"""Input handling: bad input must raise a clear Python error (never crash).

The binding never converts or copies input on the CPU. Arrays whose rows are packed
RGB bytes are accepted (including crops of wider images). Every other memory layout
is rejected with a ValueError telling the caller to use np.ascontiguousarray."""

import numpy as np
import pytest

import cuapriltags
from conftest import make_scene, square_corners

# --- invalid images ----------------------------------------------------------

def test_wrong_size(det1080):
    with pytest.raises(ValueError, match="1280x720"):
        det1080.detect(np.zeros((720, 1280, 3), np.uint8))


@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int8])
def test_wrong_dtype(det1080, dtype):
    with pytest.raises(ValueError, match="uint8"):
        det1080.detect(np.zeros((1080, 1920, 3), dtype))


@pytest.mark.parametrize("shape", [(1080, 1920), (1080, 1920, 4), (1080, 1920, 1), (3, 1080, 1920)],
                         ids=["gray", "rgba", "1-channel", "channel-first"])
def test_wrong_shape(det1080, shape):
    with pytest.raises(ValueError):
        det1080.detect(np.zeros(shape, np.uint8))


# --- valid but unusual memory layouts ------------------------------------------

@pytest.fixture(scope="module")
def tag_scene():
    """A contiguous 1080p RGB image with tag 101."""
    return make_scene(tags=[(101, square_corners(700.5, 400.5, 280))]).image


def assert_same_as_contiguous(det, view, reference_image):
    """`view` holds the same pixels as `reference_image` but with a different memory layout."""
    np.testing.assert_array_equal(view, reference_image)  # guard: same pixel values
    ref = det.detect(reference_image)
    got = det.detect(view)
    assert [t.id for t in got] == [t.id for t in ref] == [101]
    np.testing.assert_allclose(got[0].corners, ref[0].corners, atol=1e-3)


def test_padded_rows(det1080, tag_scene):
    # A crop of a wider image: rows are 2000 px apart in memory. Goes to the GPU
    # without a copy, so this checks the row pitch handling in the C++ upload.
    wide = np.full((1080, 2000, 3), 7, np.uint8)
    wide[:, :1920] = tag_scene
    view = wide[:, :1920]
    assert view.strides[0] == 2000 * 3
    assert_same_as_contiguous(det1080, view, tag_scene)


@pytest.mark.parametrize("make_view", [
    lambda img: np.repeat(img, 2, axis=1)[:, ::2],                           # every other column
    lambda img: np.ascontiguousarray(img.transpose(2, 0, 1)).transpose(1, 2, 0),  # channel-first data
    lambda img: np.ascontiguousarray(img[::-1])[::-1],                       # negative row stride
], ids=["column-strided", "channel-first", "flipped"])
def test_unsupported_layouts_rejected(det1080, tag_scene, make_view):
    view = make_view(tag_scene)
    np.testing.assert_array_equal(view, tag_scene)        # same pixels, different layout
    with pytest.raises(ValueError, match="ascontiguousarray"):
        det1080.detect(view)
    # The suggested fix works and gives the normal result.
    assert [t.id for t in det1080.detect(np.ascontiguousarray(view))] == [101]


# --- detector lifecycle and constructor arguments ------------------------------

def test_use_after_close():
    d = cuapriltags.Detector(640, 480)
    d.close()
    with pytest.raises(RuntimeError, match="closed"):
        d.detect(np.zeros((480, 640, 3), np.uint8))


@pytest.mark.parametrize("kwargs", [
    dict(width=0, height=480),
    dict(width=640, height=0),
    dict(width=-1, height=480),
    dict(width=70000, height=480),          # above the library's uint16 limit
    dict(width=640, height=480, tile_size=0),
    dict(width=640, height=480, max_tags=0),
    dict(width=640, height=480, tag_size=0),
    dict(width=640, height=480, tag_size=float("nan")),
])
def test_invalid_constructor_args(kwargs):
    with pytest.raises(ValueError):
        cuapriltags.Detector(**kwargs)


@pytest.mark.parametrize("intr", [(1, 2, 3), (1, 2, 3, 4, 5)])
def test_invalid_intrinsics(intr):
    with pytest.raises(ValueError):
        cuapriltags.Detector(640, 480, intrinsics=intr)
