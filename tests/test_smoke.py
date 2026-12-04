"""Fast sanity checks: the extension loads, the GPU works, basic lifecycle is sound.

If these fail, nothing else will work. Typical causes: the extension was not
built/installed (run `pip install .`), or the GPU/driver is unusable.
"""

import numpy as np

import cuapriltags


def test_blank_image_returns_empty(det1080):
    # The first detect() also proves the library's GPU kernels run on this GPU
    # (on newer GPUs they are JIT-compiled from PTX on first use).
    assert det1080.detect(np.zeros((1080, 1920, 3), np.uint8)) == []
    assert det1080.detect(np.full((1080, 1920, 3), 255, np.uint8)) == []


def test_close_is_idempotent():
    d = cuapriltags.Detector(640, 480)
    assert not d.closed
    d.close()
    assert d.closed
    d.close()  # second close is a no-op, not an error


def test_context_manager():
    with cuapriltags.Detector(640, 480) as d:
        assert d.detect(np.zeros((480, 640, 3), np.uint8)) == []
    assert d.closed
