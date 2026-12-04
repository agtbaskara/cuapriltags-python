"""Live tests with a V4L2 capture device that shows a tag36h11 tag.

Run:  pytest -m camera [--tag-id N] [--video-device /dev/videoX]

Needs a tag36h11 tag visible on the captured screen. Skipped automatically when
the device does not exist or cannot be opened.
"""
import os

import cv2
import pytest

import cuapriltags

pytestmark = pytest.mark.camera
W, H, N_FRAMES = 1920, 1080, 90   # 1.5 s at 60 fps
FORMATS = ["YUYV", "NV12", "YU12", "MJPG"]   # common V4L2 pixel formats (unsupported ones are skipped)


def open_capture(device, fourcc):
    """Open the device in the given pixel format at W x H, or skip the test if impossible."""
    if not os.path.exists(device):
        pytest.skip(f"{device} not present")
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        pytest.skip(f"cannot open {device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 60)
    actual = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    if actual != fourcc:
        cap.release()
        pytest.skip(f"{device} does not offer {fourcc} at {W}x{H}")
    for _ in range(10):  # let the stream settle
        cap.read()
    return cap


@pytest.mark.parametrize("fourcc", FORMATS)
def test_live_detection(request, tag_id_option, fourcc):
    """Whatever the capture format, OpenCV delivers BGR frames. The tag must be found in most of them."""
    cap = open_capture(request.config.getoption("--video-device"), fourcc)
    hits, ids_seen = 0, set()
    try:
        with cuapriltags.Detector(W, H) as det:
            for _ in range(N_FRAMES):
                ok, frame = cap.read()
                assert ok
                assert frame.shape == (H, W, 3)
                tags = det.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # OpenCV gives BGR
                if tags:
                    hits += 1
                    ids_seen.update(t.id for t in tags)
    finally:
        cap.release()
    print(f"\n  {fourcc}: detected in {hits}/{N_FRAMES} frames, ids: {sorted(ids_seen)}")
    # Allow a few misses (e.g. the remote screen redrawing), but not many.
    assert hits >= N_FRAMES * 0.8, "tag36h11 tag not reliably detected on the capture feed"
    if tag_id_option is not None:
        assert tag_id_option in ids_seen
