"""Live tag36h11 detection from a camera or capture device (q or Esc quits).

    python examples/detect_camera.py [device] [WxH]
    python examples/detect_camera.py /dev/video0 1920x1080
"""
import sys
import time

import cv2
import cuapriltags

device = sys.argv[1] if len(sys.argv) > 1 else "/dev/video0"
width, height = map(int, (sys.argv[2] if len(sys.argv) > 2 else "1920x1080").split("x"))

cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
ok, frame = cap.read()
if not ok:
    sys.exit(f"cannot read from {device}")
height, width = frame.shape[:2]  # the device may give a different size than requested

with cuapriltags.Detector(width, height) as detector:
    while ok:
        start = time.perf_counter()
        tags = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # OpenCV gives BGR
        ms = (time.perf_counter() - start) * 1000

        for tag in tags:
            corners = tag.corners.astype(int)
            cv2.polylines(frame, [corners], True, (0, 255, 0), 2)
            cv2.putText(frame, str(tag.id), tuple(corners.mean(axis=0).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.putText(frame, f"{width}x{height}  detect {ms:.2f} ms", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("cuapriltags", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break
        ok, frame = cap.read()

cap.release()
cv2.destroyAllWindows()
