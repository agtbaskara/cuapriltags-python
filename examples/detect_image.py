"""Detect tag36h11 tags in an image file and save a copy with the tags outlined.

    python examples/detect_image.py photo.jpg                  # writes photo_tags.jpg
    python examples/detect_image.py photo.jpg 600 600 320 240 0.16   # + pose: fx fy cx cy tag_size
"""
import sys
from pathlib import Path

import cv2
import cuapriltags

path = Path(sys.argv[1])
image = cv2.imread(str(path))  # BGR
if image is None:
    sys.exit(f"cannot read {path}")
height, width = image.shape[:2]

pose_args = [float(v) for v in sys.argv[2:]]
if len(pose_args) not in (0, 5):
    sys.exit("pose needs 5 numbers: fx fy cx cy tag_size")
intrinsics, tag_size = (pose_args[:4], pose_args[4]) if pose_args else (None, 1.0)

with cuapriltags.Detector(width, height, intrinsics=intrinsics, tag_size=tag_size) as detector:
    tags = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

print(f"{len(tags)} tag(s) in {path} ({width}x{height})")
for tag in tags:
    print(f"  id {tag.id}: corners {tag.corners.astype(float).round(1).tolist()}")
    if tag.translation is not None:
        rotation = tag.orientation.reshape(3, 3, order="F")  # column-major 3x3
        print(f"    translation {tag.translation.astype(float).round(3).tolist()}")
        print(f"    rotation {rotation.astype(float).round(3).tolist()}")
    corners = tag.corners.astype(int)
    cv2.polylines(image, [corners], True, (0, 255, 0), 2)
    cv2.putText(image, str(tag.id), tuple(corners.mean(axis=0).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

out = path.with_name(f"{path.stem}_tags{path.suffix}")
cv2.imwrite(str(out), image)
print(f"saved {out}")
