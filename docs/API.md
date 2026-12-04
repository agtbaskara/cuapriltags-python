# API

```python
import cuapriltags
```

The API mirrors NVIDIA's C API (`cuAprilTags.h`). The only added step is copying the image from CPU to GPU memory.

| NVIDIA | cuapriltags |
|---|---|
| `nvCreateAprilTagsDetector` | [`Detector(...)`](#detectorwidth-height-tile_size4-max_tags64-intrinsicsnone-tag_size10) |
| `cuAprilTagsDetect` | [`detector.detect(image)`](#detectordetectimage) |
| `cuAprilTagsDestroy` | [`detector.close()`](#detectorclose) |
| `cuAprilTagsID_t` | [`Detection`](#detection) |

## Detector(width, height, tile_size=4, max_tags=64, intrinsics=None, tag_size=1.0)

Creates a detector for one image size and allocates its GPU memory.

Raises `ValueError` for invalid arguments and `RuntimeError` if CUDA fails, for example without an NVIDIA driver.

#### width, height

Type: `int`

Image size in pixels. Every image passed to `detect()` must have this size. Use one detector per image size.

#### tile_size

Type: `int`\
Default: `4`

Window size of the adaptive threshold. 4 is the Isaac ROS default.

#### max_tags

Type: `int`\
Default: `64`

Most tags returned per image. Extra tags are dropped, and the library prints `Tags array full` to stderr.

#### intrinsics

Type: `(fx, fy, cx, cy)` in pixels, or `None`\
Default: `None`

Camera intrinsics. When given, each detection also has a pose (`orientation` and `translation`). The image must be undistorted.

#### tag_size

Type: `float`\
Default: `1.0`

Edge length of the tag's black square, in any unit. `translation` is returned in this unit. Only used for the pose.

### detector.detect(image)

Returns `list[Detection]`, one per tag found, in no fixed order. The order can change between calls, so look tags up by `id`.

Raises `ValueError` for a wrong shape, dtype, size or memory layout, and `RuntimeError` for a CUDA error or a closed detector.

The GIL is released while the GPU works, so other Python threads keep running. A detector shared between threads runs one call at a time. For parallel detection, use one detector per thread.

#### image

Type: `numpy.ndarray`, shape `(height, width, 3)`, dtype `uint8`

The image in **RGB** order. OpenCV gives BGR, so convert first with `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`.

Each row must be packed RGB bytes, as in a C-contiguous array or a crop of a wider one. For any other memory layout, pass `np.ascontiguousarray(image)`.

### detector.close()

Frees the detector and its GPU memory. Calling it twice is safe. A `with` block calls it at the end:

```python
with cuapriltags.Detector(1920, 1080) as detector:
    tags = detector.detect(rgb)
```

### detector.width, detector.height, detector.closed

Type: `int`, `int`, `bool`

The image size and whether `close()` was called.

## Detection

One detected tag, with the fields of NVIDIA's `cuAprilTagsID_t`. A frozen dataclass.

#### id

Type: `int`

Tag id in the tag36h11 family, 0 to 586.

#### hamming_error

Type: `int`

Number of bit errors corrected while decoding, 0 to 2. Tags with more errors are not reported.

#### corners

Type: `numpy.ndarray`, shape `(4, 2)`, dtype `float32`

Pixel coordinates `(x, y)` of the corners in this order: bottom-right, bottom-left, top-left, top-right of the tag as seen upright. The corners rotate with the tag and lie about 1 px inside the outer edge of the black border.

#### orientation

Type: `numpy.ndarray`, shape `(9,)`, dtype `float32`, or `None`

Rotation from tag to camera coordinates, exactly as NVIDIA returns it: a 3×3 matrix stored column-major. `None` without `intrinsics`.

```python
rotation = tag.orientation.reshape(3, 3, order="F")
```

#### translation

Type: `numpy.ndarray`, shape `(3,)`, dtype `float32`, or `None`

Position of the tag centre in camera coordinates, in the unit of `tag_size`. `None` without `intrinsics`.

## Coordinate frames

- **Tag**: origin at the tag centre, x to the tag's left, y to its top, z into the tag (away from the camera).
- **Camera**: OpenCV's, x right, y down, z forward.

Only the tag36h11 family is supported. All conventions above are checked by `tests/test_detection.py` and `tests/test_pose.py`.
