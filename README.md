# cuapriltags-python

Unofficial Python bindings for NVIDIA's CUDA AprilTag detector, cuAprilTags (tag36h11 only). Not affiliated with NVIDIA.

## Install

```bash
pip install git+https://github.com/agtbaskara/cuapriltags-python
```

Needs, installed by you:

| | x86_64 | Jetson (JetPack 5, 6, 7) |
|---|---|---|
| CUDA | 12 or newer | JetPack's (`/usr/local/cuda`) |
| Build tools | g++, make | g++, make |
| Python | 3.8+ | 3.8+ |

Use a CUDA version your driver supports (`nvidia-smi` shows it). With [NVIDIA's apt repository](https://developer.nvidia.com/cuda-downloads?target_os=Linux&target_type=deb_network), CUDA 13: `sudo apt install g++ make cuda-cudart-dev-13-0 cuda-crt-13-0`. CUDA 12: `cuda-cudart-dev-12-6 cuda-nvcc-12-6` instead of the last two. Set `CUDA_PATH` if CUDA is not in `/usr/local/cuda`.

The build downloads NVIDIA's library, and a temporary CMake if yours is missing or older than 3.18. pip leaves only `numpy` installed. At runtime only the NVIDIA driver is needed.

**Jetson is untested on real hardware so far.**

## Usage

```python
import cuapriltags

detector = cuapriltags.Detector(
    width=1920,                # image size, fixed per detector
    height=1080,
    tile_size=4,               # adaptive threshold window
    max_tags=64,               # most tags returned per image
    intrinsics=None,           # (fx, fy, cx, cy) in pixels to also get the pose
    tag_size=1.0,              # black square edge, the unit of translation
)

tags = detector.detect(rgb)    # (H, W, 3) uint8 RGB. Convert OpenCV's BGR first.
detector.close()               # or use `with cuapriltags.Detector(...) as detector:`
```

Each tag has:

```python
tag.id              # int, 0 to 586
tag.hamming_error   # int, bits corrected (0 to 2)
tag.corners         # (4, 2) float32 (x, y): bottom-right, bottom-left, top-left, top-right
tag.orientation     # (9,) float32 rotation, column-major: tag.orientation.reshape(3, 3, order="F")
tag.translation     # (3,) float32 tag centre in camera coordinates, in tag_size units
```

`orientation` and `translation` are `None` without `intrinsics`. The pose maps tag to camera (OpenCV) coordinates, with the tag frame x left, y up and z into the tag. Tags come back in no fixed order.

Full reference: [docs/API.md](docs/API.md).

Examples (need `opencv-python`): [detect_image.py](examples/detect_image.py), [detect_camera.py](examples/detect_camera.py).

## Development

```bash
git clone https://github.com/agtbaskara/cuapriltags-python && cd cuapriltags-python
```

With pip:

```bash
pip install . opencv-python pytest
pytest
```

Or with [uv](https://docs.astral.sh/uv/). On x86_64 it fetches CUDA 13 for the build, so CUDA does not need to be installed, but the NVIDIA driver must be 580 or newer. g++ and make are still needed.

```bash
uv sync
uv run pytest
```

## License

Apache-2.0. NVIDIA's `libcuapriltags.a` is under the [NVIDIA Isaac ROS Software License](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros/blob/main/LICENSE), installed as `cuapriltags/NVIDIA_LICENSE`.
