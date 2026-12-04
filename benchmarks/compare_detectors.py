"""Compare cuapriltags (GPU) with OpenCV aruco and pupil-apriltags (CPU).

    python benchmarks/compare_detectors.py                     # synthetic scenes: accuracy + speed
    python benchmarks/compare_detectors.py --camera /dev/video0  # live frames in each pixel format

Times are medians. latency = wall time per frame. CPU = process CPU time per frame
over all threads (2x latency means two cores busy). Camera mode includes "prep", the
cost of turning the raw buffer into RGB (cuapriltags) or grayscale (CPU detectors).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import cuapriltags

# Reuse the test suite's scene rendering helpers.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from conftest import grid_tags, make_scene, match_corners  # noqa: E402

try:
    import pupil_apriltags
except ImportError:
    pupil_apriltags = None

PHYSICAL_CORES = max(1, (os.cpu_count() or 2) // 2)


# Common interface: detect(image) -> [(id, corners (4, 2))]. `kind` is the input
# each detector takes: "rgb" (H, W, 3) or "gray" (H, W).

class CuAprilTags:
    kind, name = "rgb", "cuapriltags (GPU)"

    def __init__(self):
        self._dets = {}  # one detector per resolution

    def detect(self, rgb):
        h, w = rgb.shape[:2]
        if (w, h) not in self._dets:
            self._dets[(w, h)] = cuapriltags.Detector(w, h, max_tags=256)  # scenes have up to 80 tags
        return [(t.id, t.corners) for t in self._dets[(w, h)].detect(rgb)]


class OpenCVAruco:
    kind, name = "gray", "OpenCV aruco"

    def __init__(self):
        self._det = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())

    def detect(self, gray):
        corners, ids, _ = self._det.detectMarkers(gray)
        if ids is None:
            return []
        return [(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]


class PupilAprilTags:
    kind = "gray"

    def __init__(self, decimate, threads):
        self.name = f"pupil-apriltags d={decimate:g} t={threads}"
        self._det = pupil_apriltags.Detector(families="tag36h11", nthreads=threads, quad_decimate=decimate)

    def detect(self, gray):
        return [(r.tag_id, r.corners) for r in self._det.detect(gray)]


def make_detectors():
    dets = [CuAprilTags(), OpenCVAruco()]
    if pupil_apriltags is None:
        print("pupil-apriltags not installed: skipping it")
        return dets
    # pupil's default (half-resolution quad search, one thread), then all physical cores.
    return dets + [PupilAprilTags(2, 1), PupilAprilTags(2, PHYSICAL_CORES)]


def time_call(fn, repeats):
    """Run fn() `repeats` times after one warm-up. Returns (median wall ms, median CPU ms, last result)."""
    result = fn()
    walls, cpus = [], []
    for _ in range(repeats):
        w0, c0 = time.perf_counter(), time.process_time()
        result = fn()
        walls.append(time.perf_counter() - w0)
        cpus.append(time.process_time() - c0)
    return np.median(walls) * 1e3, np.median(cpus) * 1e3, result


def grid_capacity(w, h, side):
    """How many tags of this size fit on the grid used by conftest.grid_tags()."""
    margin, spacing = 0.9 * side, 1.6 * side
    cols = int((w - 2 * margin) // spacing) + 1
    rows = int((h - 2 * margin) // spacing) + 1
    return cols * rows


def tags_on_grid(first_id, max_count, w, h, side):
    n = min(max_count, grid_capacity(w, h, side))
    return grid_tags(range(first_id, first_id + n), w, h, side)


def synthetic_scenes(w, h):
    """Scenes of increasing difficulty, scaled to the resolution."""
    s = min(w, h)
    rng = np.random.default_rng(0)
    scenes = {}
    scenes["4 large"] = make_scene(w, h, tags=tags_on_grid(0, 4, w, h, s // 5))
    scenes["many medium"] = make_scene(w, h, tags=tags_on_grid(100, 40, w, h, s // 10))
    small = max(24, s // 36)  # 30 px at 1080p
    scenes[f"many small ({small}px)"] = make_scene(w, h, tags=tags_on_grid(200, 80, w, h, small))
    noisy = make_scene(w, h, tags=tags_on_grid(10, 20, w, h, s // 10))
    img = cv2.GaussianBlur(noisy.image, (5, 5), 1.2).astype(np.float32) + rng.normal(0, 15, noisy.image.shape)
    noisy.image = np.clip(img, 0, 255).astype(np.uint8)
    scenes["medium + noise/blur"] = noisy
    return scenes


def accuracy(found, scene):
    """(detection rate, false positives, median corner error px) against ground truth."""
    gt = dict(zip(scene.ids, scene.corners))
    hits = [(i, c) for i, c in found if i in gt]
    false_pos = len([1 for i, _ in found if i not in gt])
    errs = [match_corners(c, gt[i])[0] for i, c in hits]
    return len({i for i, _ in hits}) / len(gt), false_pos, (np.median(errs) if errs else float("nan"))


def run_synthetic(dets, resolutions, repeats):
    print("\n## Synthetic scenes (accuracy + speed)\n")
    print("Detection time only: input already in the detector's format (RGB or grayscale).\n")
    for w, h in resolutions:
        for scene_name, scene in synthetic_scenes(w, h).items():
            print(f"### {w}x{h}, {scene_name} ({len(scene.ids)} tags)\n")
            print("| detector | found | false + | corner err px | latency ms | CPU ms |")
            print("|---|---|---|---|---|---|")
            gray = cv2.cvtColor(scene.image, cv2.COLOR_RGB2GRAY)
            for d in dets:
                img = scene.image if d.kind == "rgb" else gray
                wall, cpu, found = time_call(lambda: d.detect(img), repeats)
                rate, fp, err = accuracy(found, scene)
                print(f"| {d.name} | {rate:.0%} | {fp} | {err:.2f} | {wall:.2f} | {cpu:.2f} |")
            print()


def prepare(fourcc, raw, h, kind):
    """Raw V4L2 buffer (CAP_PROP_CONVERT_RGB off) -> RGB or grayscale."""
    if fourcc == "MJPG":
        img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE if kind == "gray" else cv2.IMREAD_COLOR)
        return img if kind == "gray" else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if kind == "gray":
        # NV12/YU12: the first h rows are the luma plane, i.e. grayscale for free.
        return cv2.cvtColor(raw, cv2.COLOR_YUV2GRAY_YUY2) if fourcc == "YUYV" else raw[:h]
    code = {"YUYV": cv2.COLOR_YUV2RGB_YUY2, "NV12": cv2.COLOR_YUV2RGB_NV12, "YU12": cv2.COLOR_YUV2RGB_I420}
    return cv2.cvtColor(raw, code[fourcc])


def capture(device, fourcc, w, h, n_frames):
    """Grab n_frames raw buffers, or None if the device does not offer this mode."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    try:
        actual = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
        if actual != fourcc or (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (w, h):
            return None, 0.0
        for _ in range(10):  # let the stream settle
            cap.read()
        t0 = time.perf_counter()
        frames = [f.copy() for ok, f in (cap.read() for _ in range(n_frames)) if ok]
        return frames, len(frames) / (time.perf_counter() - t0)
    finally:
        cap.release()


def run_camera(dets, device, n_frames):
    print("\n## Live capture by pixel format\n")
    print("prep = raw buffer -> detector input, total = prep + detect.\n")
    for (w, h) in [(1920, 1080), (3840, 2160)]:
        for fourcc in ["YUYV", "NV12", "YU12", "MJPG"]:
            frames, fps = capture(device, fourcc, w, h, n_frames)
            if not frames:
                print(f"### {fourcc} {w}x{h}: not available\n")
                continue
            print(f"### {fourcc} {w}x{h}: capture {fps:.1f} fps\n")
            print("| detector | tags/frame | prep ms | detect ms | total ms | CPU ms |")
            print("|---|---|---|---|---|---|")
            for d in dets:
                prep_ms, prep_cpu, inputs = 0.0, 0.0, []
                for raw in frames:
                    w0, c0 = time.perf_counter(), time.process_time()
                    inputs.append(prepare(fourcc, raw, h, d.kind))
                    prep_ms += (time.perf_counter() - w0) * 1e3 / len(frames)
                    prep_cpu += (time.process_time() - c0) * 1e3 / len(frames)
                d.detect(inputs[0])  # warm-up
                det_ms, det_cpu, counts = [], [], []
                for img in inputs:
                    w0, c0 = time.perf_counter(), time.process_time()
                    counts.append(len(d.detect(img)))
                    det_ms.append((time.perf_counter() - w0) * 1e3)
                    det_cpu.append((time.process_time() - c0) * 1e3)
                q = np.median(det_ms)
                print(f"| {d.name} | {np.mean(counts):.1f} | {prep_ms:.2f} | {q:.2f} | {prep_ms + q:.2f} "
                      f"| {prep_cpu + np.median(det_cpu):.2f} |")
            print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", metavar="DEVICE", help="benchmark live frames from this V4L2 device instead")
    ap.add_argument("--frames", type=int, default=60, help="frames captured per format")
    ap.add_argument("--repeats", type=int, default=20, help="timed runs per synthetic scene")
    args = ap.parse_args()

    print(f"# Detector comparison\n\n{os.cpu_count()} CPU threads, OpenCV {cv2.__version__}")
    dets = make_detectors()
    if args.camera:
        run_camera(dets, args.camera, args.frames)
    else:
        run_synthetic(dets, [(1280, 720), (1920, 1080), (3840, 2160)], args.repeats)

    # pupil-apriltags 1.0.4 can segfault in Detector.__del__ after heavy use, so skip
    # destructors once the results are printed.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
