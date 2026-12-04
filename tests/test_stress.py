"""Long-running checks: memory leaks, threading, GIL release. Run: pytest -m slow"""

import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import cuapriltags
from conftest import grid_tags, make_scene

pytestmark = pytest.mark.slow

# Leak checks measure the GPU memory used by *this process* (via nvidia-smi), so
# other programs on the GPU cannot cause false failures (whole-GPU free memory was
# flaky for this). One 1080p detector uses ~150 MiB, so a single leaked detector is
# far above this tolerance.
LEAK_TOL_MIB = 8


def process_gpu_memory_mib():
    """GPU memory used by this process in MiB, as reported by nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi not available")
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    for line in out.strip().splitlines():
        pid, used = (field.strip() for field in line.split(","))
        if int(pid) == os.getpid():
            return int(used)
    pytest.skip("this process is not listed by nvidia-smi (e.g. inside a container)")


def test_many_detect_calls_no_leak(det1080):
    scene = make_scene(tags=grid_tags([1, 2, 3], 1920, 1080, 200))
    for _ in range(20):  # warm-up: lets the library/driver make one-time allocations
        det1080.detect(scene.image)
    before = process_gpu_memory_mib()
    for _ in range(1000):
        assert len(det1080.detect(scene.image)) == 3
    assert process_gpu_memory_mib() - before <= LEAK_TOL_MIB


def test_create_destroy_cycles_no_leak():
    img = np.zeros((1080, 1920, 3), np.uint8)
    with cuapriltags.Detector(1920, 1080) as d:  # warm-up
        d.detect(img)
    before = process_gpu_memory_mib()
    for _ in range(50):
        with cuapriltags.Detector(1920, 1080) as d:
            d.detect(img)
    assert process_gpu_memory_mib() - before <= LEAK_TOL_MIB


def run_threads(target, args_list):
    """Run target(*args) in one thread per args tuple and return the exceptions they raised."""
    errors = []

    def wrapper(*args):
        try:
            target(*args)
        except Exception as e:  # noqa: BLE001 - report any failure to the main thread
            errors.append(repr(e))

    threads = [threading.Thread(target=wrapper, args=a) for a in args_list]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def test_concurrent_detectors_in_threads():
    """Two threads, each with its own detector and its own scene, give correct results."""
    scenes = [make_scene(tags=grid_tags([10, 20], 1920, 1080, 220)),
              make_scene(tags=grid_tags([30, 40, 50], 1920, 1080, 220))]
    expected = [[10, 20], [30, 40, 50]]

    def worker(k):
        with cuapriltags.Detector(1920, 1080) as d:
            for _ in range(200):
                got = sorted(t.id for t in d.detect(scenes[k].image))
                assert got == expected[k], f"thread {k}: {got}"

    assert run_threads(worker, [(0,), (1,)]) == []


def test_shared_detector_across_threads(det1080):
    """One detector used from several threads: calls are serialized and stay correct."""
    scene = make_scene(tags=grid_tags([5, 6], 1920, 1080, 220))

    def worker():
        for _ in range(100):
            got = sorted(t.id for t in det1080.detect(scene.image))
            assert got == [5, 6], got

    assert run_threads(worker, [()] * 4) == []


def test_gil_is_released_during_detect():
    """While one thread is inside detect(), other Python threads must keep running.

    We count iterations of a pure-Python loop in the main thread, first alone and
    then while a worker thread runs 4K detections back to back. With a short GIL
    switch interval, a detect() that held the GIL for its ~5 ms would starve the
    main loop to roughly 10% of its normal speed. With the GIL released it keeps
    most of its speed.
    """
    img = np.full((2160, 3840, 3), 255, np.uint8)
    det = cuapriltags.Detector(3840, 2160)
    det.detect(img)  # warm-up

    def count_iterations(duration):
        n, end = 0, time.perf_counter() + duration
        while time.perf_counter() < end:
            n += 1
        return n

    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(0.0005)
    try:
        baseline = count_iterations(0.5)

        stop = threading.Event()

        def worker():
            while not stop.is_set():
                det.detect(img)

        t = threading.Thread(target=worker)
        t.start()
        time.sleep(0.05)  # make sure the worker is busy
        with_worker = count_iterations(0.5)
        stop.set()
        t.join()
    finally:
        sys.setswitchinterval(old_interval)
        det.close()

    ratio = with_worker / baseline
    print(f"\n  main-thread speed while detecting in background: {ratio:.0%} of baseline")
    assert ratio > 0.5
