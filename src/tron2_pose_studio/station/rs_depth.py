"""Filter live or recorded ROS Z16 frames with the bundled librealsense C API, without USB.

Use the pinned macOS wheel's C ABI with one queue per stream. Keep the
numpy owner alive through release of the synchronous processing chain.
"""

import ctypes as c
from contextlib import ExitStack
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution

import numpy as np


class _Intrinsics(c.Structure):
    _fields_ = [
        ("width", c.c_int), ("height", c.c_int), ("cx", c.c_float), ("cy", c.c_float),
        ("fx", c.c_float), ("fy", c.c_float), ("distortion", c.c_int), ("coeffs", c.c_float * 5),
    ]


class _Stream(c.Structure):
    _fields_ = [(k, c.c_int) for k in ("stream", "index", "uid", "w", "h", "fps", "bpp", "format")]
    _fields_ += [("intrinsics", _Intrinsics)]


class _Frame(c.Structure):
    _fields_ = [
        ("pixels", c.c_void_p), ("deleter", c.c_void_p), ("stride", c.c_int), ("bpp", c.c_int),
        ("timestamp", c.c_double), ("domain", c.c_int), ("number", c.c_int),
        ("profile", c.c_void_p), ("units", c.c_float),
    ]


@c.CFUNCTYPE(None, c.c_void_p)
def _borrowed(_):
    pass


@lru_cache(maxsize=1)
def library():
    try:
        dist = distribution("pyrealsense2-macosx")
        if dist.version != "2.56.5":
            return None
        path = dist.locate_file("pyrealsense2/.dylibs/librealsense2.2.56.5.dylib")
        lib = c.CDLL(str(path))
    except (PackageNotFoundError, OSError):
        return None
    lib.rs2_get_error_message.restype = c.c_char_p
    return lib


def _call(lib, name, *args, result=c.c_void_p):
    fn = getattr(lib, "rs2_" + name)
    fn.restype = result
    error = c.c_void_p()
    value = fn(*args, c.byref(error))
    if error:
        try:
            raise RuntimeError(lib.rs2_get_error_message(error).decode("utf-8", "replace"))
        finally:
            lib.rs2_free_error(error)
    return c.c_void_p(value) if result is c.c_void_p else value


class StereoFilter:
    """A software depth stream. The caller owns it until session end or motion."""

    def __init__(self, meta):
        lib = self.lib = library()
        if lib is None:
            raise RuntimeError("librealsense 2.56.5 unavailable")
        self.stack = ExitStack()
        self.index = 0
        self.start = meta["depth_t"]
        w, h, k = meta["w"], meta["h"], meta["k"]
        self.shape = (h, w)
        intr = _Intrinsics(w, h, k[2], k[5], k[0], k[4], 0)
        # RS2_STREAM_DEPTH, rectified Z16, units in metres, baseline in mm.
        desc = _Stream(1, 0, 1, w, h, 30, 2, 1, intr)
        with ExitStack() as stack:
            device = _call(lib, "create_software_device")
            stack.callback(lib.rs2_delete_device, device)
            sensor = self.sensor = _call(lib, "software_device_add_sensor", device, b"Depth")
            stack.callback(lib.rs2_delete_sensor, sensor)
            self.profile = _call(lib, "software_sensor_add_video_stream", sensor, desc)
            baseline = 95.0 if meta["name"] == "head" else 18.0
            for option, value in ((28, .001), (40, baseline)):
                _call(lib, "software_sensor_add_read_only_option", sensor, option, c.c_float(value), result=None)
            self.input = _call(lib, "create_frame_queue", 1)
            self.output = _call(lib, "create_frame_queue", 1)
            for q in (self.input, self.output):
                stack.callback(lib.rs2_delete_frame_queue, q)
            _call(lib, "open", sensor, self.profile, result=None)
            stack.callback(_call, lib, "close", sensor, result=None)
            _call(lib, "start_queue", sensor, self.input, result=None)
            stack.callback(_call, lib, "stop", sensor, result=None)
            self.blocks = []
            for kind, args in (("disparity_transform_block", (1,)), ("spatial_filter_block", ()),
                               ("temporal_filter_block", ()), ("disparity_transform_block", (0,))):
                block = _call(lib, "create_" + kind, *args)
                if kind == "temporal_filter_block":
                    self.temporal = block
                    stack.callback(self._release_temporal)
                    # RS2_OPTION_HOLES_FILL = valid in two of the last four frames.
                    _call(lib, "set_option", block, 39, c.c_float(3), result=None)
                else:
                    stack.callback(lib.rs2_delete_processing_block, block)
                _call(lib, "start_processing_queue", block, self.output, result=None)
                self.blocks.append(block)
            self.stack = stack.pop_all()

    def _release_temporal(self):
        self.lib.rs2_delete_processing_block(self.temporal)

    def reset(self):
        """Forget disparity history without destroying the SDK device."""
        block = _call(self.lib, "create_temporal_filter_block")
        try:
            _call(self.lib, "set_option", block, 39, c.c_float(3), result=None)
            _call(self.lib, "start_processing_queue", block, self.output, result=None)
        except Exception:
            self.lib.rs2_delete_processing_block(block)
            raise
        self._release_temporal()
        self.blocks[2] = self.temporal = block

    def process(self, stamp, raw):
        if raw.shape != self.shape:
            raise ValueError("Depth stream size changed")
        self.owner = np.ascontiguousarray(raw, dtype=np.uint16)
        self.index += 1
        lib = self.lib
        packet = _Frame(self.owner.ctypes.data, c.cast(_borrowed, c.c_void_p), self.owner.strides[0],
                        2, (stamp - self.start) * 1e-6, 0, self.index, self.profile, .001)
        _call(lib, "software_sensor_on_video_frame", self.sensor, packet, result=None)
        frame = _call(lib, "wait_for_frame", self.input, 500)
        for block in self.blocks:
            # process_frame consumes its input reference.
            _call(lib, "process_frame", block, frame, result=None)
            frame = _call(lib, "wait_for_frame", self.output, 500)
        try:
            if _call(lib, "get_frame_data_size", frame, result=c.c_int) != self.owner.nbytes:
                raise RuntimeError("Unexpected RealSense depth format")
            data = _call(lib, "get_frame_data", frame)
            return np.ctypeslib.as_array(c.cast(data, c.POINTER(c.c_uint16)), shape=self.shape).copy()
        finally:
            lib.rs2_release_frame(frame)

    def close(self):
        self.stack.close()
