"""CUDA Driver API + NVRTC. Explicit GPU mode never falls back silently."""

import ctypes as c
from importlib.metadata import distribution
import os
from pathlib import Path
import threading

P, I, S, D, U = c.c_void_p, c.c_int, c.c_size_t, c.c_double, c.c_uint64


def _compiler():
    try:
        dist = distribution("nvidia-cuda-nvrtc-cu12")
        paths = [
            Path(dist.locate_file(f))
            for f in dist.files
            if (
                f.name.startswith("nvrtc64_")
                and f.name.endswith(".dll")
                and ".alt." not in f.name
            )
            or f.name == "libnvrtc.so.12"
        ]
        if os.name == "nt":
            folder = paths[0].parent
            # The .alt.dll in CUDA 12.8 may expect a different builtins name.
            # Load the ordinary pair explicitly, independent of CUDA_PATH.
            with os.add_dll_directory(str(folder)):
                builtin = c.CDLL(str(folder / "nvrtc-builtins64_128.dll"))
                lib = c.CDLL(str(paths[0]))
                lib._builtin_handle = builtin
                return lib
        return c.CDLL(str(paths[0]))
    except Exception as e:
        raise RuntimeError(
            "NVRTC missing. Install better-dupire[cuda] from this source."
        ) from e


def compile_ptx(arch=86):
    lib = _compiler()
    src = Path(__file__).with_name("native").joinpath("math.cu").read_bytes()
    prog = P()

    def check(rc):
        if rc:
            raise RuntimeError(f"NVRTC error {rc}")

    check(lib.nvrtcCreateProgram(c.byref(prog), src, b"math.cu", 0, None, None))
    try:
        args = (c.c_char_p * 2)(
            f"--gpu-architecture=compute_{min(arch, 90)}".encode(), b"--std=c++17"
        )
        rc = lib.nvrtcCompileProgram(prog, 2, args)
        size = S()
        if rc:
            lib.nvrtcGetProgramLogSize(prog, c.byref(size))
            log = c.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        check(lib.nvrtcGetPTXSize(prog, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(lib.nvrtcGetPTX(prog, buf))
        return buf.raw
    finally:
        lib.nvrtcDestroyProgram(c.byref(prog))


class Driver:
    def __init__(self, gpu_id=0):
        self.lock = threading.Lock()
        try:
            self.lib = c.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        except OSError as e:
            raise RuntimeError(
                "NVIDIA driver unavailable. Use --device cpu or install the driver."
            ) from e
        self.call("cuInit", 0)
        self.dev = I()
        self.call("cuDeviceGet", c.byref(self.dev), gpu_id)
        self.ctx = P()
        self.call("cuDevicePrimaryCtxRetain", c.byref(self.ctx), self.dev)
        self.module = P()
        self.buffers = {}
        self.call("cuCtxPushCurrent_v2", self.ctx)
        try:
            name = c.create_string_buffer(256)
            self.call("cuDeviceGetName", name, 256, self.dev)
            self.name = name.value.decode(errors="replace")
            major, minor = I(), I()
            self.call("cuDeviceGetAttribute", c.byref(major), 75, self.dev)
            self.call("cuDeviceGetAttribute", c.byref(minor), 76, self.dev)
            ptx = compile_ptx(major.value * 10 + minor.value)
            self.call("cuModuleLoadData", c.byref(self.module), c.c_char_p(ptx))
            self.kernels = {}
            for key in ["basis", "implied", "field"]:
                fun = P()
                self.call(
                    "cuModuleGetFunction", c.byref(fun), self.module, key.encode()
                )
                self.kernels[key] = fun
        finally:
            self.call("cuCtxPopCurrent_v2", c.byref(P()))

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            msg = c.c_char_p()
            self.lib.cuGetErrorString(rc, c.byref(msg))
            raise RuntimeError(f"{name} failed ({rc}) {msg.value!r}")

    def close(self):
        with self.lock:
            if not self.ctx:
                return
            self.call("cuCtxPushCurrent_v2", self.ctx)
            try:
                for _, ptr in self.buffers.values():
                    self.call("cuMemFree_v2", ptr)
                if self.module:
                    self.call("cuModuleUnload", self.module)
            finally:
                self.call("cuCtxPopCurrent_v2", c.byref(P()))
                self.call("cuDevicePrimaryCtxRelease_v2", self.dev)
                self.ctx = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def run(self, key, counts, arrays, out):
        with self.lock:
            if not self.ctx:
                raise RuntimeError("Closed GPU")
            self.call("cuCtxPushCurrent_v2", self.ctx)
            try:
                params = [I(v) if isinstance(v, int) else D(v) for v in counts]
                for i, a in enumerate([*arrays, out]):
                    cap, ptr = self.buffers.get(i, (0, U()))
                    if cap < a.nbytes:
                        if cap:
                            self.call("cuMemFree_v2", ptr)
                            del self.buffers[i]
                        self.call("cuMemAlloc_v2", c.byref(ptr), S(a.nbytes))
                        self.buffers[i] = (a.nbytes, ptr)
                    if i < len(arrays):
                        self.call("cuMemcpyHtoD_v2", ptr, P(a.ctypes.data), S(a.nbytes))
                    params.append(ptr)
                argv = (P * len(params))(*[c.addressof(p) for p in params])
                blocks = counts[0] if key == "field" else (out.size + 127) // 128
                self.call(
                    "cuLaunchKernel",
                    self.kernels[key],
                    blocks,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    P(),
                    argv,
                    P(),
                )
                self.call(
                    "cuMemcpyDtoH_v2", P(out.ctypes.data), params[-1], S(out.nbytes)
                )
            finally:
                self.call("cuCtxPopCurrent_v2", c.byref(P()))
