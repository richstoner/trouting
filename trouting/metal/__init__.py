"""Trouting's Metal engine (Apple GPUs): the guidance field on the GPU, in memory the C core reads
too (unified memory, no copies). Built on first use, like core.c: host.m with clang, kernels.metal
with xcrun metal, named by their sources' hash in trouting/_build/.

    from trouting import metal
    ok, why = metal.available()
    eng = metal.engine()          # None when not available
"""
import ctypes as C
import hashlib
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SOURCES = [os.path.join(HERE, "host.m"), os.path.join(HERE, "kernels.metal"), os.path.join(PKG, "field.h")]
BUILD = os.path.join(PKG, "_build")
MAXL = 16


class Params(C.Structure):
    """field.h's tm_params, field for field."""
    _fields_ = [("W", C.c_int32), ("H", C.c_int32), ("L", C.c_int32), ("S", C.c_int32),
                ("x0", C.c_int32), ("y0", C.c_int32), ("bw", C.c_int32), ("bh", C.c_int32),
                ("tile", C.c_int32), ("ntx", C.c_int32), ("nty", C.c_int32),
                ("net", C.c_int32), ("hard", C.c_int32), ("neck_region", C.c_int32), ("has_nt", C.c_int32),
                ("gen", C.c_uint32), ("N", C.c_uint32), ("cc_off", C.c_uint32),
                ("kt_off", C.c_uint32), ("kt2_off", C.c_uint32), ("kv_off", C.c_uint32),
                ("nact", C.c_int32), ("act", C.c_int32 * MAXL),
                ("thr", C.c_float), ("thr2", C.c_float), ("vthr", C.c_float),
                ("mult", C.c_float * 2), ("neck_switch", C.c_float), ("via_cost", C.c_float), ("pres", C.c_float),
                ("lc", C.c_float * MAXL), ("delta", C.c_float), ("early", C.c_int32)]


class GridBufs(C.Structure):
    """host.m's tm_grid: the grid's shared buffers, by handle."""
    _fields_ = [(n, C.c_void_p) for n in ("d1", "d2", "n1", "nt", "vb", "occ", "hist", "mark", "mgen")]


SLA16 = 12        # field.h's TM_SLA16: states x active layers a 16-cell tile holds


def _hash():
    h = hashlib.sha1()
    for p in SOURCES:
        h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _build():
    """(dylib, metallib) paths, built if missing; raises on failure."""
    h = _hash()
    dylib = os.path.join(BUILD, "metal-%s.dylib" % h)
    mlib = os.path.join(BUILD, "metal-%s.metallib" % h)
    if os.path.exists(dylib) and os.path.exists(mlib):
        return dylib, mlib
    os.makedirs(BUILD, exist_ok=True)
    tag = "%d" % os.getpid()
    air = mlib + "." + tag + ".air"
    subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-fno-fast-math", "-I", PKG, "-c", SOURCES[1], "-o", air],
                   check=True, capture_output=True)
    subprocess.run(["xcrun", "-sdk", "macosx", "metallib", air, "-o", mlib + "." + tag], check=True, capture_output=True)
    os.replace(mlib + "." + tag, mlib)
    os.remove(air)
    subprocess.run(["clang", "-fobjc-arc", "-O2", "-shared", "-fPIC", "-framework", "Metal", "-framework",
                    "Foundation", "-o", dylib + "." + tag, SOURCES[0]], check=True, capture_output=True)
    os.replace(dylib + "." + tag, dylib)
    return dylib, mlib


class Engine:
    def __init__(self):
        dylib, mlib = _build()
        lib = C.CDLL(dylib)
        P = C.c_void_p
        lib.tm_open.restype = C.c_int
        lib.tm_open.argtypes = [C.c_char_p, C.c_char_p, C.c_int]
        lib.tm_name.restype = C.c_char_p
        lib.tm_alloc.restype = P
        lib.tm_alloc.argtypes = [C.c_int64]
        lib.tm_contents.restype = P
        lib.tm_contents.argtypes = [P]
        lib.tm_free.argtypes = [P]
        lib.tm_scratch.restype = P
        lib.tm_scratch.argtypes = [C.c_int]
        lib.tm_field.restype = C.POINTER(C.c_float)
        lib.tm_field.argtypes = [C.POINTER(Params), C.POINTER(GridBufs), C.POINTER(C.c_int64)]
        err = C.create_string_buffer(512)
        if lib.tm_open(mlib.encode(), err, 512) != 0:
            raise RuntimeError(err.value.decode())
        self.lib = lib
        self.name = lib.tm_name().decode()
        self.stats = (C.c_int64 * 10)()
        self.stopped = 0
        self.us = [0, 0, 0, 0]          # GPU, waiting, encoding, the whole call (microseconds)
        self.sweeps = 0
        self.fields = 0
        self.passes = 0
        self.tiles = 0

    def array(self, shape, dtype, like=None):
        """A zeroed shared buffer as a numpy array (and its handle, kept by the caller); with like,
        a copy of that array."""
        dtype = np.dtype(dtype)
        n = int(np.prod(shape)) * dtype.itemsize
        h = self.lib.tm_alloc(n)
        if not h:
            raise MemoryError("Metal buffer of %d bytes" % n)
        a = np.frombuffer((C.c_char * n).from_address(self.lib.tm_contents(h)), dtype).reshape(shape)
        if like is not None:
            a[...] = like
        return h, a

    def free(self, h):
        self.lib.tm_free(h)

    def field(self, params, grid):
        """Run one field (synchronously); its memory's address."""
        p = self.lib.tm_field(C.byref(params), C.byref(grid), self.stats)
        if not p:
            raise RuntimeError("Metal field failed")
        self.fields += 1
        self.passes += self.stats[0]
        self.tiles += self.stats[1]
        for i in range(4):
            self.us[i] += self.stats[3 + i]
        self.sweeps += self.stats[7]
        self.stopped += self.stats[8]
        return C.cast(p, C.c_void_p).value

    def clamp(self):
        """The last field's clamp: values above it may be too high (it stopped once the sources
        were final); read min(h, clamp). TM_INF when it ran to the end."""
        import struct
        if not self.stats[8]:
            return 1e30
        return struct.unpack("<f", struct.pack("<q", self.stats[9])[:4])[0]


_ENGINE = None
_WHY = None


def available():
    """(True, device name) or (False, why not)."""
    global _ENGINE, _WHY
    if _ENGINE is None and _WHY is None:
        if os.environ.get("TROUTING_GPU") == "0":
            _WHY = "TROUTING_GPU=0"
        elif sys.platform != "darwin":
            _WHY = "not macOS"
        else:
            try:
                _ENGINE = Engine()
            except Exception as e:          # no Xcode tools, no device, a build error
                _WHY = "%s: %s" % (type(e).__name__, e)
    return (True, _ENGINE.name) if _ENGINE else (False, _WHY)


def engine():
    available()
    return _ENGINE
