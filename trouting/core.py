"""ctypes binding for core.c (compiled on first use, rebuilt when the source changes)."""
import ctypes as C
import hashlib
import os
import platform
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "core.c")


EXT = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"


def platform_tag():
    return "%s-%s" % (sys.platform, platform.machine().lower())


def src_hash():
    """core.c's hash, the same whatever line endings it was checked out with
    (git on Windows may give CRLF): it names the builds, and the prebuilt ones."""
    return hashlib.sha1(open(SRC, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:12]


def _build(so):
    """Compile core.c to `so` with the first C compiler found; False if there is none."""
    for cc in ("gcc", "cc", "clang"):
        exe = shutil.which(cc)
        if not exe:
            continue
        os.makedirs(os.path.dirname(so), exist_ok=True)
        # into a file of our own, then renamed into place: with spawn (Windows, macOS)
        # every worker may build at once, and none may load a half-written library
        tmp = "%s.%d.tmp" % (so, os.getpid())
        base = [exe, "-O3", "-shared", "-fPIC", "-Wall", "-o", tmp, SRC, "-lm"]
        # -march=native: fastest here; some compilers (older Apple clang) don't know it
        if subprocess.run(base[:2] + ["-march=native"] + base[2:], capture_output=True).returncode:
            subprocess.check_call(base)
        try:
            os.replace(tmp, so)
        except OSError:              # Windows: another worker's build is in place and loaded
            if not os.path.exists(so):
                raise
            try:
                os.remove(tmp)
            except OSError:
                pass
        return True
    return False


def _lib():
    h = src_hash()
    so = os.path.join(HERE, "_build", "core-%s%s" % (h, EXT))
    # no compiler (KiCad's own Python, inside the snap, on Windows): a build that
    # came with Trouting for this platform and this core.c
    pre = os.path.join(HERE, "prebuilt", "core-%s-%s%s" % (h, platform_tag(), EXT))
    if not os.path.exists(so) and not os.path.exists(pre) and not _build(so):
        raise RuntimeError("trouting: no C compiler (gcc, cc or clang) to build its core with, and no "
                           "prebuilt core for %s (%s)" % (platform_tag(), os.path.basename(pre)))
    lib = C.CDLL(so if os.path.exists(so) else pre)
    P = C.c_void_p
    f, i, l = C.c_float, C.c_int, C.c_int64
    lib.g_new.restype = P
    lib.g_new.argtypes = [i, i, i, i, i, P, P, P, P, P, P]
    lib.g_new_ext.restype = P
    lib.g_new_ext.argtypes = [i, i, i, i, i, P, P, P, P, P, P, P, P, P, P]
    lib.g_field_ext.argtypes = [P, P, i, i, i, i, i, f]
    lib.g_gen.restype = C.c_uint32
    lib.g_gen.argtypes = [P]
    lib.g_field_box.restype = P
    lib.g_field_box.argtypes = [P, i, i, i, i, i]
    lib.g_free.argtypes = [P]
    lib.g_occ.restype = P
    lib.g_occ.argtypes = [P]
    lib.g_hist.restype = P
    lib.g_hist.argtypes = [P]
    lib.g_pops.restype = l
    lib.g_pops.argtypes = [P]
    lib.g_field_ref.restype = l
    lib.g_field_ref.argtypes = [P, i, i, i, f, f, i, f, f, f, f, f, i, i, i, i, i]
    lib.g_field_use.argtypes = [P, i, f]
    lib.g_field_pops.restype = l
    lib.g_field_pops.argtypes = [P]
    lib.g_last_cost.restype = f
    lib.g_last_cost.argtypes = [P]
    D = C.c_double
    lib.s_build.argtypes = [i, i, i, D, D, D, i, P, i, P, P, P, P, P, P, P, P, P, P, P, P, i]
    lib.s_min_dist.argtypes = [i, i, D, D, D, i, P, P, P, P, P, P]
    lib.g_begin.argtypes = [P, i]
    lib.g_mark.argtypes = [P, P, l, i]
    lib.g_neck_region.argtypes = [P, i]
    lib.g_seed.restype = l
    lib.g_seed.argtypes = [P, P, l, i, f, f, i, i, i, f, i, i, i, i, i, f]
    lib.g_route.restype = l
    lib.g_route.argtypes = [P, i, i, i, f, f, i, f, f, f, f, f, f, f, i, i, i, i, i, i, i, i, i, P, l]
    lib.g_stamp.argtypes = [P, P, l, P, P, l, P, P, P, i]
    lib.g_conflicts.restype = l
    lib.g_conflicts.argtypes = [P, P, l, P, P, l, i, i, i, f, P]
    return lib


LIB = _lib()

M_SRC, M_TGT, M_OWN, M_NOVIA, M_OWN2, M_NECK = 1, 2, 4, 8, 16, 32


class Path(np.ndarray):
    """A routed path: its grid nodes (an int32 array), and .thin, which of them
    are narrow track (None: none). Anything sliced or joined from a path is a
    plain array of nodes again."""
    def __new__(cls, nodes, thin=None):
        p = np.asarray(nodes, np.int32).view(cls)
        p.thin = None if thin is None or not np.any(thin) else np.asarray(thin, bool)
        return p

    def __array_finalize__(self, obj):
        self.thin = None


def thin_of(p):
    t = getattr(p, "thin", None)
    return t if t is not None else np.zeros(len(p), bool)


def ptr(a):
    return a.ctypes.data_as(C.c_void_p)


def i32(a):
    return np.ascontiguousarray(a, dtype=np.int32)


class Grid:
    def __init__(self, board, K, layer_cost, engine=None):
        """engine: a trouting.metal Engine: the grid's arrays go into its shared buffers, so the GPU
        reads what the C core does, and route(field="gpu") computes the guidance field there."""
        b = board
        self.b, self.K = b, K
        self.lc = np.asarray(layer_cost, np.float32)
        self.engine = engine
        if engine is None:
            self.keep = [np.ascontiguousarray(x) for x in (b.D1, b.D2, b.N1, b.via_block)]
            # the no-track rule areas (None: there are none)
            self.nt = None if b.NT is None else np.ascontiguousarray(b.NT, np.float32)
            self.g = LIB.g_new(b.W, b.H, b.L, K, len(b.clrs), *[ptr(x) for x in self.keep],
                               None if self.nt is None else ptr(self.nt), ptr(self.lc))
        else:
            from .metal import GridBufs
            N = b.L * b.WH
            self._h = {}
            def buf(name, shape, dtype, like=None):
                h, a = engine.array(shape, dtype, like)
                self._h[name] = h
                return a
            self.keep = [buf("d1", b.D1.shape, np.float32, b.D1), buf("d2", b.D2.shape, np.float32, b.D2),
                         buf("n1", b.N1.shape, np.int32, b.N1), buf("vb", b.via_block.shape, np.uint8, b.via_block)]
            self.nt = None if b.NT is None else buf("nt", b.NT.shape, np.float32, b.NT)
            occ = buf("occ", (K * N,), np.uint16)
            hist = buf("hist", (N,), np.float32)
            mark = buf("mark", (N,), np.uint8)
            mgen = buf("mgen", (N,), np.uint32)
            self.g = LIB.g_new_ext(b.W, b.H, b.L, K, len(b.clrs), *[ptr(x) for x in self.keep],
                                   None if self.nt is None else ptr(self.nt), ptr(self.lc),
                                   ptr(occ), ptr(hist), ptr(mark), ptr(mgen))
            self.gbufs = GridBufs(*[self._h.get(n) for n in ("d1", "d2", "n1", "nt", "vb", "occ", "hist", "mark", "mgen")])
            # the layers a track may use somewhere: the others are no-track areas everywhere
            WH = b.WH
            self.active = [l for l in range(b.L) if self.nt is None or bool((self.nt[l * WH:(l + 1) * WH] > 0).any())]
        self.N = b.L * b.WH
        self.K = K
        self.occ = np.ctypeslib.as_array(C.cast(LIB.g_occ(self.g), C.POINTER(C.c_uint16)), (K * self.N,))
        self.hist = np.ctypeslib.as_array(C.cast(LIB.g_hist(self.g), C.POINTER(C.c_float)), (self.N,))
        self.out = np.zeros(1 << 22, np.int32)
        self.empty = np.zeros(0, np.int32)

    def __del__(self):
        if getattr(self, "g", None):
            LIB.g_free(self.g)
            self.g = None
        for h in getattr(self, "_h", {}).values():
            if h:
                self.engine.free(h)
        self._h = {}

    def route(self, net, cc, kt, kv, thr, vthr, src, tgt, own, novia, bbox, tbox,
              via_cost, pres, hmul=1.0, hard=False, kt2=None, thr2=None, own2=None, neck_cost=0.0, neck_switch=4.0, turn_cost=0.0, neck=None,
              field=False, field_w=0.9999):
        """A path (a Path, source first) or None. With neck_cost > 0 the track may
        narrow to class kt2 (threshold thr2, own copper own2) where it has to; with
        neck (nodes), only there. field: "gpu" (the guidance field from the Metal engine) or
        True (the CPU's) as A*'s estimate."""
        narrow = self._begin(cc, src, tgt, own, novia, own2, neck, neck_cost)
        s = i32(src)
        if not narrow:
            kt2, thr2 = kt, thr
        if field == "gpu":
            # the cost-to-go over the box, on the GPU, as A*'s estimate
            self.gpu_field(net, cc, kt, kv, thr, vthr, kt2, thr2, narrow, neck_cost, neck_switch, via_cost, pres,
                           hard, bbox, neck is not None and narrow)
            LIB.g_field_use(self.g, 1, field_w)
        elif field:
            # the cost-to-go over the box, computed here on the CPU (the GPU's reference), as
            # A*'s estimate
            LIB.g_field_ref(self.g, net, kt, kv, thr, vthr, kt2, thr2, neck_cost if narrow else 0.0, neck_switch,
                            via_cost, pres, int(hard), *bbox)
            LIB.g_field_use(self.g, 1, field_w)
        try:
            return self._seed_route(net, kt, kv, thr, vthr, kt2, thr2, narrow, s, pres, hard, tbox, hmul, neck_cost,
                                    neck_switch, turn_cost, via_cost, bbox)
        finally:
            if field:
                LIB.g_field_use(self.g, 0, 1.0)

    def _begin(self, cc, src, tgt, own, novia, own2, neck, neck_cost):
        """Start a search: its clearance class and marks. Returns whether it may narrow."""
        LIB.g_begin(self.g, cc)
        narrow = neck_cost > 0
        marks = [(src, M_SRC), (tgt, M_TGT), (own, M_OWN), (novia, M_NOVIA)]
        if narrow:
            marks += [(own, M_OWN2), (own2, M_OWN2), (neck, M_NECK)]
        LIB.g_neck_region(self.g, int(narrow and neck is not None))
        for arr, bit in marks:
            if arr is not None and len(arr):
                a = i32(arr)
                LIB.g_mark(self.g, ptr(a), len(a), bit)
        return narrow

    def compare_fields(self, net, cc, kt, kv, thr, vthr, src, tgt, own, novia, bbox, via_cost, pres, hard=False,
                       kt2=None, thr2=None, own2=None, neck_cost=0.0, neck_switch=4.0, neck=None, early=False):
        """The guidance field for this search on the CPU and on the GPU, compared (test/t_field.py):
        {bitwise, finite_mismatch, max_rel, t_gpu, t_cpu, nodes, passes}."""
        import time
        narrow = self._begin(cc, src, tgt, own, novia, own2, neck, neck_cost)
        if not narrow:
            kt2, thr2 = kt, thr
        t = time.perf_counter()
        ref = self.ref_field(net, cc, kt, kv, thr, vthr, kt2, thr2, narrow, neck_cost, neck_switch, via_cost, pres,
                             hard, bbox)
        t_cpu = time.perf_counter() - t
        p0 = self.engine.passes
        t = time.perf_counter()
        addr = self.gpu_field(net, cc, kt, kv, thr, vthr, kt2, thr2, narrow, neck_cost, neck_switch, via_cost, pres,
                              hard, bbox, neck is not None and narrow, exact=not early)
        t_gpu = time.perf_counter() - t
        clamp = self.engine.clamp()
        gpu = np.frombuffer((C.c_float * ref.size).from_address(addr), np.float32).reshape(ref.shape)
        bbox_c = self.box_clip(bbox)
        if early:
            # stopped once the sources were final: min(gpu, clamp) must never exceed the exact field
            # (admissible) and must equal it below the clamp
            g2 = np.minimum(gpu, np.float32(clamp))
            over = int((g2.astype(np.float64) > ref.astype(np.float64) * (1 + 1e-6) + 1e-6).sum())
            below = g2 < clamp
            wrong = int((below & (g2 != ref)).sum())
            return {"bitwise": over == 0 and wrong == 0, "finite_mismatch": over, "max_rel": float(wrong), "t_gpu": t_gpu,
                    "t_cpu": t_cpu, "nodes": int(ref.size), "passes": int(self.engine.passes - p0),
                    "tiles": int(self.engine.stats[1]), "box_tiles": 1, "sweeps": int(self.engine.stats[7]),
                    "gpu_us": int(self.engine.stats[3]), "stopped": int(self.engine.stats[8]), "clamp": clamp}
        fr, fg = ref < 1e29, gpu < 1e29
        dump = os.environ.get("TROUTING_FIELD_DUMP")
        if dump and ((fr != fg).any() or not np.array_equal(ref.view(np.uint32), gpu.view(np.uint32))) and not os.path.exists(dump):
            x0, y0, x1, y1 = self.box_clip(bbox)
            np.savez_compressed(dump, ref=ref, gpu=gpu.copy(), box=np.array([x0, y0, x1, y1]), net=net, narrow=narrow,
                                hard=hard, active=np.array(self.active), stats=np.array(list(self.engine.stats)),
                                tgt=i32(tgt), src=i32(src),
                                cost=np.frombuffer((C.c_float * ref.size).from_address(self.engine.lib.tm_scratch(0)), np.float32).copy(),
                                flag=np.frombuffer((C.c_uint8 * ref.size).from_address(self.engine.lib.tm_scratch(1)), np.uint8).copy())
        both = fr & fg
        rel = np.abs(ref[both].astype(np.float64) - gpu[both]) / np.maximum(np.abs(ref[both]), 1e-6) if both.any() else np.zeros(1)
        return {"bitwise": bool(np.array_equal(ref.view(np.uint32), gpu.view(np.uint32))),
                "finite_mismatch": int((fr != fg).sum()), "max_rel": float(rel.max()), "t_gpu": t_gpu, "t_cpu": t_cpu,
                "nodes": int(ref.size), "passes": int(self.engine.passes - p0), "tiles": int(self.engine.stats[1]),
                "box_tiles": int(-(-(bbox_c[2] - bbox_c[0] + 1) // 16) * -(-(bbox_c[3] - bbox_c[1] + 1) // 16)),
                "sweeps": int(self.engine.stats[7]), "gpu_us": int(self.engine.stats[3])}

    def box_clip(self, bbox):
        b = self.b
        return max(bbox[0], 0), max(bbox[1], 0), min(bbox[2], b.W - 1), min(bbox[3], b.H - 1)

    def gpu_field(self, net, cc, kt, kv, thr, vthr, kt2, thr2, narrow, neck_cost, neck_switch, via_cost, pres,
                  hard, bbox, neck_region, exact=False):
        """The guidance field on the GPU for the search set up so far (its marks are in place),
        handed to the C core as its estimate. Returns the field's address."""
        from .metal import Params, SLA16, MAXL
        b, N = self.b, self.N
        x0, y0, x1, y1 = self.box_clip(bbox)
        S = 2 if narrow else 1
        P = Params()
        P.W, P.H, P.L, P.S = b.W, b.H, b.L, S
        P.x0, P.y0, P.bw, P.bh = x0, y0, x1 - x0 + 1, y1 - y0 + 1
        P.tile = 16 if S * len(self.active) <= SLA16 and os.environ.get("TROUTING_TILE") != "8" else 8
        P.ntx, P.nty = -(-P.bw // P.tile), -(-P.bh // P.tile)
        P.net, P.hard, P.neck_region, P.has_nt = net, int(hard), int(neck_region), int(self.nt is not None)
        P.gen, P.N = LIB.g_gen(self.g), N
        P.cc_off, P.kt_off, P.kt2_off, P.kv_off = cc * N, kt * N, kt2 * N, kv * N
        P.nact = len(self.active)
        for i, l in enumerate(self.active):
            P.act[i] = l
        P.thr, P.thr2, P.vthr = thr, thr2, vthr
        P.mult[0], P.mult[1] = 1.0, neck_cost if narrow else 0.0
        P.neck_switch, P.via_cost, P.pres = neck_switch, via_cost, pres
        for l in range(min(b.L, MAXL)):
            P.lc[l] = float(self.lc[l])
        P.delta = float(os.environ.get("TROUTING_FIELD_DELTA", 2 * P.tile))
        P.early = 0 if exact else 1
        addr = self.engine.field(P, self.gbufs)
        LIB.g_field_ext(self.g, addr, x0, y0, x1, y1, S, self.engine.clamp())
        return addr

    def ref_field(self, net, cc, kt, kv, thr, vthr, kt2, thr2, narrow, neck_cost, neck_switch, via_cost, pres,
                  hard, bbox):
        """The same field on the CPU (g_field_ref), as a numpy copy: (S, L, bh, bw)."""
        x0, y0, x1, y1 = self.box_clip(bbox)
        S = 2 if narrow else 1
        LIB.g_field_ref(self.g, net, kt, kv, thr, vthr, kt2, thr2, neck_cost if narrow else 0.0, neck_switch,
                        via_cost, pres, int(hard), *bbox)
        n = S * self.b.L * (y1 - y0 + 1) * (x1 - x0 + 1)
        addr = LIB.g_field_box(self.g, x0, y0, x1, y1, S)
        return np.frombuffer((C.c_float * n).from_address(addr), np.float32).reshape(S, self.b.L, y1 - y0 + 1, x1 - x0 + 1).copy()

    def _seed_route(self, net, kt, kv, thr, vthr, kt2, thr2, narrow, s, pres, hard, tbox, hmul, neck_cost,
                    neck_switch, turn_cost, via_cost, bbox):
        if LIB.g_seed(self.g, ptr(s), len(s), net, thr, thr2, int(narrow), kt, kt2, pres, int(hard),
                      *tbox, hmul) == 0:
            return None
        n = LIB.g_route(self.g, net, kt, kv, thr, vthr, kt2, thr2, neck_cost if narrow else 0.0, neck_switch, turn_cost,
                        via_cost, pres, hmul, int(hard), *bbox, *tbox, ptr(self.out), len(self.out))
        if n < 0:
            return None
        u = self.out[:n][::-1]
        thin = u >= self.N
        nodes = np.where(thin, u - self.N, u)
        # a width change is two search nodes on one grid node: keep one, wide (the
        # wider stamp is the safe one; both widths fit there)
        if n > 1:
            same = np.r_[False, nodes[1:] == nodes[:-1]]
            if same.any():
                thin[np.nonzero(same)[0] - 1] = False
                keep = ~same
                nodes, thin = nodes[keep], thin[keep]
        return Path(nodes, thin)

    def pops(self):
        """Heap pops since the last call (the search log's measure of work)."""
        return int(LIB.g_pops(self.g))

    def field_pops(self):
        """The CPU field's pops since the last call."""
        return int(LIB.g_field_pops(self.g))

    def last_cost(self):
        """The cost of the last path found (g at the target it reached)."""
        return float(LIB.g_last_cost(self.g))

    def stamp(self, nodes, thin, vias, rt, rt2, rv, sign):
        nodes, vias = i32(nodes), i32(vias)
        th = np.ascontiguousarray(thin, np.uint8) if thin is not None else None
        rt, rt2, rv = (np.asarray(x, np.float32) for x in (rt, rt2, rv))
        LIB.g_stamp(self.g, ptr(nodes), len(nodes), ptr(th) if th is not None else None,
                    ptr(vias), len(vias), ptr(rt), ptr(rt2), ptr(rv), sign)

    def conflicts(self, nodes, thin, vias, kt, kt2, kv, hadd=0.0):
        nodes, vias = i32(nodes), i32(vias)
        th = np.ascontiguousarray(thin, np.uint8) if thin is not None else None
        out = np.zeros(len(nodes) + len(vias) * 32 + 1, np.int32)
        m = LIB.g_conflicts(self.g, ptr(nodes), len(nodes), ptr(th) if th is not None else None,
                            ptr(vias), len(vias), kt, kt2, kv, hadd, ptr(out))
        return out[:m]
