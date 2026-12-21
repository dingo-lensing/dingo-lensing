"""ctypes front end of the LAL IMRPhenomXPHM setup shim.

`XPHMSetup.run(params)` runs LAL's own setup (bit-identical to what
lalsimulation computes) for a batch of samples and returns named struct fields
as numpy arrays, ready to be moved to the device for the JAX evaluator.
"""
import ctypes

import numpy as np

from . import build
from .fields import DTYPE_SIZE, FIELDS, HM22_FIELDS, KINDS

N_PARAMS = 15  # m1_SI m2_SI chi1x chi1y chi1z chi2x chi2y chi2z dist_m incl phiRef f_min f_max deltaF fRef
NP_DTYPE = {"f8": np.float64, "i4": np.int32, "u2": np.uint16, "c16": np.complex128, "c8": np.complex64}

# extras layout (must match shim.c)
X_STATUS, X_LINB, X_PHIFREF, X_AMP0_22, X_ISTART, X_ISTOP, X_HM_ACTIVE = range(7)


class XPHMSetup:
    def __init__(self, prec_version=223):
        import lalsimulation  # noqa: F401  (load the wheel's libraries first)

        self.lib = ctypes.CDLL(build.build(verbose=False))
        self.prec_version = int(prec_version)
        sizes = (ctypes.c_size_t * 7)()
        self.lib.xphm_sizes(sizes)
        self.size = {k: int(sizes[i]) for i, k in enumerate(KINDS)}
        self.n_hm = self.lib.xphm_n_hm()
        self.n_extras = self.lib.xphm_n_extras()

        n = self.lib.xphm_n_fields()
        assert n == len(FIELDS), "fields_table.h is stale: rebuild with build.py --force"
        kind, off, sz = ctypes.c_int(), ctypes.c_size_t(), ctypes.c_size_t()
        self.offsets = {}
        for i, (k, name, dtype, count) in enumerate(FIELDS):
            self.lib.xphm_field(i, ctypes.byref(kind), ctypes.byref(off), ctypes.byref(sz))
            assert KINDS[kind.value] == k
            if sz.value != DTYPE_SIZE[dtype] * count:
                raise RuntimeError(f"{k}.{name}: C size {sz.value} != {dtype}x{count}")
            self.offsets[(k, name)] = off.value

        c = ctypes
        self.lib.xphm_setup.argtypes = [c.POINTER(c.c_double), c.c_int] + [c.c_char_p] * 9 + [
            c.POINTER(c.c_double)
        ]
        self.lib.xphm_setup.restype = c.c_int

    # ------------------------------------------------------------------
    def _alloc(self, B):
        s, H = self.size, self.n_hm
        return {
            "wf": np.zeros((B, s["wf"]), np.uint8),
            "prec": np.zeros((B, s["prec"]), np.uint8),
            "amp22": np.zeros((B, s["amp22"]), np.uint8),
            "phase22": np.zeros((B, s["phase22"]), np.uint8),
            "hmwf": np.zeros((B, H, s["hmwf"]), np.uint8),
            "hmamp": np.zeros((B, H, s["hmamp"]), np.uint8),
            "hmphase": np.zeros((B, H, s["hmphase"]), np.uint8),
            "hmamp22": np.zeros((B, H, s["amp22"]), np.uint8),
            "hmphase22": np.zeros((B, H, s["phase22"]), np.uint8),
        }

    def run_raw(self, params):
        """Run the setup for params (B, 15). Returns raw struct bytes and extras."""
        params = np.ascontiguousarray(params, dtype=np.float64)
        assert params.ndim == 2 and params.shape[1] == N_PARAMS
        B = params.shape[0]
        raw = self._alloc(B)
        extras = np.zeros((B, self.n_extras), np.float64)
        dp = ctypes.POINTER(ctypes.c_double)
        order = ("wf", "prec", "amp22", "phase22", "hmwf", "hmamp", "hmphase", "hmamp22", "hmphase22")
        for b in range(B):
            ptrs = [raw[k][b].ctypes.data_as(ctypes.c_char_p) for k in order]
            self.lib.xphm_setup(
                params[b].ctypes.data_as(dp), self.prec_version, *ptrs, extras[b].ctypes.data_as(dp)
            )
        return raw, extras

    def _read(self, buf, kind, name, dtype, count):
        off = self.offsets[(kind, name)]
        nbytes = DTYPE_SIZE[dtype] * count
        flat = np.ascontiguousarray(buf[..., off : off + nbytes])
        arr = flat.view(NP_DTYPE[dtype]).reshape(buf.shape[:-1] + ((count,) if count > 1 else ()))
        return arr

    def fields(self, raw):
        out = {}
        for kind, name, dtype, count in FIELDS:
            out[f"{kind}.{name}"] = self._read(raw[kind], kind, name, dtype, count)
        for kind, name, dtype, count in HM22_FIELDS:
            hk = "hm" + kind
            out[f"{hk}.{name}"] = self._read(raw[hk], kind, name, dtype, count)
        return out

    def run(self, params):
        raw, extras = self.run_raw(params)
        out = self.fields(raw)
        out["extras"] = extras
        return out, raw
