"""Batched IMRPhenomXPHM polarizations, bit-matched to dingo's LAL calls.

dingo's WaveformGenerator (UniformFrequencyDomain) calls ``LS.SimInspiralFD``
and post-processes the result. This module reproduces that chain:

  host (per sample, CPU)
    * dingo's own parameter conversion (``wfg._convert_parameters``);
    * SimInspiralFD's conditioning scalars (fstart, taper bins, tshift, epoch),
      computed by the same LAL functions (shim ``xphm_condition``);
    * the IMRPhenomXPHM setup by LAL itself (lalxphm.lalsetup), so every
      ill-conditioned coefficient is bit-identical to LAL;
    * dingo's undo of the SimInspiralFD time shift,
      ``np.exp(-1j * 2 * np.pi * dt * wfg.domain())``. dingo's domain() is float32,
      so numpy evaluates this phasor in complex64; it is computed here with the
      identical expression and shipped to the device.
  device (JAX)
    * the per-frequency IMRPhenomXPHM evaluation (lalxphm.evaluate);
    * SimInspiralFD's taper, Nyquist bin and exp(2 pi i f tshift) phasor;
    * multiplication by dingo's time-shift phasor.

The reference is PrecVersion 222/223 without multibanding: the waveform
generator's lal_params must select it (``reference_lal_params``).
"""
import ctypes
from functools import partial
from typing import Dict, List

import jax
import jax.numpy as jnp
import lal
import lalsimulation as LS
import numpy as np

from ..lal_reference import reference_lal_params  # noqa: F401  (re-exported)
from .lalxphm import evaluate as xev
from .lalxphm.lalsetup import XPHMSetup


def check_lal_params(lal_params) -> int:
    """Return the PrecVersion of lal_params; raise if it is not the JAX reference model."""
    if lal_params is None:
        raise NotImplementedError(
            "JAX backend reproduces IMRPhenomXPHM with PrecVersion 223 and multibanding off; "
            "the waveform generator uses LAL defaults (PrecVersion 300, multibanding). Set "
            "wfg.lal_params = dingo_lensing.jax_backend.waveform.reference_lal_params()."
        )
    prec = LS.SimInspiralWaveformParamsLookupPhenomXPrecVersion(lal_params)
    mb = (
        LS.SimInspiralWaveformParamsLookupPhenomXHMThresholdMband(lal_params),
        LS.SimInspiralWaveformParamsLookupPhenomXPHMThresholdMband(lal_params),
    )
    if prec not in (222, 223) or any(m != 0 for m in mb):
        raise NotImplementedError(
            f"JAX backend needs PrecVersion 222/223 with multibanding off (got PrecVersion {prec}, "
            f"thresholds {mb}). Use reference_lal_params()."
        )
    return int(prec)


class HybridXPHM:
    """SimInspiralFD-conditioned IMRPhenomXPHM, as dingo's generate_FD_waveform returns it."""

    def __init__(self, wfg):
        self.wfg = wfg
        self.prec_version = check_lal_params(wfg.lal_params)
        self.setup = XPHMSetup(self.prec_version)
        lib = self.setup.lib
        lib.xphm_condition.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2
        self._condition = lib.xphm_condition
        self.domain_f = wfg.domain()  # float32 in dingo; used only for the time-shift phasor
        self.N = len(wfg.domain)
        self.delta_f = float(wfg.domain.delta_f)
        # numpy here: no device work in the constructor (host worker pools fork after it)
        self.freqs = np.arange(self.N, dtype=np.float64) * self.delta_f
        self.layout = self._layout()
        layout, freqs = self.layout, self.freqs

        def single(P, k0, k1, tshift, time_shift):
            return _conditioned_single(_unpack(P, layout), k0, k1, tshift, time_shift, freqs)

        self._batched = jax.jit(jax.vmap(single))

    def _layout(self):
        """Static packing layout of the setup fields (from one fixed reference setup)."""
        row = np.array([[60 * lal.MSUN_SI, 40 * lal.MSUN_SI, 0.3, 0.1, 0.2, -0.1, 0.2, 0.1,
                         1e8 * lal.PC_SI, 0.7, 0.3, 15.0, 1024.0, 0.125, 20.0]])
        C, _ = self.setup.run(row)
        return _pack(C, 1)[1]

    # ------------------------------------------------------------------ host
    def _lal_args(self, row):
        p = {k: float(v) for k, v in row.items()}
        p["f_ref"] = self.wfg.f_ref
        tup, _ = self.wfg._convert_parameters(p, self.wfg.lal_params, return_target_function=True)
        return tup

    def prepare(self, rows: List[Dict[str, float]], phases=None) -> Dict[str, np.ndarray]:
        """Host-side inputs for a batch of intrinsic-parameter dicts.

        phases: optional sequence of phase values. If given, the setup runs once per
        phase (overriding the samples' phase) and every setup field gets an extra
        axis of that length after the batch axis.
        """
        B = len(rows)
        setup_rows = []
        cond = np.zeros((B, 8))
        ts = np.zeros((B, self.N), np.complex64)
        dp = ctypes.POINTER(ctypes.c_double)
        for i, row in enumerate(rows):
            t = self._lal_args(row)
            m1, m2, s1x, s1y, s1z, s2x, s2y, s2z, r, iota, phase = t[:11]
            delta_f, f_min, f_max, f_ref = t[14:18]
            cin = np.array([m1, m2, s1z, s2z, f_min, f_max, delta_f, f_ref], dtype=np.float64)
            self._condition(cin.ctypes.data_as(dp), cond[i].ctypes.data_as(dp))
            # XLALSimInspiralFD -> XLALSimIMRPhenomXPHM(f_min = fstart, f_max, deltaF, f_ref)
            setup_rows.append(
                [m1, m2, s1x, s1y, s1z, s2x, s2y, s2z, r, iota, phase, cond[i, 0], f_max, delta_f, cond[i, 7]]
            )
            # dingo: dt = 1 / hp.deltaF + epoch; time_shift = exp(-1j 2 pi dt f), float32 f
            dt = 1 / delta_f + (int(cond[i, 5]) + int(cond[i, 6]) * 1e-9)
            ts[i] = np.exp(-1j * 2 * np.pi * dt * self.domain_f)
        setup_rows = np.asarray(setup_rows)
        K = 1 if phases is None else len(phases)
        rep = np.repeat(setup_rows, K, axis=0)
        if phases is not None:
            rep[:, 10] = np.tile(np.asarray(phases, dtype=np.float64), B)
        C, _ = self.setup.run(rep)
        # Samples whose LAL setup fails (LAL would raise in SimInspiralFD too) are
        # flagged and replaced by a valid row so that shapes stay fixed.
        failed = C["extras"][:, 0] != 0
        bad = failed.reshape(B, K).any(axis=1)
        if bad.all():
            raise RuntimeError("LAL IMRPhenomXPHM setup failed for every sample in the batch")
        if bad.any():
            good = np.flatnonzero(~failed)[0]
            for k, v in C.items():
                v[failed] = v[good]
        xev.supported(C)
        nb = 1
        if phases is not None:
            C = {k: v.reshape((B, K) + v.shape[1:]) for k, v in C.items()}
            nb = 2
        P, layout = _pack(C, nb)
        assert layout == self.layout
        return {"P": P, "k0": cond[:, 2], "k1": cond[:, 3], "tshift": cond[:, 4], "time_shift": ts,
                "bad": bad}

    # ---------------------------------------------------------------- device
    def __call__(self, inp):
        """Batched (B, N) h_plus, h_cross from prepare()'s output (without "bad"; may be on device)."""
        return self._batched(inp["P"], inp["k0"], inp["k1"], inp["tshift"], inp["time_shift"])

    def polarizations_m(self, inp_m, phases):
        """Mode contributions pol_m transforming as exp(-i m phase), m = -K//2..K//2.

        inp_m: prepare(rows, phases=phases) with K equally spaced phases 2 pi k / K
        (K = 9). With the Cartesian spins fixed (spin_conversion_phase), h(phase)
        is a trigonometric polynomial with |m| <= 4, so the DFT over the K phases
        gives its coefficients exactly. Returns (B, K, N) arrays.
        """
        K = len(phases)
        hp_k, hc_k = jax.vmap(
            lambda P: self._batched(P, inp_m["k0"], inp_m["k1"], inp_m["tshift"], inp_m["time_shift"]),
            in_axes=1,
            out_axes=1,
        )(inp_m["P"])
        ms = jnp.arange(-(K // 2), K // 2 + 1)
        dft = jnp.exp(1j * ms[:, None] * jnp.asarray(phases)[None, :]) / K
        return jnp.einsum("mk,bkn->bmn", dft, hp_k), jnp.einsum("mk,bkn->bmn", dft, hc_k)


def _pack(C, nb):
    """Group the setup fields by dtype into a few (batch..., K) arrays (few host-device transfers)."""
    layout, groups, sizes = [], {}, {}
    for k in sorted(C):
        v = np.asarray(C[k])
        tail = v.shape[nb:]
        g = v.dtype.str
        layout.append((k, g, sizes.get(g, 0), tail))
        groups.setdefault(g, []).append(v.reshape(v.shape[:nb] + (-1,)))
        sizes[g] = sizes.get(g, 0) + int(np.prod(tail, dtype=int))
    return {g: np.concatenate(xs, axis=-1) for g, xs in groups.items()}, tuple(layout)


def _unpack(P, layout):
    """Inverse of _pack for one sample (inside jit)."""
    out = {}
    for k, g, off, tail in layout:
        n = int(np.prod(tail, dtype=int))
        out[k] = P[g][off:off + n].reshape(tail)
    return out


def _conditioned_single(C, k0, k1, tshift, time_shift, freqs):
    """One sample: LAL XPHM -> SimInspiralFD conditioning -> dingo's time-shift undo."""
    hp, hc = xev.xphm_polarizations(C, freqs)
    N = freqs.shape[0]
    k = jnp.arange(N)
    kf = k.astype(jnp.float64)
    # w = 0.5 - 0.5 cos(LAL_PI (k - k0) / (double)(k1 - k0)) for k0 <= k < k1; 0 below k0
    w = 0.5 - 0.5 * jnp.cos(xev.LAL_PI * (kf - k0) / (k1 - k0))
    zero = k < k0
    taper = (k >= k0) & (k < k1)
    hp = jnp.where(zero, 0.0 + 0.0j, jnp.where(taper, xev._rc(w, hp), hp))
    hc = jnp.where(zero, 0.0 + 0.0j, jnp.where(taper, xev._rc(w, hc), hc))
    hp = hp.at[N - 1].set(0.0)
    hc = hc.at[N - 1].set(0.0)
    # phasefac = cexp(2.0 * LAL_PI * I * k * deltaF * tshift)
    deltaF = freqs[1]
    phasefac = xev._cexp_i(2.0 * xev.LAL_PI * kf * deltaF * tshift)
    hp = hp * phasefac
    hc = hc * phasefac
    ts = time_shift.astype(jnp.complex128)
    return hp * ts, hc * ts
