"""Batched GW likelihood on GPU, matching dingo's StationaryGaussianGWLikelihood.

``JaxLikelihoodEngine`` wraps an existing (CPU) dingo / dingo-lensing likelihood
object and reuses its data (whitened strains, ASDs, log_Zn, interferometers,
reference time, waveform generator), so there is one source of truth for the
event data and settings.

    log L = log_Zn + sum_ifo Re<d, mu> - 1/2 sum_ifo <mu, mu>     (whitened data)

The signal mu follows dingo's GWSignal step by step, in the same order:
polarizations (waveform.HybridXPHM) -> lensing amplification -> distance
rescaling -> antenna projection -> time translation -> whitening. Every step
that dingo evaluates in reduced precision (float32 frequencies, float32 ASDs)
is evaluated on the host with dingo's own expressions, so the result agrees
with the CPU likelihood to machine precision.
"""
import time
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from dingo.gw.domains import UniformFrequencyDomain
from dingo.gw.prior import split_off_extrinsic_parameters
from dingo.gw.transforms.detector_transforms import time_delay_from_geocenter

from .lalxphm import evaluate as xev
from .waveform import HybridXPHM

_SUPPORTED_APPROXIMANTS = ("IMRPhenomXPHM",)
_WORKER_ENGINE = None  # set in the parent before forking host-preparation workers


def _worker_interp(args):
    """dingo's synthetic-phase sampling for a chunk of rows (in a host worker; reseeded per call)."""
    from dingo.gw.result import interpolated_sample_and_log_prob_multi

    np.random.seed()
    phases, posterior = args
    return interpolated_sample_and_log_prob_multi(phases, posterior, 1)


def _worker_prepare(args):
    theta, phases = args
    return _WORKER_ENGINE._prepare_chunk(theta, phases)


class JaxLikelihoodEngine:
    def __init__(
        self,
        likelihood,
        batch_size: int = 128,
        phase_grid_batch_size: Optional[int] = None,
        verbose: bool = True,
        host_workers: int = 1,
    ):
        self.lk = likelihood
        self.host_workers = max(1, int(host_workers))
        self.batch_size = int(batch_size)
        # The phase-grid kernel evaluates 9 waveforms per sample in one jit.
        self.phase_grid_batch_size = int(phase_grid_batch_size or max(1, self.batch_size // 8))
        self.verbose = verbose
        self._check_supported()

        wfg = likelihood.waveform_generator
        self.wfg = wfg
        self.data_domain = likelihood.data_domain
        self.n_data = len(self.data_domain)
        self.min_idx = int(self.data_domain.min_idx)
        if len(wfg.domain) < self.n_data:
            raise NotImplementedError("waveform domain shorter than data domain")
        self.xphm = HybridXPHM(wfg)

        ifos = list(likelihood.whitened_strains.keys())
        self.ifo_names = ifos
        self.ifo_list = [ifo for name in ifos for ifo in likelihood.ifo_list if ifo.name == name]
        self.t_ref = likelihood.t_ref
        self.lensed = hasattr(wfg, "_model")
        d = np.stack([likelihood.whitened_strains[k] for k in ifos])
        # WhitenAndScaleStrain: strain / (asd * noise_std), with dingo's dtypes
        denom = np.stack([np.asarray(likelihood.asd[k] * self.data_domain.noise_std) for k in ifos])
        # time_translate_data: frequencies as stored by the domain, upcast exactly
        f_data = np.asarray(self.data_domain.sample_frequencies).astype(np.float64)
        self.log_Zn = float(likelihood.log_Zn)
        mask = np.zeros(self.n_data)
        mask[self.min_idx:] = 1.0

        # Host-preparation workers are forked now, before JAX touches the GPU.
        self._pool = None
        if self.host_workers > 1:
            import multiprocessing as mp

            global _WORKER_ENGINE
            _WORKER_ENGINE = self
            self._pool = mp.get_context("fork").Pool(self.host_workers)

        self.d = jnp.asarray(d)
        self.denom = jnp.asarray(denom.astype(np.float64))
        self.f_data = jnp.asarray(f_data)
        self.sum_mask = jnp.asarray(mask)

        self._loglike_jit = jax.jit(self._loglike_batch)
        self._phase_grid_jit = jax.jit(self._phase_grid_batch)
        self.n_cpu_fallback = 0

    # ------------------------------------------------------------------ checks
    def _check_supported(self):
        lk = self.lk
        wfg = lk.waveform_generator
        approx = getattr(wfg, "approximant_str", None)
        if approx is None:
            import lalsimulation as LS

            approx = LS.GetStringFromApproximant(wfg.approximant)
        if approx not in _SUPPORTED_APPROXIMANTS:
            raise NotImplementedError(f"JAX backend: approximant {approx} not supported.")
        if not isinstance(wfg.domain, UniformFrequencyDomain) or not isinstance(
            lk.data_domain, UniformFrequencyDomain
        ):
            raise NotImplementedError("JAX backend supports UniformFrequencyDomain only.")
        if getattr(lk, "time_marginalization", False) or getattr(lk, "phase_marginalization", False):
            raise NotImplementedError("JAX backend: time/phase marginalization not supported.")
        if getattr(lk, "calibration_marginalization_kwargs", None):
            raise NotImplementedError("JAX backend: calibration marginalization not supported.")
        if wfg.spin_conversion_phase is None:
            raise NotImplementedError(
                "JAX backend requires spin_conversion_phase to be set (dingo default 0.0)."
            )
        if getattr(wfg, "f_start", None) is not None:
            raise NotImplementedError("JAX backend: f_start not supported yet.")
        if getattr(lk, "whiten", True) is False:
            raise NotImplementedError("JAX backend expects whitened signals.")

    # ------------------------------------------------------------ preparation
    def _prepare(self, theta: pd.DataFrame, phases=None):
        """Host side, split over the forked worker processes if there are any."""
        n = len(theta)
        if self._pool is None or n < 2 * self.host_workers:
            return self._prepare_chunk(theta, phases)
        edges = np.linspace(0, n, self.host_workers + 1).astype(int)
        chunks = [(theta.iloc[a:b], phases) for a, b in zip(edges[:-1], edges[1:])]
        parts = self._pool.map(_worker_prepare, chunks)
        return jax.tree_util.tree_map(lambda *xs: np.concatenate(xs, axis=0), *parts)

    def _prepare_chunk(self, theta: pd.DataFrame, phases=None):
        """Host side: dingo's parameter handling, LAL setup, lensing, projection scalars."""
        rows = [d[1].to_dict() for d in theta.iterrows()]
        intrinsic, amp, proj = [], [], []
        for row in rows:
            th_int, th_ext = split_off_extrinsic_parameters(row)
            th_int = {k: float(v) for k, v in th_int.items()}  # GWSignal.signal
            params = dict(th_int)
            params.pop("sample_index", None)
            if self.lensed:
                # LensedWaveformGenerator.generate_hplus_hcross / generate_lensed_FD_waveform
                resolved = self.wfg._resolve_lensing_parameters(params)
                F = self.wfg._get_lensing_amplification_factor(
                    self.wfg.domain.sample_frequencies, {**params, **resolved}
                )
                amp.append(np.asarray(F)[: self.n_data])
            intrinsic.append(params)
            # ProjectOntoDetectors (+ GetDetectorTimes)
            d_ratio = th_int["luminosity_distance"] / th_ext["luminosity_distance"]
            ra, dec, psi = th_ext["ra"], th_ext["dec"], th_ext["psi"]
            tc_ref = th_int["geocent_time"]
            fp, fc, dts = [], [], []
            for ifo in self.ifo_list:
                fp.append(ifo.antenna_response(ra, dec, self.t_ref, psi, mode="plus"))
                fc.append(ifo.antenna_response(ra, dec, self.t_ref, psi, mode="cross"))
                ifo_time = th_ext["geocent_time"] + time_delay_from_geocenter(ifo, ra, dec, self.t_ref)
                dts.append(ifo_time - tc_ref)
            proj.append((d_ratio, fp, fc, dts))
        inp = self.xphm.prepare(intrinsic, phases=phases)
        lens = np.stack(amp).astype(np.complex128) if self.lensed else np.ones((len(rows), 1), np.complex128)
        d_ratio = np.array([p[0] for p in proj], dtype=np.float64)
        fp = np.array([p[1] for p in proj], dtype=np.float64)
        fc = np.array([p[2] for p in proj], dtype=np.float64)
        dt = np.array([p[3] for p in proj], dtype=np.float64)
        return inp, lens, d_ratio, fp, fc, dt

    # ------------------------------------------------------------ JAX kernels
    def _project(self, hp, hc, lens, d_ratio, fp, fc, dt):
        """Polarizations (B, ..., N_wfg) -> whitened strains (B, ..., n_ifo, n_data)."""
        hp = hp[..., : self.n_data]
        hc = hc[..., : self.n_data]
        extra = hp.ndim - 2
        if self.lensed:
            L = lens.reshape(lens.shape[:1] + (1,) * extra + lens.shape[1:])
            hp = hp * L
            hc = hc * L
        dr = d_ratio.reshape((-1,) + (1,) * (extra + 1))
        hc = xev._rc(dr, hc)
        hp = xev._rc(dr, hp)
        hp = hp[..., None, :]
        hc = hc[..., None, :]
        sh = (fp.shape[0],) + (1,) * extra + (fp.shape[1], 1)
        strain = xev._rc(fp.reshape(sh), hp) + xev._rc(fc.reshape(sh), hc)
        phase = 2 * np.pi * (dt.reshape(sh) * self.f_data)
        strain = strain * xev._cexp_i(-phase)
        den = self.denom.reshape((1,) * (extra + 1) + self.denom.shape)
        return jax.lax.complex(jnp.real(strain) / den, jnp.imag(strain) / den)

    def _loglike_batch(self, inp, lens, d_ratio, fp, fc, dt):
        hp, hc = self.xphm(inp)
        mu = self._project(hp, hc, lens, d_ratio, fp, fc, dt)  # (B, I, N)
        re_d, im_d = jnp.real(self.d)[None], jnp.imag(self.d)[None]
        re_m, im_m = jnp.real(mu), jnp.imag(mu)
        kappa2 = jnp.sum((re_d * re_m + im_d * im_m) * self.sum_mask, axis=(1, 2))
        rho2 = jnp.sum((re_m * re_m + im_m * im_m) * self.sum_mask, axis=(1, 2))
        return self.log_Zn + kappa2 - 1 / 2.0 * rho2

    def _phase_grid_batch(self, inp_m, lens, d_ratio, fp, fc, dt, phases):
        hp_m, hc_m = self.xphm.polarizations_m(inp_m, self._grid_phases)  # (B, M, N)
        mu = self._project(hp_m, hc_m, lens, d_ratio, fp, fc, dt)  # (B, M, I, N)
        mu = mu * self.sum_mask
        kappa_m = jnp.einsum("in,bmin->bm", jnp.conj(self.d), mu)
        rho_mn = jnp.einsum("bmin,bkin->bmk", jnp.conj(mu), mu)
        ms = jnp.arange(-(mu.shape[1] // 2), mu.shape[1] // 2 + 1)
        e_m = jnp.exp(-1j * ms[None, :] * phases[:, None])  # (P, M)
        kappa2 = jnp.einsum("bm,pm->bp", kappa_m, e_m).real
        # sum_{m,n} rho_mn exp(-i (n - m) phi) = sum conj(e_m) rho_mn e_n
        rho2 = jnp.einsum("pm,bmk,pk->bp", jnp.conj(e_m), rho_mn, e_m).real
        return self.log_Zn + kappa2 - 0.5 * rho2

    _grid_phases = tuple(2 * np.pi * np.arange(9) / 9)

    # ---------------------------------------------------------------- batching
    def _run_batched(self, theta: pd.DataFrame, fn, extra_args=(), batch_size=None, phases=None):
        """Fixed-shape batches; host preparation of batch i+1 overlaps the device work on batch i."""
        n = len(theta)
        B = batch_size or self.batch_size
        starts = list(range(0, n, B))

        def prep(s):
            idx = np.arange(s, min(s + B, n))
            pad = np.concatenate([idx, np.full(B - len(idx), idx[0])])  # fixed shape
            inp, lens, d_ratio, fp, fc, dt = self._prepare(theta.iloc[pad], phases=phases)
            bad = inp.pop("bad")
            dev = jax.tree_util.tree_map(jnp.asarray, (inp, lens, d_ratio, fp, fc, dt))
            return len(idx), bad[: len(idx)], dev

        outs, bad_all = [], []
        nxt = prep(starts[0]) if starts else None
        for j in range(len(starts)):
            m, bad, dev = nxt
            out = fn(*dev, *extra_args)  # asynchronous dispatch
            nxt = prep(starts[j + 1]) if j + 1 < len(starts) else None
            outs.append(np.asarray(out)[:m])
            bad_all.append(bad)
        return np.concatenate(outs, axis=0), np.concatenate(bad_all)

    def log_likelihood_multi(self, theta: pd.DataFrame) -> np.ndarray:
        t0 = time.time()
        logl, bad = self._run_batched(theta, self._loglike_jit)
        for i in np.flatnonzero(bad):
            logl[i] = self.lk.log_likelihood(theta.iloc[i].to_dict())
        self.n_cpu_fallback = int(bad.sum())
        if self.verbose:
            print(
                f"[jax] {len(theta)} likelihoods in {time.time() - t0:.1f} s "
                f"({self.n_cpu_fallback} on CPU: LAL setup failed)."
            )
        return logl

    def log_likelihood_phase_grid_multi(self, theta: pd.DataFrame, phases: np.ndarray) -> np.ndarray:
        """(B, P) log likelihoods on the phase grid (phase = 0 reference, like dingo)."""
        t0 = time.time()
        theta = theta.copy()
        theta["phase"] = 0.0
        ph = jnp.asarray(np.asarray(phases, dtype=np.float64))
        logl, bad = self._run_batched(
            theta,
            self._phase_grid_jit,
            extra_args=(ph,),
            batch_size=self.phase_grid_batch_size,
            phases=self._grid_phases,
        )
        for i in np.flatnonzero(bad):
            logl[i] = self.lk.log_likelihood_phase_grid(theta.iloc[i].to_dict(), np.asarray(phases))
        self.n_cpu_fallback = int(bad.sum())
        if self.verbose:
            print(
                f"[jax] phase grid ({len(phases)} phases) for {len(theta)} samples in "
                f"{time.time() - t0:.1f} s ({self.n_cpu_fallback} on CPU)."
            )
        return logl
