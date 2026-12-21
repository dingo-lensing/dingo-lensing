"""Phase-1 agreement gate: ripple IMRPhenomXPHM (JAX) vs LAL as dingo calls it.

dingo (UniformFrequencyDomain) generates polarizations with LS.SimInspiralFD, which
for FD approximants calls ChooseFDWaveform from a lowered f_start, tapers up to
f_min and applies a tmerge time-shift phasor. We reproduce that conditioning
around ripple's generate_xphm and compare against:

  (a) LAL with PrecVersion=223, multibanding off   -> tests the port itself
  (b) LAL defaults (PrecVersion 300, multibanding) -> what training data used

Mismatches are noise weighted (aLIGO design ASD) and *not* maximised over time or
phase, because the likelihood needs exact agreement.

Usage:
  CUDA_VISIBLE_DEVICES=2 python compare_xphm.py --n 300 --out results.npz
"""
import argparse
import time

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import lal  # noqa: E402
import lalsimulation as LS  # noqa: E402
from bilby.gw.detector import PowerSpectralDensity  # noqa: E402
from dingo.gw.domains import build_domain  # noqa: E402
from dingo.gw.prior import build_prior_with_defaults  # noqa: E402
from dingo.gw.waveform_generator import WaveformGenerator  # noqa: E402
from ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import generate_xphm  # noqa: E402

PRIOR = {
    "mass_1": "bilby.core.prior.Constraint(minimum=5.0, maximum=150.0)",
    "mass_2": "bilby.core.prior.Constraint(minimum=5.0, maximum=150.0)",
    "chirp_mass": "bilby.gw.prior.UniformInComponentsChirpMass(minimum=10.0, maximum=100.0)",
    "mass_ratio": "bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.125, maximum=1.0)",
    "phase": "default",
    "a_1": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.99)",
    "a_2": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.99)",
    "tilt_1": "default",
    "tilt_2": "default",
    "phi_12": "default",
    "phi_jl": "default",
    "theta_jn": "default",
    "luminosity_distance": 100.0,
    "geocent_time": 0.0,
}
DOMAIN = {"type": "FrequencyDomain", "f_min": 20.0, "f_max": 1024.0, "delta_f": 0.125}
F_REF = 20.0
EXTRA_TIME_FRACTION = 0.1  # LALSimInspiral.c defaults used by SimInspiralFD
EXTRA_CYCLES = 3.0


def lal_dict(prec_version=None, mband_off=False):
    d = lal.CreateDict()
    if prec_version is not None:
        LS.SimInspiralWaveformParamsInsertPhenomXPrecVersion(d, prec_version)
    if mband_off:
        LS.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(d, 0)
        LS.SimInspiralWaveformParamsInsertPhenomXPHMThresholdMband(d, 0)
    return d


def simfd_conditioning(m1_si, m2_si, s1z, s2z, f_min, f_max, delta_f):
    """Scalars of XLALSimInspiralFD's FD-approximant branch (per sample, CPU)."""
    fisco = 1.0 / (9.0**1.5 * np.pi * (m1_si + m2_si) * lal.MTSUN_SI / lal.MSUN_SI)
    f_min = min(f_min, fisco)
    tchirp = LS.SimInspiralChirpTimeBound(f_min, m1_si, m2_si, s1z, s2z)
    s = LS.SimInspiralFinalBlackHoleSpinBound(s1z, s2z)
    tmerge = LS.SimInspiralMergeTimeBound(m1_si, m2_si) + LS.SimInspiralRingdownTimeBound(
        m1_si + m2_si, s
    )
    fstart = LS.SimInspiralChirpStartFrequencyBound(
        (1.0 + EXTRA_TIME_FRACTION) * tchirp, m1_si, m2_si
    )
    delta_t = 0.5 / f_max
    tshift = np.round(tmerge / delta_t) * delta_t
    return fstart, f_min, tshift


def condition(hp, hc, freqs, delta_f, fstart, f_min, tshift):
    k = jnp.arange(freqs.shape[0])
    k0 = jnp.round(fstart / delta_f)
    k1 = jnp.round(f_min / delta_f)
    w = jnp.where(
        k < k0, 0.0, jnp.where(k < k1, 0.5 - 0.5 * jnp.cos(jnp.pi * (k - k0) / (k1 - k0)), 1.0)
    )
    w = w.at[-1].set(0.0)  # Nyquist bin
    phasor = jnp.exp(2j * jnp.pi * k * delta_f * tshift)
    return hp * w * phasor, hc * w * phasor


def make_ripple_fn(freqs, f_ref):
    f_safe = jnp.where(freqs > 0, freqs, freqs[1])

    @jax.jit
    def fn(m1, m2, s1x, s1y, s1z, s2x, s2y, s2z, dist_mpc, iota, phase):
        hp, hc = generate_xphm(
            m1, m2, s1x, s1y, s1z, s2x, s2y, s2z, dist_mpc, iota, phase, f_safe, f_ref
        )
        return hp, hc

    return fn


def mismatch(a, b, w):
    ab = np.sum((a.conj() * b).real * w)
    aa = np.sum(np.abs(a) ** 2 * w)
    bb = np.sum(np.abs(b) ** 2 * w)
    return 1.0 - ab / np.sqrt(aa * bb), np.sum(np.abs(a - b) ** 2 * w) / aa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="compare_xphm_results.npz")
    args = ap.parse_args()

    domain = build_domain(DOMAIN)
    # NB: dingo's domain() returns float32. The MSA precession angles are
    # ill-conditioned in Mf, so float32 frequencies give radian-level angle
    # noise. Always build the grid in float64.
    freqs_np = np.arange(len(domain), dtype=np.float64) * domain.delta_f
    freqs = jnp.asarray(freqs_np)
    wfg = WaveformGenerator(
        approximant="IMRPhenomXPHM", domain=domain, f_ref=F_REF, spin_conversion_phase=0.0
    )
    prior = build_prior_with_defaults(PRIOR)
    np.random.seed(args.seed)
    samples = prior.sample(args.n)

    psd = PowerSpectralDensity.from_aligo()
    asd = psd.get_amplitude_spectral_density_array(freqs_np)
    w = np.where((freqs_np >= DOMAIN["f_min"]) & np.isfinite(asd) & (asd > 0), 1.0 / asd**2, 0.0)

    ripple_fn = make_ripple_fn(freqs, F_REF)
    d223 = lal_dict(prec_version=223, mband_off=True)
    ddef = lal_dict()

    res = {k: [] for k in ["mm223", "rel223", "mmdef", "reldef", "mm_lal", "rel_lal", "t_lal", "t_rip"]}
    for i in range(args.n):
        p = {k: float(v[i]) for k, v in samples.items()}
        p["f_ref"] = F_REF
        tup, _ = wfg._convert_parameters(p, None, return_target_function=True)
        m1_si, m2_si, s1x, s1y, s1z, s2x, s2y, s2z, r, iota, phase = tup[:11]
        delta_f, f_min, f_max, f_ref = tup[14:18]

        def lal_fd(d):
            t = list(tup)
            t[18] = d
            hp, hc = LS.SimInspiralFD(*t)
            n = len(freqs_np)
            return hp.data.data[:n], hc.data.data[:n]

        t0 = time.time()
        hp223, hc223 = lal_fd(d223)
        res["t_lal"].append(time.time() - t0)
        hpdef, hcdef = lal_fd(ddef)

        fstart, f_min_eff, tshift = simfd_conditioning(m1_si, m2_si, s1z, s2z, f_min, f_max, delta_f)
        t0 = time.time()
        hp, hc = ripple_fn(
            m1_si / lal.MSUN_SI, m2_si / lal.MSUN_SI, s1x, s1y, s1z, s2x, s2y, s2z,
            r / (1e6 * lal.PC_SI), iota, phase,
        )
        hp, hc = condition(hp, hc, freqs, delta_f, fstart, f_min_eff, tshift)
        hp, hc = np.asarray(hp), np.asarray(hc)
        res["t_rip"].append(time.time() - t0)

        for tag, (rp, rc) in (("223", (hp223, hc223)), ("def", (hpdef, hcdef))):
            mp, rlp = mismatch(rp, hp, w)
            mc, rlc = mismatch(rc, hc, w)
            res["mm" + tag].append(max(mp, mc))
            res["rel" + tag].append(max(rlp, rlc))
        # LAL 223 vs LAL default: the size of the PrecVersion/multibanding systematics
        mp, rlp = mismatch(hpdef, hp223, w)
        res["mm_lal"].append(mp)
        res["rel_lal"].append(rlp)

    out = {k: np.array(v) for k, v in res.items()}
    for k in samples:
        out["param_" + k] = np.asarray(samples[k])
    np.savez(args.out, **out)

    def q(x):
        return " ".join(f"{np.quantile(x, a):.2e}" for a in (0.5, 0.9, 0.99, 1.0))

    print("quantiles: 50% 90% 99% max")
    print("ripple vs LAL223(noMB) mismatch :", q(out["mm223"]))
    print("ripple vs LAL223(noMB) |dh|^2/h^2:", q(out["rel223"]))
    print("ripple vs LAL default mismatch  :", q(out["mmdef"]))
    print("ripple vs LAL default |dh|^2/h^2:", q(out["reldef"]))
    print("LAL223 vs LAL default mismatch  :", q(out["mm_lal"]))
    print(
        "dlogL at SNR 30 ~ 0.5*SNR^2*|dh|^2/h^2 (vs LAL223):",
        q(0.5 * 900 * out["rel223"]),
    )
    print("dlogL at SNR 30 (vs LAL default):", q(0.5 * 900 * out["reldef"]))
    print(f"time/sample LAL223 {np.median(out['t_lal'])*1e3:.1f} ms, ripple(1 GPU, unbatched, "
          f"excl. 1st) {np.median(out['t_rip'][1:])*1e3:.1f} ms")


if __name__ == "__main__":
    main()
