"""Parity check: JAX likelihood engine vs dingo-lensing CPU likelihood.

Builds a lensed (modwaveforms two_images_BBH or pointlens) IMRPhenomXPHM
injection in H1+L1 with the aLIGO design ASD, then compares, at points near
the injection and at broad prior draws:
  * log_likelihood        (CPU: StationaryGaussianLensedGWLikelihood.log_likelihood)
  * log_likelihood_phase_grid (synthetic phase)

Both sides use the reference waveform model of the JAX backend: IMRPhenomXPHM
with PrecVersion 223 and multibanding off (``reference_lal_params``).

Usage:
  CUDA_VISIBLE_DEVICES=2 python check_likelihood.py --n 200 --model two_images_BBH
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from bilby.gw.detector import PowerSpectralDensity  # noqa: E402
from dingo.gw.domains import build_domain  # noqa: E402
from dingo.gw.likelihood import StationaryGaussianGWLikelihood  # noqa: E402
from dingo.gw.prior import build_prior_with_defaults  # noqa: E402

from dingo_lensing.likelihood import StationaryGaussianLensedGWLikelihood  # noqa: E402

T_REF = 1384782888.63
DOMAIN = {"type": "FrequencyDomain", "f_min": 20.0, "f_max": 1024.0, "delta_f": 0.125}
PRIOR = {
    "mass_1": "bilby.core.prior.Constraint(minimum=5.0, maximum=150.0)",
    "mass_2": "bilby.core.prior.Constraint(minimum=5.0, maximum=150.0)",
    "chirp_mass": "bilby.gw.prior.UniformInComponentsChirpMass(minimum=10.0, maximum=100.0)",
    "mass_ratio": "bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.125, maximum=1.0)",
    "phase": "default", "a_1": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.99)",
    "a_2": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.99)",
    "tilt_1": "default", "tilt_2": "default", "phi_12": "default", "phi_jl": "default",
    "theta_jn": "default", "ra": "bilby.core.prior.Uniform(minimum=0.0, maximum=6.283185307179586, boundary=\"periodic\")",
    "dec": "bilby.core.prior.Cosine(minimum=-1.5707963267948966, maximum=1.5707963267948966)",
    "psi": "bilby.core.prior.Uniform(minimum=0.0, maximum=3.141592653589793, boundary=\"periodic\")",
    "geocent_time": "bilby.core.prior.Uniform(minimum=-0.1, maximum=0.1)",
    "luminosity_distance": "bilby.core.prior.Uniform(minimum=500.0, maximum=3000.0)",
}
LENS_PRIOR = {
    "two_images_BBH": {
        "lensing_delta_t": "bilby.core.prior.Uniform(minimum=0.0, maximum=0.1)",
        "mu_rel": "bilby.core.prior.Uniform(minimum=0.0, maximum=1.0)",
    },
    "pointlens": {
        "ML": "bilby.core.prior.Uniform(minimum=10.0, maximum=1000.0)",
        "y": "bilby.core.prior.Uniform(minimum=0.1, maximum=3.0)",
    },
}


def build_likelihood(model, event_data):
    domain = build_domain(DOMAIN)
    wfg_kwargs = {"approximant": "IMRPhenomXPHM", "f_ref": 20.0, "spin_conversion_phase": 0.0}
    lk = StationaryGaussianGWLikelihood(
        wfg_kwargs=wfg_kwargs, wfg_domain=domain, data_domain=domain,
        event_data=event_data, t_ref=T_REF,
    )
    lk.__class__ = StationaryGaussianLensedGWLikelihood
    lk.reset_waveform_generator(
        {**wfg_kwargs, "lens_model_code": "modwaveforms", "amplification_factor_function": model}
    )
    from dingo_lensing.jax_backend.waveform import reference_lal_params

    lk.waveform_generator.lal_params = reference_lal_params()
    return lk


def make_event(model, seed):
    domain = build_domain(DOMAIN)
    f = np.arange(len(domain)) * domain.delta_f
    asd = PowerSpectralDensity.from_aligo().get_amplitude_spectral_density_array(f)
    asd = np.where((f >= DOMAIN["f_min"]) & np.isfinite(asd) & (asd > 0), asd, 1.0)
    asds = {"H1": asd, "L1": asd}
    zeros = {k: np.zeros(len(domain), dtype=complex) for k in asds}
    lk0 = build_likelihood(model, {"waveform": zeros, "asds": asds})
    prior = build_prior_with_defaults({**PRIOR, **LENS_PRIOR[model]})
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    from bilby.core.utils import random as bilby_random
    bilby_random.seed(seed)
    inj = {k: float(v) for k, v in prior.sample().items()}
    inj["luminosity_distance"] = 1500.0
    lk0.whiten = False
    sig = lk0.signal(dict(inj))["waveform"]
    noise_std = domain.noise_std
    data = {
        k: sig[k] + asds[k] * noise_std * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) / np.sqrt(2)
        for k in asds
    }
    for k in data:
        data[k][: domain.min_idx] = 0.0
    lk = build_likelihood(model, {"waveform": data, "asds": asds})
    return lk, inj, prior


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model", default="two_images_BBH")
    ap.add_argument("--n_phase_samples", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from dingo_lensing.jax_backend import JaxLikelihoodEngine

    lk, inj, prior = make_event(args.model, args.seed)
    print(f"injection SNR-ish: logL(inj) - logZn = {lk.log_likelihood(dict(inj)) - lk.log_Zn:.1f}")

    # Half the points near the injection (meaningful logL), half broad prior draws.
    rng = np.random.default_rng(args.seed + 1)
    n_near = args.n // 2
    near = pd.DataFrame([inj] * n_near)
    for k, s in (("chirp_mass", 0.02), ("mass_ratio", 0.01), ("a_1", 0.02), ("a_2", 0.02),
                 ("theta_jn", 0.02), ("phase", 0.1), ("psi", 0.02), ("geocent_time", 2e-4),
                 ("luminosity_distance", 20.0), ("ra", 0.005), ("dec", 0.005)):
        near[k] = near[k] + s * rng.normal(size=n_near)
    for k in LENS_PRIOR[args.model]:
        near[k] = near[k] * (1 + 0.01 * rng.normal(size=n_near))
    near["mass_ratio"] = near["mass_ratio"].clip(0.126, 1.0)
    near[["a_1", "a_2"]] = near[["a_1", "a_2"]].clip(0.0, 0.98)
    np.random.seed(args.seed + 2)
    from bilby.core.utils import random as bilby_random
    bilby_random.seed(args.seed + 2)
    broad = pd.DataFrame(prior.sample(args.n - n_near))
    theta = pd.concat([near, broad], ignore_index=True)[list(inj.keys())]

    engine = JaxLikelihoodEngine(lk, batch_size=args.batch_size)
    engine.log_likelihood_multi(theta.iloc[: args.batch_size])  # compile
    t0 = time.time()
    lj = engine.log_likelihood_multi(theta)
    t_jax = time.time() - t0
    t0 = time.time()
    lc = np.array([lk.log_likelihood(r) for r in theta.to_dict(orient="records")])
    t_cpu = time.time() - t0
    d = np.abs(lj - lc)
    rel = d / np.abs(lc - lk.log_Zn)

    def q(x):
        return "median %.1e, 90%% %.1e, 99%% %.1e, max %.1e" % tuple(np.quantile(x, [0.5, 0.9, 0.99, 1.0]))

    print(f"logL |JAX - CPU| near injection: {q(d[:n_near])}")
    print(f"logL |JAX - CPU| prior draws   : {q(d[n_near:])}")
    print(f"relative to |logL - logZn|     : {q(rel)}; fraction |d| < 1e-8: {np.mean(d < 1e-8):.3f}")
    print(f"logL - logZn near injection: {np.min(lc[:n_near]-lk.log_Zn):.0f}..{np.max(lc[:n_near]-lk.log_Zn):.0f}")
    print(f"timing: jax {t_jax/len(theta)*1e3:.2f} ms/sample (incl. host prep), cpu {t_cpu/len(theta)*1e3:.2f} ms/sample/core")
    np.savez(f"parity_{args.model}_{args.seed}.npz", lj=lj, lc=lc, theta=theta.to_numpy(), cols=list(theta.columns))

    phases = np.linspace(0, 2 * np.pi, 51)
    sub = theta.iloc[: args.n_phase_samples]
    pj = engine.log_likelihood_phase_grid_multi(sub, phases)
    ks = [0, 7, 20, 33]
    direct = {k: np.array([lk.log_likelihood({**r, "phase": phases[k]}) for r in sub.to_dict(orient="records")])
              for k in ks}
    dg = np.concatenate([np.abs(pj[:, k] - direct[k]) for k in ks])
    print(f"phase grid: |JAX grid - CPU direct| at {len(ks)} phases: {q(dg)}")
    pc = np.array([lk.log_likelihood_phase_grid({**r, "phase": 0.0}, phases) for r in sub.to_dict(orient="records")])
    dgc = np.concatenate([np.abs(pc[:, k] - direct[k]) for k in ks])
    print(f"   for reference, dingo CPU grid vs CPU direct: {q(dgc)}")
    th = sub.copy()
    th["phase"] = phases[7]
    dd = np.abs(engine.log_likelihood_multi(th) - pj[:, 7])
    print(f"JAX self-consistency (grid vs direct): max {dd.max():.1e}")


if __name__ == "__main__":
    main()
