"""Throughput: JAX engine (1 GPU) vs dingo-lensing CPU likelihood (per core).

Usage: CUDA_VISIBLE_DEVICES=2 python bench_engine.py --n 2048 --batch 256
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import check_likelihood as CL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n_phase", type=int, default=128)
    ap.add_argument("--n_cpu", type=int, default=64)
    args = ap.parse_args()
    from bilby.core.utils import random as bilby_random

    from dingo_lensing.jax_backend import JaxLikelihoodEngine

    lk, inj, prior = CL.make_event("two_images_BBH", 11)
    bilby_random.seed(12)
    theta = pd.DataFrame(prior.sample(args.n))[list(inj.keys())]
    eng = JaxLikelihoodEngine(lk, batch_size=args.batch, verbose=False)

    eng.log_likelihood_multi(theta.iloc[: args.batch])  # compile / load cache
    t0 = time.time()
    inputs = eng._prepare(theta)
    t_prep = time.time() - t0
    t0 = time.time()
    eng.log_likelihood_multi(theta)
    t_jax = time.time() - t0
    t0 = time.time()
    for r in theta.iloc[: args.n_cpu].to_dict(orient="records"):
        lk.log_likelihood(r)
    t_cpu = (time.time() - t0) / args.n_cpu
    print(f"logL: JAX {t_jax / args.n * 1e3:.3f} ms/sample (of which CPU prep "
          f"{t_prep / args.n * 1e3:.3f}); CPU {t_cpu * 1e3:.2f} ms/sample/core "
          f"=> 1 GPU ~ {t_cpu / (t_jax / args.n):.1f} CPU cores")

    phases = np.linspace(0, 2 * np.pi, 51)
    sub = theta.iloc[: args.n_phase]
    eng.log_likelihood_phase_grid_multi(sub.iloc[: eng.phase_grid_batch_size], phases)
    t0 = time.time()
    eng.log_likelihood_phase_grid_multi(sub, phases)
    t_jax = (time.time() - t0) / len(sub)
    t0 = time.time()
    for r in sub.iloc[:16].to_dict(orient="records"):
        lk.log_likelihood_phase_grid({**r, "phase": 0.0}, phases)
    t_cpu = (time.time() - t0) / 16
    print(f"phase grid: JAX {t_jax * 1e3:.2f} ms/sample (batch {eng.phase_grid_batch_size}); "
          f"CPU {t_cpu * 1e3:.2f} ms/sample/core => 1 GPU ~ {t_cpu / t_jax:.1f} CPU cores")


if __name__ == "__main__":
    main()
