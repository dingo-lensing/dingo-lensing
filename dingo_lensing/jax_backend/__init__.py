"""JAX (GPU) backend for dingo-lensing likelihood evaluations.

Importing this subpackage enables 64-bit floats in JAX, which GW phases need.
The CPU code path of dingo-lensing never imports it, so JAX stays an optional
dependency (``pip install dingo_lensing[jax]``).

Currently supported:
  * approximant IMRPhenomXPHM, PrecVersion 222/223 without multibanding. The
    per-sample setup runs inside the installed LALSimulation (lalxphm shim) and
    the per-frequency evaluation is a line-by-line JAX port, so waveforms agree
    with LAL to machine precision; SimInspiralFD's conditioning and dingo's
    post-processing are reproduced as well;
  * UniformFrequencyDomain;
  * modwaveforms lens models (amplification factor computed by the CPU model);
  * plain likelihood and the likelihood on a phase grid (synthetic phase).

XLA on x86 CPUs contracts a*b+c into fused multiply-adds, which rounds
differently from LAL's C code. Unless XLA_FLAGS already sets it, this module
caps the CPU instruction set at AVX (no FMA) before JAX starts its backend.
XLA on CUDA GPUs does not contract.
"""

import os

if "xla_cpu_max_isa" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_cpu_max_isa=AVX").strip()

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
# Compiling the XPHM kernels takes minutes; cache compiled kernels across runs.
# Override with DINGO_LENSING_JAX_CACHE (set to "" to disable).
_cache = os.environ.get("DINGO_LENSING_JAX_CACHE", os.path.expanduser("~/.cache/dingo_lensing_jax"))
if _cache:
    jax.config.update("jax_compilation_cache_dir", _cache)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

from .likelihood import JaxLikelihoodEngine  # noqa: E402

__all__ = ["JaxLikelihoodEngine"]
