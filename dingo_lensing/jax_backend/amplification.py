"""JAX amplification factors, mirroring dingo_lensing.modwaveforms_amplification.

Each function takes the frequency array ``f`` (shape (N,)) and per-sample
lensing parameters as arrays of shape (B,), and returns F(f) of shape (B, N).
Parameter resolution (sample values vs lens_model_defaults vs built-in
defaults) is *not* redone here: the CPU model's own ``resolve()`` is used, see
``resolve_lensing_parameters``.
"""
from typing import Callable, Dict, List, Tuple

import jax.numpy as jnp
import numpy as np


def _col(x):
    return jnp.asarray(x)[:, None]


def one_image_BBH(f, p):
    return jnp.conj(jnp.exp(-1j * jnp.sign(f)[None, :] * _col(p["Delta_phase"])))


def two_images_BBH(f, p):
    F = 1.0 + jnp.sqrt(_col(p["mu_rel"])) * jnp.exp(
        1j
        * (
            2 * jnp.pi * f[None, :] * _col(p["lensing_delta_t"])
            - jnp.sign(f)[None, :] * _col(p["Delta_phase"])
        )
    )
    return jnp.conj(F)


def fold_caustic(f, p):
    pp = _col(p["positive_phase"])
    F = pp * (
        1.0
        + jnp.exp(
            1j
            * (
                2 * jnp.pi * f[None, :] * _col(p["lensing_delta_t"])
                - pp * jnp.sign(f)[None, :] * jnp.pi / 2
            )
        )
    )
    return jnp.conj(F)


def cusp_caustic(f, p):
    pp = _col(p["positive_phase"])
    mu = jnp.abs(_col(p["mu_rel"]))
    sgn = jnp.sign(f)[None, :]
    F = pp * (
        1.0
        + jnp.sqrt(mu)
        * jnp.exp(1j * (2 * jnp.pi * f[None, :] * _col(p["Delta_t_10"]) - pp * sgn * jnp.pi / 2))
        + jnp.sqrt(1 - mu)
        * jnp.exp(1j * (2 * jnp.pi * f[None, :] * _col(p["Delta_t_20"]) - pp * sgn * jnp.pi / 2))
    )
    return jnp.conj(F)


_GEOMETRIC = {
    "one_image_BBH": one_image_BBH,
    "two_images_BBH": two_images_BBH,
    "fold_caustic": fold_caustic,
    "cusp_caustic": cusp_caustic,
}


def get_amplification_function(
    lens_model_code: str, amplification_factor_function: str, cpu_model
) -> Callable:
    """Return ``fn(f, params_dict_of_arrays) -> (B, N)`` for the active lens model."""
    if lens_model_code != "modwaveforms":
        raise NotImplementedError(
            f"JAX backend supports lens_model_code 'modwaveforms' only, got "
            f"'{lens_model_code}'. Use the CPU path for this lens model."
        )
    if amplification_factor_function in _GEOMETRIC:
        return _GEOMETRIC[amplification_factor_function]
    if amplification_factor_function == "pointlens":
        from .pointlens import PointLensTable

        table = getattr(cpu_model, "jax_table", None)
        if table is None:
            table = PointLensTable.default()
        return table.amplification
    raise NotImplementedError(
        f"Amplification function '{amplification_factor_function}' has no JAX "
        f"implementation."
    )


def resolve_lensing_parameters(
    rows: List[Dict[str, float]], cpu_model, lens_model_defaults: Dict[str, float]
) -> Tuple[List[Dict[str, float]], Dict[str, np.ndarray]]:
    """Run the CPU model's ``resolve()`` on each sample row.

    ``resolve()`` pops the lensing parameters out of each row (so they never
    reach the waveform), exactly as on the CPU path. Returns the stripped rows
    and the resolved lensing parameters stacked into arrays.
    """
    resolved = [cpu_model.resolve(row, lens_model_defaults) for row in rows]
    keys = resolved[0].keys() if resolved else []
    stacked = {k: np.array([r[k] for r in resolved], dtype=float) for k in keys}
    return rows, stacked
