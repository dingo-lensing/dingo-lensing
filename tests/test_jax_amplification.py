"""JAX amplification factors must match the modwaveforms CPU models."""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from dingo_lensing import modwaveforms_amplification as mw  # noqa: E402
from dingo_lensing.jax_backend import amplification as jamp  # noqa: E402

F = np.arange(0, 8193, dtype=np.float64) * 0.125

CASES = {
    "one_image_BBH": [{"Delta_phase": 0.3}, {"Delta_phase": np.pi / 2}],
    "two_images_BBH": [
        {"lensing_delta_t": 0.013, "mu_rel": 0.4, "Delta_phase": np.pi / 2},
        {"lensing_delta_t": 0.09, "mu_rel": 0.97, "Delta_phase": 0.0},
    ],
    "fold_caustic": [{"lensing_delta_t": 0.02, "positive_phase": 1.0},
                     {"lensing_delta_t": 0.002, "positive_phase": -1.0}],
    "cusp_caustic": [{"Delta_t_10": 0.01, "Delta_t_20": 0.03, "mu_rel": 0.3, "positive_phase": 1.0}],
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_geometric_models_match_cpu(name):
    cpu_model = mw.get_model(name)
    fn = jamp.get_amplification_function("modwaveforms", name, cpu_model)
    cases = CASES[name]
    batch = {k: jnp.asarray([c[k] for c in cases]) for k in cases[0]}
    got = np.asarray(fn(jnp.asarray(F), batch))
    for i, c in enumerate(cases):
        want = cpu_model.compute(F, dict(c))
        np.testing.assert_allclose(got[i], want, rtol=1e-12, atol=1e-12)


def test_resolve_uses_cpu_model_defaults():
    cpu_model = mw.get_model("two_images_BBH")
    rows = [{"lensing_delta_t": 0.01, "mu_rel": 0.5, "chirp_mass": 30.0},
            {"chirp_mass": 31.0}]
    rows, lens = jamp.resolve_lensing_parameters(
        rows, cpu_model, {"lensing_delta_t": 0.05, "mu_rel": 0.2}
    )
    np.testing.assert_allclose(lens["lensing_delta_t"], [0.01, 0.05])
    np.testing.assert_allclose(lens["mu_rel"], [0.5, 0.2])
    np.testing.assert_allclose(lens["Delta_phase"], [np.pi / 2, np.pi / 2])
    assert all("lensing_delta_t" not in r and "mu_rel" not in r for r in rows)


def test_unsupported_lens_code_raises():
    with pytest.raises(NotImplementedError):
        jamp.get_amplification_function("gwlens", "gwlens_sis", None)
