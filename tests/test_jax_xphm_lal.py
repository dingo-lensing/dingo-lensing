"""JAX IMRPhenomXPHM (LAL setup + JAX evaluation) vs dingo's LAL waveform generator.

Needs jax and a working build of the LAL shim (gcc; network on the very first
build to fetch LAL headers). Skipped otherwise.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")


@pytest.fixture(scope="module")
def setup():
    import dingo_lensing.jax_backend  # noqa: F401  (x64, XLA flags)
    from dingo_lensing.jax_backend.lalxphm import build

    try:
        build.build(verbose=False)
    except Exception as e:  # no compiler / no network on first build
        pytest.skip(f"cannot build LAL shim: {e}")
    import bilby
    from dingo.gw.domains import build_domain
    from dingo.gw.prior import build_prior_with_defaults
    from dingo.gw.waveform_generator import WaveformGenerator

    from dingo_lensing.jax_backend.waveform import HybridXPHM, reference_lal_params

    domain = build_domain({"type": "FrequencyDomain", "f_min": 20.0, "f_max": 1024.0, "delta_f": 0.125})
    wfg = WaveformGenerator(approximant="IMRPhenomXPHM", domain=domain, f_ref=20.0, spin_conversion_phase=0.0)
    wfg.lal_params = reference_lal_params()
    prior = build_prior_with_defaults(
        {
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
    )
    bilby.core.utils.random.seed(11)
    s = prior.sample(8)
    rows = [{k: float(v[i]) for k, v in s.items()} for i in range(8)]
    return wfg, HybridXPHM(wfg), rows


def test_polarizations_match_lal(setup):
    import jax.numpy as jnp

    wfg, hyb, rows = setup
    inp = hyb.prepare(rows)
    assert not inp.pop("bad").any()
    hp, hc = map(np.asarray, hyb(jax.tree_util.tree_map(jnp.asarray, inp)))
    errs = []
    for i, r in enumerate(rows):
        ref = wfg.generate_hplus_hcross(dict(r))
        num = np.sum(np.abs(hp[i] - ref["h_plus"]) ** 2) + np.sum(np.abs(hc[i] - ref["h_cross"]) ** 2)
        den = np.sum(np.abs(ref["h_plus"]) ** 2) + np.sum(np.abs(ref["h_cross"]) ** 2)
        errs.append(np.sqrt(num / den))
    errs = np.array(errs)
    # Machine precision except where LAL's MSA angles are numerically chaotic
    # (there LAL itself moves by more under a 1-ulp input change).
    assert np.median(errs) < 1e-12, errs
    assert errs.max() < 1e-6, errs


def test_reference_lal_params_required(setup):
    from dingo_lensing.jax_backend.waveform import check_lal_params

    with pytest.raises(NotImplementedError):
        check_lal_params(None)
