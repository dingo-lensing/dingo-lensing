"""Unit tests for dingo_lensing.gwlens_amplification."""

import mpmath
import numpy as np
import pytest

from dingo_lensing import gwlens_amplification as ga
from dingo_lensing.gwlens_amplification import (
    SUPPORTED_GWLENS_MODELS,
    TSUN,
    GWLENSmodels,
    get_model,
)

FREQUENCIES = np.linspace(20.0, 1024.0, 40)

SHAPE_VALUES = {
    "gwlens_point": {},
    "gwlens_sis": {},
    "gwlens_cis": {"rc": 0.1},
    "gwlens_nfw": {"k": 1.0},
}


def build_unit_sis(scale=1.0):
    """Build an SIS lens; used to test ``gwlens_custom``."""
    return ga.solver1d.sis(scale)


def point_mass_modulus(w, y):
    """Return |F| of a point-mass lens from the exact wave-optics formula."""
    value = (
        mpmath.exp(mpmath.pi * w / 4)
        * mpmath.gamma(1 - 0.5j * w)
        * mpmath.hyp1f1(0.5j * w, 1, 0.5j * w * y**2)
    )
    return abs(complex(value))


def test_supported_models_listed():
    assert set(SUPPORTED_GWLENS_MODELS) == set(SHAPE_VALUES) | {
        "gwlens_custom"
    }


@pytest.mark.parametrize("name", sorted(SHAPE_VALUES))
def test_parameter_names(name):
    model = get_model(name)
    expected = {"ML", "y", *SHAPE_VALUES[name]}
    assert set(model.PARAMETER_NAMES) == expected
    assert all(k == v for k, v in model.PARAMETER_NAMES.items())


@pytest.mark.parametrize("name", sorted(SHAPE_VALUES))
def test_compute_returns_finite_complex_array(name):
    model = get_model(name)
    resolved = {"ML": 100.0, "y": 0.5, **SHAPE_VALUES[name]}
    F = model.compute(FREQUENCIES, resolved)
    assert F.shape == FREQUENCIES.shape
    assert np.iscomplexobj(F)
    assert np.all(np.isfinite(F))


def test_point_mass_matches_analytic_modulus():
    y, mass = 0.5, 100.0
    F = get_model("gwlens_point").compute(FREQUENCIES, {"ML": mass, "y": y})
    w = 8 * np.pi * TSUN * mass * FREQUENCIES
    expected = np.array([point_mass_modulus(x, y) for x in w])
    np.testing.assert_allclose(np.abs(F), expected, rtol=1e-6)


def test_low_mass_limit_is_unlensed():
    # For w << 1 the wave is barely diffracted and F -> 1.
    F = get_model("gwlens_point").compute(FREQUENCIES, {"ML": 1e-3, "y": 1.0})
    np.testing.assert_allclose(np.abs(F), 1.0, atol=1e-2)


def test_compute_is_conjugate_of_gwlens():
    model = get_model("gwlens_sis")
    resolved = {"ML": 50.0, "y": 0.3}
    w = 8 * np.pi * TSUN * resolved["ML"] * FREQUENCIES
    raw = ga.solver1d.amplification(
        w, resolved["y"], ga.solver1d.sis(1.0), **model.solver_kw
    )
    np.testing.assert_allclose(
        model.compute(FREQUENCIES, resolved), np.conj(raw)
    )


def test_negative_y_is_treated_as_its_absolute_value():
    model = get_model("gwlens_point")
    F_pos = model.compute(FREQUENCIES, {"ML": 100.0, "y": 0.5})
    F_neg = model.compute(FREQUENCIES, {"ML": 100.0, "y": -0.5})
    np.testing.assert_allclose(F_pos, F_neg)


def test_resolve_pops_from_sample_and_uses_defaults():
    model = get_model("gwlens_cis")
    parameters = {"ML": 30, "y": 0.2, "chirp_mass": 25.0}
    resolved = model.resolve(parameters, {"rc": 0.05, "y": 9.0})
    assert resolved == {"ML": 30.0, "y": 0.2, "rc": 0.05}
    assert all(isinstance(v, float) for v in resolved.values())
    # Lens parameters are consumed; other parameters are left alone.
    assert parameters == {"chirp_mass": 25.0}


def test_resolve_missing_parameter_raises():
    model = get_model("gwlens_nfw")
    with pytest.raises(ValueError, match="'k'"):
        model.resolve({"ML": 30.0, "y": 0.2}, {})


def test_invalid_accuracy_raises():
    with pytest.raises(ValueError, match="accuracy"):
        get_model("gwlens_sis", accuracy="medium")


def test_accuracy_settings():
    pe = get_model("gwlens_sis", accuracy="pe")
    high = get_model("gwlens_sis", accuracy="high")
    assert pe.solver_kw["interp_tol"] == 1e-6
    assert high.solver_kw["interp_tol"] == 1e-10
    for key, value in ga.solver1d.PE_SETTINGS.items():
        assert pe.solver_kw[key] == value
        assert key not in high.solver_kw


@pytest.mark.parametrize("origin", [None, "none", "None"])
def test_time_origin_can_be_disabled(origin):
    model = get_model("gwlens_sis", time_origin=origin)
    assert model.solver_kw["time_origin"] is None


def test_settings_are_forwarded():
    model = get_model("gwlens_sis", f_min=10, f_max=2048)
    assert model.f_min == 10.0
    assert model.f_max == 2048.0
    assert model.solver_kw["time_origin"] == "first_image"


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unsupported GWLENS model"):
        get_model("gwlens_does_not_exist")


def test_custom_model_requires_lens_function():
    with pytest.raises(ValueError, match="lens_function"):
        get_model("gwlens_custom")


def test_custom_model_infers_shape_parameters():
    model = get_model(
        "gwlens_custom", lens_function=f"{__name__}.build_unit_sis"
    )
    assert isinstance(model, GWLENSmodels)
    assert model.shape == ("scale",)
    assert set(model.PARAMETER_NAMES) == {"ML", "y", "scale"}

    # With scale = 1 the custom lens is the built-in SIS.
    resolved = {"ML": 50.0, "y": 0.3}
    expected = get_model("gwlens_sis").compute(FREQUENCIES, resolved)
    F = model.compute(FREQUENCIES, {**resolved, "scale": 1.0})
    np.testing.assert_allclose(F, expected)


def test_custom_model_explicit_shape_parameters():
    model = get_model(
        "gwlens_custom",
        lens_function=f"{__name__}.build_unit_sis",
        shape_parameters=[],
        accuracy="high",
    )
    assert model.shape == ()
    assert model.solver_kw["interp_tol"] == 1e-10


