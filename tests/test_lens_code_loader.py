"""Unit tests for dingo_lensing.lens_code_loader."""

import pytest

from dingo_lensing.gwlens_amplification import GWLENSmodels
from dingo_lensing.lens_code_loader import (
    _LENS_CODE_MODULES,
    load_amplification_model,
)


def test_gwlens_is_registered():
    assert (
        _LENS_CODE_MODULES["gwlens"] == "dingo_lensing.gwlens_amplification"
    )


@pytest.mark.parametrize(
    "function", ["gwlens_point", "gwlens_sis", "gwlens_cis", "gwlens_nfw"]
)
def test_load_gwlens_model(function):
    model = load_amplification_model("gwlens", function)
    assert isinstance(model, GWLENSmodels)
    assert isinstance(model.PARAMETER_NAMES, dict)


def test_lens_model_settings_are_forwarded():
    model = load_amplification_model(
        "gwlens", "gwlens_sis", {"accuracy": "high", "f_max": 512}
    )
    assert model.solver_kw["interp_tol"] == 1e-10
    assert model.f_max == 512.0


def test_models_are_not_shared():
    first = load_amplification_model("gwlens", "gwlens_sis")
    second = load_amplification_model("gwlens", "gwlens_sis")
    assert first is not second


def test_unknown_lens_code_raises():
    with pytest.raises(ValueError, match="gwlens"):
        load_amplification_model("not_a_lens_code", "anything")


def test_unknown_gwlens_function_raises():
    with pytest.raises(ValueError, match="Unsupported GWLENS model"):
        load_amplification_model("gwlens", "gwlens_unknown")


