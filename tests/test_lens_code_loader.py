"""Tests for dingo_lensing.lens_code_loader."""

import sys

import pytest

from dingo_lensing import lens_code_loader


@pytest.fixture
def without_gravelamps(monkeypatch):
    """Make `import gravelamps` fail, and reset the loader's import cache.

    Setting a ``sys.modules`` entry to ``None`` makes any import of that name
    raise ImportError, which mimics an environment where the optional
    Gravelamps dependency is not installed.
    """
    monkeypatch.setitem(sys.modules, "gravelamps", None)
    monkeypatch.delitem(
        sys.modules, "dingo_lensing.gravelamps_amplification", raising=False
    )
    lens_code_loader._import_lens_code_module.cache_clear()
    yield
    lens_code_loader._import_lens_code_module.cache_clear()


def test_missing_gravelamps_error_explains_how_to_install(without_gravelamps):
    with pytest.raises(ImportError) as excinfo:
        lens_code_loader._import_lens_code_module("gravelamps")

    message = str(excinfo.value)
    assert "Could not load lens model code 'gravelamps'" in message
    assert "conda install -c conda-forge gravelamps" in message
    assert 'pip install -e ".[gravelamps]"' in message
    assert isinstance(excinfo.value.__cause__, ImportError)


def test_unknown_lens_code_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported lens model code 'nope'"):
        lens_code_loader._import_lens_code_module("nope")
