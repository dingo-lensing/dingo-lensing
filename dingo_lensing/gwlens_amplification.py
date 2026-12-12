"""
Amplification factors from the GWLENS package for axisymmetric lenses.

This module exposes the ``get_model`` entry point expected by
:mod:`dingo_lensing.lens_code_loader` for ``lens_model_code: gwlens``.
The built-in lens models are a point mass (``gwlens_point``), a singular
isothermal sphere (``gwlens_sis``), a cored isothermal sphere
(``gwlens_cis``) and an NFW profile (``gwlens_nfw``).  Any other
axisymmetric GWLENS lens can be used through ``gwlens_custom``.
"""

import importlib
import inspect
import math
from typing import Dict

import numpy as np
from gwlens import solver1d

# G * M_sun / c**3 in seconds.
TSUN = 4.925490947641267e-06


def _point():
    """Build a GWLENS point-mass lens.

    Returns
    -------
    object
        GWLENS lens object for a point mass of unit mass.
    """
    return solver1d.point_mass(1.0)


def _sis():
    """Build a GWLENS singular isothermal sphere lens.

    Returns
    -------
    object
        GWLENS lens object for an SIS with unit normalisation.
    """
    return solver1d.sis(1.0)


def _cis(rc):
    """Build a GWLENS cored isothermal sphere lens.

    Parameters
    ----------
    rc : float
        Core radius in units of the Einstein radius.

    Returns
    -------
    object
        GWLENS lens object for a CIS with unit normalisation.
    """
    return solver1d.cis(1.0, rc)


def _nfw(k):
    """Build a GWLENS Navarro-Frenk-White lens.

    Parameters
    ----------
    k : float
        NFW convergence parameter passed to ``solver1d.nfw``.

    Returns
    -------
    object
        GWLENS lens object for an NFW profile.
    """
    return solver1d.nfw(k=k)


# Model name -> (lens builder, names of its shape parameters).
_LENSES = {
    "gwlens_point": (_point, ()),
    "gwlens_sis": (_sis, ()),
    "gwlens_cis": (_cis, ("rc",)),
    "gwlens_nfw": (_nfw, ("k",)),
}
SUPPORTED_GWLENS_MODELS = tuple(_LENSES) + ("gwlens_custom",)


class GWLENSmodels:
    """Amplification factor F(f) of an axisymmetric GWLENS lens.

    Each instance evaluates the amplification factor for one sample at a
    time, following the ``resolve``/``compute`` interface described in
    :mod:`dingo_lensing.lens_code_loader`.

    Parameters
    ----------
    build : callable
        Function returning a GWLENS lens object.  It is called with the
        values of ``shape_parameters``, in order.
    shape_parameters : sequence of str, optional
        Names of the lens-shape parameters read from each sample (or from
        ``lens_model_defaults``) in addition to ``ML`` and ``y``.
    f_min : float, optional
        Minimum frequency in Hz.  Default is 20.
    f_max : float, optional
        Maximum frequency in Hz.  Default is 1024.
    time_origin : str or None, optional
        Time origin passed to the GWLENS solver.  ``None`` or the string
        ``"none"`` disables it.  Default is ``"first_image"``.
    accuracy : {"pe", "high"}, optional
        ``"pe"`` uses the lighter GWLENS parameter-estimation settings;
        ``"high"`` uses a tighter interpolation tolerance.  Default is
        ``"pe"``.

    Attributes
    ----------
    PARAMETER_NAMES : dict of str to str
        Maps every internal parameter name to the DINGO-Lensing standard
        parameter name read from a sample.  ``ML`` is the redshifted lens
        mass in solar masses and ``y`` the source position in units of
        the Einstein radius.

    Raises
    ------
    ValueError
        If ``accuracy`` is not ``"pe"`` or ``"high"``.
    """

    def __init__(
        self,
        build,
        shape_parameters=(),
        f_min=20.0,
        f_max=1024.0,
        time_origin="first_image",
        accuracy="pe",
    ):
        if accuracy not in ("pe", "high"):
            raise ValueError("accuracy must be 'pe' or 'high'")
        self.build = build
        self.shape = tuple(shape_parameters)
        self.PARAMETER_NAMES = {n: n for n in ("ML", "y") + self.shape}
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        if time_origin in (None, "none", "None"):
            time_origin = None
        else:
            time_origin = str(time_origin)
        self.solver_kw = dict(
            time_origin=time_origin,
            n_workers=1,
            interpolate="auto",
            interp_tol=1e-6 if accuracy == "pe" else 1e-10,
        )
        if accuracy == "pe":
            self.solver_kw.update(solver1d.PE_SETTINGS)

    def resolve(
        self,
        parameters: Dict[str, float],
        lens_model_defaults: Dict[str, float],
    ) -> Dict[str, float]:
        """Take the lens parameters out of a sample.

        Parameters
        ----------
        parameters : dict of str to float
            Sample parameters.  The lens parameters are removed from it.
        lens_model_defaults : dict of str to float
            Values used for parameters missing from ``parameters``.

        Returns
        -------
        dict of str to float
            The resolved lens parameters, keyed by internal name.

        Raises
        ------
        ValueError
            If a parameter is in neither ``parameters`` nor
            ``lens_model_defaults``.
        """
        out = {}
        for internal, standard in self.PARAMETER_NAMES.items():
            value = parameters.pop(standard, None)
            if value is None:
                value = lens_model_defaults.get(standard)
            if value is None:
                raise ValueError(
                    f"GWLENS: no '{standard}' in the sample or in "
                    "lens_model_defaults"
                )
            out[internal] = float(value)
        return out

    def compute(
        self, frequency_array: np.ndarray, resolved: Dict[str, float]
    ) -> np.ndarray:
        """Evaluate the amplification factor on a frequency grid.

        Parameters
        ----------
        frequency_array : numpy.ndarray
            Frequencies in Hz.
        resolved : dict of str to float
            Lens parameters as returned by :meth:`resolve`.

        Returns
        -------
        numpy.ndarray
            Complex amplification factor at each frequency.  It is the
            complex conjugate of the GWLENS result, to match the Fourier
            sign convention used by DINGO-Lensing.
        """
        # Dimensionless frequency w = 8 pi G M_Lz f / c**3.
        w = 8 * math.pi * TSUN * resolved["ML"] * frequency_array
        lens = self.build(*(resolved[p] for p in self.shape))
        F = solver1d.amplification(
            w, abs(resolved["y"]), lens, **self.solver_kw
        )
        return np.conj(F)


def get_model(amplification_factor_function: str, **lens_model_settings):
    """Construct the GWLENS model for one amplification function.

    Parameters
    ----------
    amplification_factor_function : str
        One of ``SUPPORTED_GWLENS_MODELS``.
    **lens_model_settings
        Keyword arguments forwarded to :class:`GWLENSmodels`.  For
        ``gwlens_custom`` they must also contain ``lens_function``, the
        dotted import path of a function returning a GWLENS lens object.
        They may contain ``shape_parameters``; by default these are the
        argument names of that function.

    Returns
    -------
    GWLENSmodels
        The configured amplification model.

    Raises
    ------
    ValueError
        If the model name is not supported, or if ``gwlens_custom`` is
        requested without ``lens_function``.
    """
    name = amplification_factor_function

    if name == "gwlens_custom":
        s = dict(lens_model_settings)
        path = s.pop("lens_function", None)
        if path is None:
            raise ValueError(
                "gwlens_custom needs lens_model_settings.lens_function "
                "(dotted path of build(*shape))"
            )
        module, attr = str(path).rsplit(".", 1)
        build = getattr(importlib.import_module(module), attr)
        default_shape = list(inspect.signature(build).parameters)
        shape = tuple(s.pop("shape_parameters", default_shape))
        return GWLENSmodels(build, shape, **s)

    if name not in _LENSES:
        raise ValueError(
            f"Unsupported GWLENS model '{name}'. Available models: "
            f"{', '.join(SUPPORTED_GWLENS_MODELS)}."
        )

    build, shape = _LENSES[name]
    return GWLENSmodels(build, shape, **lens_model_settings)

