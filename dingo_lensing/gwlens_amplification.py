import numpy as np
import importlib
import inspect
import math
from typing import Dict
from gwlens import solver1d


TSUN = 4.925490947641267e-06        



#initialize the lens models
def _point():
    """
    Build a point mass lens model for GWLENS 

    Returns:
    object: A point mass lens model instance from gwlens.solver1d 

    """
    return solver1d.point_mass(1.0)

def _sis():
    """
    Build a singular isothermal sphere (SIS) lens model for GWLENS

    Returns:
    --------
    object: A SIS lens model instance from gwlens.solver1d
    """
    return solver1d.sis(1.0)

def _cis(rc):
    """
    Build a cored isothermal sphere (CIS) lens model for GWLENS
    
    Parameters:
    ----------
    rc :float
        Core radius of the CIS lens model
    Returns:
    object: A CIS lens model instance from gwlens.solver1d
    """
    return solver1d.cis(1.0, rc)

def _nfw(k):
    """
    Build a Navarro-Frenk-White (NFW) lens model for GWLENS

    Parameters:
    ----------
    k :float
        Concentration of the NFW lens model

    Returns:
    object: A NFW lens model instance from gwlens.solver1d
    """
    return solver1d.nfw(k=k)

_LENSES = {                                 
    "gwlens_point": (_point, ()),
    "gwlens_sis": (_sis, ()),
    "gwlens_cis": (_cis, ("rc",)),
    "gwlens_nfw": (_nfw, ("k",)),
}
SUPPORTED_GWLENS_MODELS = tuple(_LENSES) + ("gwlens_custom",)



class GWLENSmodels:
    """
    
  Amplification factor F(f) of an axisymmetric GWLENS lens.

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

    def __init__(self, build, shape_parameters=(), f_min=20.0, f_max=1024.0, time_origin="first_image",accuracy="pe"):


        if accuracy not in ("pe", "high"):
            raise ValueError("accuracy must be 'pe' or 'high'")
        self.build = build
        self.shape = tuple(shape_parameters)
        self.PARAMETER_NAMES = {n: n for n in ("ML", "y") + self.shape}
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.solver_kw = dict(time_origin=None if time_origin in (None, "none", "None") else str(time_origin), n_workers=1, interpolate="auto", interp_tol=1e-6 if accuracy == "pe" else 1e-10)
        if accuracy == "pe":
            self.solver_kw.update(gwlens.solver1d.PE_SETTINGS)

    def resolve(self, parameters: Dict[str, float], lens_model_defaults: Dict[str, float]) -> Dict[str, float]:
        """
        Take the lens parameters out of the sample (falling back to lens_model_defaults).

        Parameters
        ----------
        parameters : dict of str to float
            Dictionary of lens parameters read from a sample.
        lens_model_defaults : dict of str to float
            Dictionary of default lens parameters.  
        
        Returns
        -------
        dict of str to float
            Dictionary of lens parameters with internal names, ready to be
        
        Raises  
        ------
        ValueError
            If a required parameter is missing from both the sample and the defaults.
        
        """
        out = {}
        for internal, standard in self.PARAMETER_NAMES.items():
            value = parameters.pop(standard, None)
            if value is None:
                value = lens_model_defaults.get(standard)
            if value is None:
                raise ValueError(f"GWLENS: no '{standard}' in the sample or in lens_model_defaults")
            out[internal] = float(value)
        return out

    def compute(self, frequency_array: np.ndarray, resolved: Dict[str, float]) -> np.ndarray:

        """
        Compute the amplification factor for a given frequency array and resolved lens parameters.  

        Parameters:
        ----------
        frequency_array : np.ndarray
            Array of frequencies in Hz at which to compute the amplification factor.
        resolved : dict of str to float
            Dictionary of resolved lens parameters with internal names.

        Returns:
        -------
        np.ndarray
            Array of complex amplification factors corresponding to the input frequency array.
            It is computed using the GWLENS solver with the specified lens model and parameters.
            And a complex conjugate is returned to match the expected output in lal-convention.  
        
        """ 
   
        
        w = 8 * math.pi * TSUN * resolved["ML"] * frequency_array
        lens = self.build(*(resolved[p] for p in self.shape))
        F = solver1d.amplification(w, abs(resolved["y"]), lens, **self.solver_kw)
        return np.conj(F)


def get_model(amplification_factor_function: str, **lens_model_settings):
    """
    Get a GWLENS lens model based on the specified amplification factor function and lens model settings.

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
            raise ValueError("gwlens_custom needs lens_model_settings.lens_function (dotted path of build(*shape))")
        
        module, attr = str(path).rsplit(".", 1)
        build = getattr(importlib.import_module(module), attr)
        shape = tuple(s.pop("shape_parameters", list(inspect.signature(build).parameters)))
        
        return GWLENSmodels(build, shape, **s)
    
    if name not in _LENSES:
        raise ValueError(f"Unsupported GWLENS model '{name}'. Available models: {', '.join(SUPPORTED_GWLENS_MODELS)}.")
    
    build, shape = _LENSES[name]
    return GWLENSmodels(build, shape, **lens_model_settings)