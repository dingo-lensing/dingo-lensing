"""The JAX backend's reference waveform settings as a picklable LAL dict.

IMRPhenomXPHM with a fixed PrecVersion and multibanding off. dingo's CPU
importance sampling sends the likelihood (and with it the waveform generator's
lal_params) to worker processes by pickling, and lal.Dict is not picklable.
Importing this module registers a reducer that rebuilds such dicts from their
PrecVersion and multibanding thresholds; it refuses dicts with other entries.
"""
import copyreg

import lal
import lalsimulation as LS

_KEYS = {"PrecVersion", "ThresholdMband", "PrecThresholdMband"}  # LAL keys of the three settings


def reference_lal_params(prec_version: int = 223, threshold_hm: float = 0.0, threshold_phm: float = 0.0):
    """LAL dict for the reference model: PrecVersion, multibanding thresholds (0 = off)."""
    d = lal.CreateDict()
    LS.SimInspiralWaveformParamsInsertPhenomXPrecVersion(d, int(prec_version))
    LS.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(d, threshold_hm)
    LS.SimInspiralWaveformParamsInsertPhenomXPHMThresholdMband(d, threshold_phm)
    return d


def _reduce(d):
    n_known = sum(bool(lal.DictContains(d, k)) for k in _KEYS)
    if lal.DictSize(d) != n_known:
        raise TypeError("cannot pickle a lal.Dict with entries other than " + ", ".join(sorted(_KEYS)))
    return (
        reference_lal_params,
        (
            LS.SimInspiralWaveformParamsLookupPhenomXPrecVersion(d),
            LS.SimInspiralWaveformParamsLookupPhenomXHMThresholdMband(d),
            LS.SimInspiralWaveformParamsLookupPhenomXPHMThresholdMband(d),
        ),
    )


copyreg.pickle(type(lal.CreateDict()), _reduce)
