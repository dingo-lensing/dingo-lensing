from typing import Optional
import numpy as np
from dingo.gw.result import Result as DingoGWResult
from dingo.gw.domains.build_domain import build_domain

from .likelihood import StationaryGaussianLensedGWLikelihood


class LensedGWResult(DingoGWResult):
    """dingo GW Result with a lensed likelihood.

    Optional JAX/GPU backend (attributes, set before importance sampling):
      use_jax: bool                evaluate likelihoods and the synthetic-phase grid with
                                   dingo_lensing.jax_backend.JaxLikelihoodEngine;
      jax_batch_size: int          GPU batch size (default 128);
      jax_host_workers: int        forked processes for the per-sample host preparation (default 1);
      reference_waveform: bool     set the waveform generator to the JAX reference model
                                   (IMRPhenomXPHM PrecVersion 223, multibanding off). Implied
                                   by use_jax; set it on a CPU run to compare like with like.
    """

    use_jax = False
    jax_batch_size = 128
    jax_host_workers = 1
    jax_phase_grid_batch_size = None
    reference_waveform = False

    def _build_likelihood(self, **kwargs):
        super()._build_likelihood(**kwargs)
        self.likelihood.__class__ = StationaryGaussianLensedGWLikelihood
        waveform_settings = self.base_metadata["dataset_settings"][
            "waveform_generator"
        ]
        self.likelihood.reset_waveform_generator(waveform_settings)
        if self.reference_waveform or self.use_jax:
            from .lal_reference import reference_lal_params

            self.likelihood.waveform_generator.lal_params = reference_lal_params()
        if self.use_jax:
            self._attach_jax_engine()

    def _attach_jax_engine(self):
        from .jax_backend import JaxLikelihoodEngine

        lk = self.likelihood
        engine = JaxLikelihoodEngine(
            lk, batch_size=self.jax_batch_size, host_workers=self.jax_host_workers,
            phase_grid_batch_size=self.jax_phase_grid_batch_size,
        )
        self.jax_engine = engine

        def log_likelihood_multi(theta, num_processes=1):
            return engine.log_likelihood_multi(theta)

        lk.log_likelihood_multi = log_likelihood_multi

    def sample_synthetic_phase(self, synthetic_phase_kwargs, inverse: bool = False):
        """dingo's synthetic phase; with use_jax the phase grid is evaluated in batches on GPU."""
        if not self.use_jax:
            return super().sample_synthetic_phase(synthetic_phase_kwargs, inverse=inverse)
        import dingo.gw.result as dgr

        orig = dgr.apply_func_with_multiprocessing
        result = self

        def apply_func(func, theta, num_processes=1):
            lk = result.likelihood
            if getattr(func, "__func__", None) is type(lk).log_likelihood_phase_grid:
                return result.jax_engine.log_likelihood_phase_grid_multi(theta, lk.phase_grid)
            return orig(func, theta, num_processes=num_processes)

        # Forking worker pools after CUDA initialisation is unsafe: dingo's own pools
        # are disabled, and the phase sampling runs on the engine's pre-forked workers.
        orig_interp = dgr.interpolated_sample_and_log_prob_multi

        def interp(phases, phase_posterior, num_processes=1):
            pool = getattr(getattr(result, "jax_engine", None), "_pool", None)
            if pool is None or len(phase_posterior) < 1000:
                return orig_interp(phases, phase_posterior, 1)
            from .jax_backend.likelihood import _worker_interp

            chunks = np.array_split(phase_posterior, result.jax_engine.host_workers)
            parts = pool.map(_worker_interp, [(phases, c) for c in chunks])
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

        kwargs = {**synthetic_phase_kwargs, "num_processes": 1}
        dgr.apply_func_with_multiprocessing = apply_func
        dgr.interpolated_sample_and_log_prob_multi = interp
        try:
            return super().sample_synthetic_phase(kwargs, inverse=inverse)
        finally:
            dgr.apply_func_with_multiprocessing = orig
            dgr.interpolated_sample_and_log_prob_multi = orig_interp
