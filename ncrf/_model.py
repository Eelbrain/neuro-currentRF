"""The NCRF estimator, reusable fitted model, and fit report.

:class:`NCRFEstimator` owns forward-model preparation, candidate selection, and
fitting. :class:`NCRF` contains the resulting coefficients and prediction API,
independent of the solver that produced them. :class:`NCRFFit` bundles that
model with training scores and solver-specific provenance.
"""
# Authors: Proloy Das <email:proloyd94@gmail.com>
#          Christian Brodbeck <email:brodbecc@mcmaster.ca>
# License: BSD (3-clause)
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import time
import warnings
from typing import Any
from collections.abc import Sequence

from eelbrain import ExecutionContext, NDVar, Sensor, Splits, UTS, fmtxt
from eelbrain.trf import package_values
import numpy as np

from ._crossvalidation import CrossValidation, CVResult
from ._data import RegressionData
from ._trf_design import TRFDesign
from ._forward import ForwardModel, _assert_sensors_equal, _noise_covariance
from ._metrics import Metric, explained_variance, l2_error, merge_scores
from ._pickle import pickle_state
from ._repr import _count_repr, _forward_summary
from ._solvers import Solver, SolverFit
from ._source_basis import SourceBasis
from ._typing import FloatArray, NoiseArg


#: Layout of the NCRF pickle state (including the design); bump on incompatible attribute changes.
#: Pre-0.5 pickles carry no stamp and load as version 0.
_PICKLE_VERSION = 2


class NCRF:
    """Fitted NCRF model that can be applied to compatible datasets.

    Holds the estimated weights together with the forward model and stimulus
    design needed to reconstruct response functions, predict whitened sensor
    data, and evaluate predictions. Reusable and picklable; produced by
    :meth:`NCRFEstimator.fit` and exposed as :attr:`NCRFFit.model`.

    Attributes
    ----------
    forward
        The internal forward-model state (lead field, whitening filter, and
        source, sensor, and orientation dimensions).
    theta
        Fitted NCRF coefficients over the Gaussian basis, shape
        ``(source, stimulus * lag)``: rows are the source dipoles in
        lead-field order (orientation varying fastest), or the atoms of the
        forward model's :class:`~ncrf.SourceBasis` if it has one (see
        :meth:`ForwardModel.expand`); columns are the predictors of
        :attr:`design` concatenated, each ordered by stimulus with lag varying
        fastest.
    design
        Stimulus, basis, and normalization metadata of the data the model was fit
        on, including the TRF timing (``design.tstart``, ``design.tstep``,
        ``design.tstop``) and the Gaussian-basis width (``design.basis_std``).
        Pass it to :meth:`~ncrf.RegressionData.normalize` to bring another
        dataset onto the same scale.
    """

    def __init__(
            self,
            forward: ForwardModel,
            theta: FloatArray,
            design: TRFDesign,
    ) -> None:
        self.forward = forward
        self.theta = theta
        self.design = design

    def __repr__(self) -> str:
        n_atoms = self.theta.shape[1]
        predictors = tuple(self.design.stim_names)
        return f"<{type(self).__name__}: {_forward_summary(self.forward)}, {_count_repr(n_atoms, 'basis coefficient')}, {predictors=}>"

    def __getstate__(self) -> dict[str, Any]:
        return {**pickle_state(self), 'version': _PICKLE_VERSION}

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A model pickled with a different attribute layout would unpickle into
        # an unusable object here, since the class path stays the same.
        version = state.pop('version', 0)
        if version != _PICKLE_VERSION:
            raise RuntimeError(f"this model was pickled with an incompatible ncrf version (pickle layout {version}, expected {_PICKLE_VERSION}); re-fit it with the current version")
        self.__dict__.update(state)

    def _theta_for(self, data: RegressionData) -> FloatArray:
        """Coefficients, after checking that ``data`` is on the scale they were fit on.

        ``theta`` is fit against covariates carrying the normalization recorded in
        :attr:`design`, so any other normalization would silently change the
        predictions.
        """
        design = data.design
        if design is self.design:
            return self.theta
        self.design.assert_compatible(design)
        self.design.assert_same_normalization(design)
        return self.theta

    @cached_property
    def _whitened_projection(self) -> FloatArray:
        """``whitened_lead_field @ theta``, the segment-independent part of whitened prediction."""
        return np.dot(self.forward.whitened_lead_field, self.theta)

    def _predict_whitened(self, covariate: FloatArray) -> FloatArray:
        """Predicted whitened sensor data for one block's covariate matrix, in the units of :attr:`RegressionData.responses`."""
        return np.dot(self._whitened_projection, covariate.T)

    def predict(
            self,
            data: RegressionData,
            *,
            whitened: bool = False,
    ) -> list[FloatArray]:
        """Predict sensor-space data for each segment.

        Only the covariates are used, so it does not matter whether ``data`` has
        been whitened.

        Parameters
        ----------
        data
            Dataset with a design compatible with the training data, and carrying
            the same normalization (apply :meth:`~ncrf.RegressionData.normalize`
            with :attr:`design`).
        whitened
            Predict in the whitened sensor space the model is fit in, i.e. the
            space :meth:`evaluate` scores in and the units of the whitened
            :attr:`RegressionData.responses`, rather than in the units of the
            original M/EEG data.

        Returns
        -------
        list
            Predicted arrays, one per block of ``data``, each shaped
            ``(n_sensors, n_samples)`` (``(rank, n_samples)`` when ``whitened``,
            see :class:`~ncrf.ForwardModel`).
        """
        _assert_sensors_equal(data.sensor_dim.names, self.forward.sensor.names, 'data', 'forward model')
        theta = self._theta_for(data)
        if whitened:
            return [self._predict_whitened(covariate) for covariate in data.covariates]
        # Predicting through the un-whitened lead field puts the prediction back
        # into the units of the M/EEG data the dataset was built from.
        source = np.dot(self.forward.lead_field, self.forward.expand(theta)) / self.forward.lead_field_scaling
        return [np.dot(source, covariate.T) for covariate in data.covariates]

    def evaluate(
            self,
            data: RegressionData,
            metrics: Sequence[Metric] = (explained_variance, l2_error),
    ) -> dict[str, float]:
        """Score predictions on ``data`` with one or more metrics.

        The data is whitened and predicted once, and every metric is evaluated on
        those predictions. Scoring happens in whitened sensor space, where the noise
        is isotropic and channels are therefore comparable; this is the space the
        solver optimizes in and the one cross-validation compares candidates in. Use
        ``predict(data, whitened=True)`` to obtain the predictions the metrics see.

        Parameters
        ----------
        data
            Dataset with a design compatible with the training data, and carrying
            the same normalization (see :meth:`predict`).
        metrics
            Metric functions such as :func:`~ncrf.explained_variance`, each
            mapping observed and predicted per-segment arrays to a scalar.
            Results are keyed by function name.
        """
        data = data.whiten(self.forward)
        self._theta_for(data)
        predicted = [self._predict_whitened(covariate) for covariate in data.covariates]
        return {metric.__name__: metric(data.responses, predicted) for metric in metrics}

    def voxelwise_explained_variance(self, data: RegressionData) -> NDVar:
        """Compute each source's contribution to explained variance.

        ``data`` has to carry the same normalization as the training data (see
        :meth:`predict`).
        """
        data = data.whiten(self.forward)
        forward = self.forward
        theta = forward.expand(self._theta_for(data))
        if forward.source_basis is None:
            W_leadfield = forward.whitened_lead_field
        else:
            # the contributions are per source, so they need the lead field of the
            # sources rather than that of the atoms the solver sees
            W_leadfield = np.dot(forward.whitening_filter, forward.lead_field) / forward.lead_field_scaling
        temp = np.zeros(len(self.forward.source))
        # like explained_variance(): the variance ratio of each block is averaged
        # over sensors, and over blocks weighted by their number of samples
        for meg, covariate in data:
            total_var = np.var(meg, axis=1)
            y_full = meg - self._predict_whitened(covariate)
            base_var = np.var(y_full, axis=1)
            for i in range(len(self.forward.source)):
                # Zeroing source i's weights just removes its (linear) contribution
                # to the prediction, so add that contribution back to the residual.
                block = self.forward.source_block(i)
                contribution = np.dot(np.dot(W_leadfield[:, block], theta[block]), covariate.T)
                y_i = y_full + contribution
                temp[i] += np.nansum((np.var(y_i, axis=1) - base_var) / total_var) / meg.shape[0] * meg.shape[1]

        return NDVar(temp / data.n_samples, self.forward.source)

    @cached_property
    def h_normalized(self) -> NDVar | list[NDVar]:
        """The response function in units of the *normalized* covariates.

        Expands the Gabor coefficients in :attr:`theta` back into labeled response
        functions, one per predictor variable (or a bare NDVar when the model was
        fit on a single predictor), in source-current units per unit of the
        normalized covariates the model was fit on (``scale`` argument).

        This is the scale on which the regularization acts, so it shows the
        response functions as the solver saw them. For interpretation in
        stimulus units use :attr:`~ncrf.NCRF.h`. Identical to
        :attr:`~ncrf.NCRF.h` when the covariates were not scaled.
        """
        design = self.design
        space = self.forward.space
        source_dims = (self.forward.source, space) if space else (self.forward.source,)
        theta = self.forward.expand(self.theta)

        h = []
        start = 0
        for basis, block, start_sample in zip(design.basis, design.blocks, design.start_samples):
            # Index corresponding theta; theta shape: (source, stimulus * lag)
            stop = start + basis.shape[1] * block.n_rows
            x = theta[:, start:stop]
            start = stop

            # Reshape to (stimulus, source, lag)
            x = x.reshape((theta.shape[0], block.n_rows, -1)).swapaxes(0, 1)
            x = np.dot(x, basis.T) / self.forward.lead_field_scaling

            # Package in NDVar, on the time axis of the lags the basis was built on
            # (tstart rounded to the sample grid, see eelbrain.trf.lag_window)
            lag_dim = UTS(start_sample * design.tstep, design.tstep, x.shape[-1])
            dims = (*block.dims, *source_dims, lag_dim)
            h.append(NDVar(x.reshape([len(d) for d in dims]), dims, name=block.name))

        if design.stim_is_single:
            return h[0]
        return h

    @cached_property
    def h(self) -> NDVar | list[NDVar]:
        """The spatio-temporal response function as (list of) :class:`eelbrain.NDVar`.

        One response function per predictor variable (or a bare NDVar when the
        model was fit on a single predictor), in source-current units per unit of
        the *original* stimulus. The covariates are normalized for fitting
        (``scale`` argument); ``h`` undoes that normalization, so it is the
        response function to interpret and to compare across predictors and
        across models fit with different ``scale``. The response function on the
        normalized scale is :attr:`~ncrf.NCRF.h_normalized`.
        """
        design = self.design
        if design.stim_scaling is None:
            return self.h_normalized
        scaling = package_values(design.blocks, design.stim_scaling)
        if design.stim_is_single:
            return self.h_normalized / scaling[0]
        return [h / s for h, s in zip(self.h_normalized, scaling)]

    @property
    def h_scaled(self) -> NDVar | list[NDVar]:
        """Deprecated alias for :attr:`~ncrf.NCRF.h`."""
        warnings.warn("NCRF.h_scaled is deprecated and will be removed in a future version; use NCRF.h, which is now in original stimulus units (the normalized response function is NCRF.h_normalized)", FutureWarning, stacklevel=2)
        return self.h


def fit_model(
        data: RegressionData,
        solver: Solver,
        verbose: bool = False,
) -> tuple[NCRF, SolverFit]:
    """Fit one fixed solver configuration on whitened data.

    The single-fit primitive underneath :meth:`NCRFEstimator.fit`: no candidate
    selection, no scoring. Cross-validation uses it to fit the individual folds.

    Parameters
    ----------
    data
        Whitened data (see :meth:`RegressionData.whiten`); its forward model is
        the one the fit uses.
    solver
        Fixed solver configuration.
    verbose
        Print intermediate values of the cost functions.

    Raises
    ------
    ValueError
        If ``data`` is not whitened. The solver assumes isotropic noise, so raw
        data would silently produce wrong coefficients.
    """
    if data.forward is None:
        raise ValueError("data is not whitened; whiten it with data.whiten(forward), or use NCRFEstimator.fit(), which whitens the data")
    solver_fit = solver.solve(data.forward, data, verbose=verbose)
    model = NCRF(
        forward=data.forward,
        theta=solver_fit.theta,
        design=data.design,
    )
    return model, solver_fit


def _score_fit(
        model: NCRF,
        solver_fit: SolverFit,
        data: RegressionData,
) -> dict[str, float]:
    """Scores for one fit on ``data``: the model metrics plus the solver's own.

    The same composition scores the training fit and every cross-validation
    fold, so candidate selection compares the very quantities the fit reports.
    """
    return merge_scores(model.evaluate(data), solver_fit.score(data.forward, data))


@dataclass(eq=False, repr=False)
class NCRFEstimator:
    """Estimator for neuro-current response functions (NCRFs).

    Construct with :meth:`from_lead_field` from a lead field and noise
    covariance, then call :meth:`fit` with a :class:`RegressionData` instance
    to obtain an :class:`NCRFFit`.

    The estimator stores its inputs in full; the whitened
    :class:`~ncrf.ForwardModel` is derived by :meth:`fit` for exactly the
    channels of the data being fit, since whitening is not separable per
    channel.

    Parameters
    ----------
    lead_field
        Full forward solution with ``sensor`` and ``source`` dimensions and an
        optional ``space`` dimension for free orientation.
    noise_covariance
        Sensor-space noise covariance for :attr:`noise_channels`, in their order.
    noise_channels
        Channel names of ``noise_covariance``, in its order: a subset of the
        lead field's channels. Alignment to the data's channels happens by name
        when the forward model is derived.
    source_basis
        Spatial basis over the lead field's sources, passed on to every derived
        forward model (``None`` to estimate coefficients for each source).

    Notes
    -----
    Use :meth:`RegressionData.from_data` to prepare the M/EEG and predictor
    segments, initialize this estimator with the matching forward inputs, and
    call :meth:`fit` with a configured :class:`Solver`. The returned
    :class:`NCRFFit` keeps the reusable model separate from solver-specific
    fitted state.

    Derived forward models are cached by channel set, so repeated fits to data
    with the same channels share one. The estimator's inputs are treated as
    immutable; replace the estimator rather than modifying them.
    """

    lead_field: NDVar | None = None
    noise_covariance: FloatArray | None = None
    noise_channels: Sequence[str] | None = None
    source_basis: SourceBasis | None = None

    @cached_property
    def _forwards(self) -> dict[tuple[str, ...], ForwardModel]:
        """Forward models derived by :meth:`_forward_for`, keyed by channel names."""
        return {}

    def __getstate__(self) -> dict[str, Any]:
        return pickle_state(self)

    @classmethod
    def from_lead_field(
            cls,
            lead_field: NDVar,
            noise_covariance: NoiseArg,
            source_basis: SourceBasis | None = None,
    ) -> NCRFEstimator:
        """Construct from a lead-field :class:`~eelbrain.NDVar` and noise covariance.

        Parameters
        ----------
        lead_field
            Forward solution a.k.a. lead-field matrix, with ``sensor`` and ``source``
            dimensions and an optional ``space`` dimension for free orientation.
        noise_covariance
            Noise covariance in sensor space, typically estimated from an empty-room
            recording: either directly as :class:`mne.Covariance` or as an
            :class:`eelbrain.NDVar` from which a covariance will be estimated.
            Channels are matched to the lead field by name: the noise channels must
            be a subset of the lead field's channels (channels dropped from the
            noise, e.g. bad channels, are simply excluded from fitting), whereas
            noise for a channel without a lead field is an error.
        source_basis
            Spatial basis over the lead field's sources (see
            :meth:`SourceBasis.from_source`); ``None`` to estimate coefficients
            for each source.

        Raises
        ------
        ValueError
            If the noise has channels that are not in the lead field. Whitening
            requires a noise estimate for every fitted channel, so noise for a
            channel without a lead field is a sign of misaligned inputs. Also if
            ``source_basis`` is defined over a different number of sources.
        """
        noise_cov, noise_names = _noise_covariance(noise_covariance)
        sensor_names = set(lead_field.get_dim('sensor').names)
        extra = [name for name in noise_names if name not in sensor_names]
        if extra:
            raise ValueError(f"noise covariance channels missing from the lead field: {extra}; the noise sensors must be a subset of the lead field's sensors")
        n_sources = len(lead_field.get_dim('source'))
        if source_basis is not None and source_basis.n_sources != n_sources:
            raise ValueError(f"source_basis over {source_basis.n_sources} sources; should be over the {n_sources} sources of the lead field")
        return cls(lead_field, noise_cov.astype(np.float64), noise_names, source_basis)

    def _forward_for(self, sensor: Sensor) -> ForwardModel:
        """Whitened forward-model state for exactly ``sensor``'s channels.

        Raises
        ------
        ValueError
            If a channel is missing from the lead field or the noise
            covariance; fitting needs both for every data channel.
        """
        names = list(sensor.names)
        forward = self._forwards.get(tuple(names))
        if forward is not None:
            return forward
        if self.lead_field is None:
            raise ValueError("estimator has no lead field to derive a forward model from; construct it with from_lead_field()")
        lead_field_names = set(self.lead_field.get_dim('sensor').names)
        missing = [name for name in names if name not in lead_field_names]
        if missing:
            raise ValueError(f"data channels missing from the lead field: {missing}; fitting requires a forward solution for every data channel")
        noise_channels = set(self.noise_channels)
        missing = [name for name in names if name not in noise_channels]
        if missing:
            raise ValueError(f"data channels missing from the noise covariance: {missing}; whitening requires a noise estimate for every fitted channel (were they excluded from the noise estimate as bad channels?)")
        lead_field = self.lead_field.sub(sensor=names)
        noise_channels = list(self.noise_channels)
        index = np.array([noise_channels.index(name) for name in names])
        noise_cov = self.noise_covariance[np.ix_(index, index)]
        if lead_field.has_dim('space'):
            g = lead_field.get_data(dims=('sensor', 'source', 'space')).astype(np.float64)
            g = g.reshape(g.shape[0], -1)
            space = lead_field.get_dim('space')
        else:
            g = lead_field.get_data(dims=('sensor', 'source')).astype(np.float64)
            space = None
        forward = self._forwards[tuple(names)] = ForwardModel(g, noise_cov, lead_field.get_dim('source'), lead_field.get_dim('sensor'), space, self.source_basis)
        return forward

    def __repr__(self) -> str:
        if self.lead_field is None:
            return f'<{type(self).__name__}>'
        orientation = 'free' if self.lead_field.has_dim('space') else 'fixed'
        sources = _count_repr(len(self.lead_field.get_dim('source')), 'source')
        if self.source_basis is not None:
            sources = f"{sources} ({_count_repr(self.source_basis.n_atoms, 'atom')})"
        return f"<{type(self).__name__}: {sources}, {_count_repr(len(self.lead_field.get_dim('sensor')), 'sensor')}, {orientation} orientation, {_count_repr(len(self.noise_channels), 'noise channel')}>"

    def fit(
            self,
            data: RegressionData,
            solver: Solver,
            *,
            cv: CrossValidation | Splits | None = None,
            verbose: bool = False,
            compute_explained_variance: bool = False,
    ) -> NCRFFit:
        """Fit a configured solver to a regression dataset.

        Parameters
        ----------
        data
            M/EEG data and predictors to fit. The data is whitened with a forward
            model derived from the estimator's lead field and noise covariance for
            exactly the data's channels; a data channel missing from either is an
            error.
        solver
            Solver configuration. A solver with more than one configuration to
            choose from selects one through cross-validation before the final fit.
        cv
            Cross-validation configuration: the folds (their number,
            or an :class:`eelbrain.Splits` object) and the worker count.
            An :class:`eelbrain.Splits` object by itself uses its
            validation splits as the folds with the default worker count.
            Defaults to :class:`CrossValidation`; unused when the solver does
            not cross-validate.
        verbose
            If set True prints intermediate values of the cost functions (default ``False``).
        compute_explained_variance
            Compute the source-wise explained-variance diagnostic and store it
            on the result.

        Returns
        -------
        NCRFFit
            Fitted model, selected solver, solver state, training scores, and
            optional cross-validation and source-wise diagnostics.
        """
        t_start = time.time()
        data = data.whiten(self._forward_for(data.sensor_dim))
        if cv is None:
            cv = CrossValidation()
        elif isinstance(cv, Splits):
            cv = CrossValidation(cv)
        solver, cv_results = solver.search(data, cv)
        model, solver_fit = fit_model(data, solver, verbose)
        scores = _score_fit(model, solver_fit, data)
        if compute_explained_variance:
            voxelwise = model.voxelwise_explained_variance(data)
        else:
            voxelwise = None

        t_done = time.time()
        n_workers = cv.worker_processes() if cv_results else None
        from . import __version__  # deferred: ncrf/__init__.py imports this module before defining __version__
        execution_context = NCRFExecutionContext.collect(t_start, t_done, n_workers, ncrf_version=__version__)
        return NCRFFit(
            model,
            solver=solver,
            solver_fit=solver_fit,
            scores=scores,
            voxelwise_explained_variance=voxelwise,
            cv_results=cv_results or None,
            execution_context=execution_context,
        )


@dataclass(frozen=True)
class NCRFExecutionContext(ExecutionContext):
    """Context in which an :class:`NCRF` was fitted.

    Stored as :attr:`NCRFFit.execution_context`. Extends Eelbrain's
    ``ExecutionContext``, which records the time, duration, package versions and
    platform of a fit, with the ncrf version.

    Parameters
    ----------
    ncrf_version
        ncrf version used for the fit.
    """
    ncrf_version: str | None = None


class NCRFFit:
    """Report produced by :meth:`NCRFEstimator.fit`.

    Bundles the fitted :class:`NCRF` with the training-set evaluation and the
    fitting provenance. Model-level predictive quantities live on :attr:`model`;
    solver-specific state lives on :attr:`solver_fit`.

    Attributes
    ----------
    model
        The fitted :class:`NCRF` with TRF reconstruction, prediction, and
        evaluation methods.
    solver
        Immutable solver configuration used for the fit.
    solver_fit
        Solver-specific fitted state and iteration history (for ChampLasso,
        ``solver_fit.history``).
    scores
        Scores of the fitted model on the training data, keyed by name. All of
        them are computed in whitened sensor space and merge two sources:

        - The solver-independent model metrics from :meth:`NCRF.evaluate`,
          ``explained_variance`` and ``l2_error``, which compare the model's
          predictions with the observed sensor data.
        - Solver-specific scores from the ``score`` method of the solver's fit
          class, typically the solver's own objective, which can depend on
          fitted state beyond the TRF. For :class:`ChampLasso` these are
          ``cross_fit`` and ``weighted_l2_error``; :meth:`ChampLassoFit.score`
          defines them.

        Because they are computed on the data the model was fitted to, these
        scores describe the goodness of fit rather than predictive performance.
        The same scores computed on held-out data are in :class:`CVResult`, and
        :meth:`NCRF.evaluate` scores the model metrics on an arbitrary dataset.
    voxelwise_explained_variance
        Source-wise contributions to explained variance on the training data
        (``None`` unless requested at fit time).
    execution_context
        When, how long and in which environment the model was fitted (see
        :class:`NCRFExecutionContext`).

    Notes
    -----
    Cross-validation scores are retained when the solver's search cross-validates,
    and are summarized by :meth:`cv_info`. The configuration the search settled on
    is :attr:`solver` itself (for ChampLasso, ``solver.mu``).
    """

    def __init__(
            self,
            model: NCRF,
            *,
            solver: Solver,
            solver_fit: SolverFit,
            scores: dict[str, float],
            voxelwise_explained_variance: NDVar | None,
            cv_results: list[CVResult] | None,
            execution_context: NCRFExecutionContext,
    ) -> None:
        self.model = model
        self.solver = solver
        self.solver_fit = solver_fit
        self.scores = scores
        self.voxelwise_explained_variance = voxelwise_explained_variance
        self._cv_results = cv_results
        self.execution_context = execution_context

    def __repr__(self) -> str:
        forward = self.model.forward
        solver = type(self.solver).__name__
        scores = self.scores
        voxelwise = self.voxelwise_explained_variance is not None
        return f'<{type(self).__name__}: {_forward_summary(forward)}, solver={solver}, {scores=}, {voxelwise=}>'

    def cv_info(self) -> fmtxt.Table:
        """Summarize stored cross-validation scores in a table."""
        if not self._cv_results:
            raise ValueError("No cross-validation results; use a solver that searches over several configurations, such as ChampLasso(mu='auto').")
        return self.solver.cv_table(self._cv_results)
