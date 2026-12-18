"""Champagne/Lasso NCRF solver.

This module contains the complete high-level implementation of the original
NCRF optimization algorithm. :class:`ChampLasso` is an immutable solver
configuration; :class:`_ChampLassoState` is private mutable state for one run.
"""
from __future__ import annotations

import copy
import logging
import time
import weakref
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import log10, sqrt
from multiprocessing import current_process
from numbers import Real
from typing import TYPE_CHECKING, Any
from collections.abc import Sequence

from eelbrain import fmtxt
import numpy as np
from scipy import linalg
from scipy.signal import find_peaks
from tqdm import tqdm

from .._crossvalidation import _fold_ranges, crossvalidate
from .._fastac import Fasta
from .._linalg import _inv_sqrtm, _R_tol, compute_gamma, compute_gamma_diagonal, compute_gamma_scalar
from .._penalties import g, g_group, proxg_group, shrink
from .._repr import _count_repr, _theta_repr
from .._typing import AlphaArg, FloatArray, GradientFunction, ObjectiveFunction
from .base import Solver, SolverFit

if TYPE_CHECKING:
    from .._crossvalidation import CrossValidation, CVResult
    from .._data import RegressionData
    from .._forward import ForwardModel

#: Per-iteration quantities :class:`ChampLasso` can record, in :class:`ChampLassoHistory`.
#: Names from this tuple are what :attr:`ChampLasso.store` selects from.
QUANTITIES = ('objective', 'relative_change', 'theta', 'gamma', 'sigma_b')

#: Champagne source-covariance updates :attr:`ChampLasso.gamma_update` selects
#: from (Wipf et al., 2010, Eq. 17): unrestricted (CHAMP_M), diagonal (CHAMP_D)
#: and isotropic (CHAMP_S) ``Gamma_i``.
GAMMA_UPDATES = {
    'full': compute_gamma,
    'diagonal': compute_gamma_diagonal,
    'scalar': compute_gamma_scalar,
}

#: Champagne iterations for the warm covariance solve at ``theta = 0``, used
#: wherever a usable ``Sigma_b`` is needed before any FASTA step has run:
#: the ``alpha == 0`` branch of ``run()`` and the grid calibration in ``gradient()``.
_N_ITERC_WARM = 30


@dataclass(repr=False)
class ChampLassoHistory:
    """Per-iteration quantities accumulated during fitting.

    :meth:`record` appends to a quantity's list only when ``store`` names it, so
    the amount of stored history can range from nothing to the full optimization
    trajectory.

    All lists are indexed by outer iteration. ``relative_change`` and ``theta`` are
    recorded for every iteration, whereas ``objective``, ``gamma`` and
    ``sigma_b`` come from the covariance update, which is skipped once the
    iterations converge; the last of those hence corresponds to
    ``theta[-2]`` when the solver stopped on the tolerance criterion.

    Attributes
    ----------
    store
        Which of :data:`QUANTITIES` to retain, taken from :attr:`ChampLasso.store`.
    objective
        Objective value after each covariance update.
    relative_change
        Relative change in ``theta`` after each outer iteration (the convergence
        criterion).
    theta, gamma, sigma_b
        Trajectories of the corresponding solver quantities. The last entry of
        each matches the corresponding attribute of the resulting
        :class:`ChampLassoFit`.
    """
    store: frozenset[str] = frozenset({'objective', 'relative_change'})
    objective: list[float] = field(default_factory=list)
    relative_change: list[float] = field(default_factory=list)
    theta: list[FloatArray] = field(default_factory=list)
    gamma: list = field(default_factory=list)
    sigma_b: list = field(default_factory=list)

    def __repr__(self) -> str:
        n_iterations = self.n_iterations
        stored = tuple(name for name in QUANTITIES if name in self.store)
        return f'<{type(self).__name__}: {_count_repr(n_iterations, "iteration")}, {stored=}>'

    @property
    def n_iterations(self) -> int:
        """Number of outer iterations that any quantity was recorded for."""
        return max((len(getattr(self, name)) for name in QUANTITIES), default=0)

    def record(self, **quantities: object) -> None:
        """Append the supplied quantities that :attr:`store` names.

        Parameters
        ----------
        quantities
            Values to record, keyed by their name in :data:`QUANTITIES`. A
            ``None`` value is skipped, so a caller that does not have every
            quantity at hand can pass what it has.

        Raises
        ------
        ValueError
            If a name is not one of :data:`QUANTITIES`, which would otherwise be
            silently dropped.
        """
        for name, value in quantities.items():
            if name not in QUANTITIES:
                raise ValueError(f"{name=}: not one of {QUANTITIES}")
            if name in self.store and value is not None:
                # shallow copy: the solver replaces the entries of the gamma and
                # sigma_b dicts rather than writing into them
                getattr(self, name).append(copy.copy(value))


def _is_number(value: object) -> bool:
    """Whether ``value`` is a real number; ``bool`` is rejected."""
    return isinstance(value, Real) and not isinstance(value, bool)


def _low_rank_sqrt(Cb: FloatArray, n_times: int) -> FloatArray:
    """Factor ``yhat`` with ``yhat @ yhat.T == Cb``, from the significant eigenvalues.

    Parameters
    ----------
    Cb
        Empirical data covariance, generally rank-deficient.
    n_times
        Number of samples the covariance was estimated from, which bounds its rank.
    """
    n_sensors = Cb.shape[0]
    lo = max(n_sensors - n_times, 0)
    e, v = linalg.eigh(Cb, subset_by_index=(lo, n_sensors - 1))
    indices = e > e[-1] * _R_tol
    return v[:, indices] * np.sqrt(e[indices])


def _whiten_by_sigma_b(
        sigma_b: FloatArray,
        *arrays: FloatArray,
) -> tuple[list[FloatArray], float]:
    """Whiten ``arrays`` by ``sigma_b``, falling back to its pseudo-inverse square root.

    Returns the whitened arrays along with ``log(det(sigma_b)) / 2``.
    """
    try:
        Lc = linalg.cholesky(sigma_b, lower=True)
        return [linalg.solve(Lc, array) for array in arrays], np.log(np.diag(Lc)).sum()
    except np.linalg.LinAlgError:
        # e holds the reciprocals of the significant eigenvalues, so
        # -log(e).sum() is the full (pseudo-)log-determinant
        Lc, e = _inv_sqrtm(sigma_b, return_eig=True)
        return [np.dot(Lc, array) for array in arrays], -np.log(e).sum() / 2


def _residual_factor(
        forward: ForwardModel,
        theta: FloatArray,
        data: RegressionData,
        blocks: Sequence[int],
) -> FloatArray:
    """Low-rank factor of one segment's residual covariance.

    ``blocks`` are the indices of the segment's blocks in ``data`` (see
    :attr:`RegressionData.segment_blocks`), whose residuals are pooled. The
    factor only ever enters through ``yhat @ yhat.T``, so any factor would do;
    the rank-revealing one has the fewest columns, which sets the size of the
    per-source auxiliary arrays ``X_i`` in the Champagne sweep.

    ``yhat @ yhat.T`` is the sample covariance of the segment's residual,
    ``y @ y.T / n_times``: the covariance update averages over the segment's
    own samples, whatever the length of the other segments.
    """
    projection = np.dot(forward.whitened_lead_field, theta)
    responses, covariates = data.responses, data.covariates
    y = np.concatenate([responses[i] - np.dot(projection, covariates[i].T) for i in blocks], axis=1)
    n_times = y.shape[1]
    return _low_rank_sqrt(np.dot(y, y.T) / n_times, n_times)


def _evaluate_objective(
        forward: ForwardModel,
        theta: FloatArray,
        Sigma_b: dict[int, FloatArray],
        data: RegressionData,
) -> tuple[float, float]:
    """Evaluate the ChampLasso objective on whitened data.

    Each segment's residual is weighted by its own covariance ``Sigma_b``
    (keyed by segment index). Returns the objective and its weighted-L2 term,
    both averaged over the samples of ``data``.
    """
    segment_n_samples = data.segment_n_samples
    ll2 = 0
    logdet = 0
    for i_segment, blocks in data.segment_blocks.items():
        n_times = segment_n_samples[i_segment]
        yhat = _residual_factor(forward, theta, data, blocks)
        (y,), logdet_ = _whiten_by_sigma_b(Sigma_b[i_segment], yhat)
        # yhat @ yhat.T is the residual's sample covariance: sum over the samples
        ll2 += 0.5 * (y ** 2).sum() * n_times
        logdet += logdet_ * n_times
    n_samples = data.n_samples
    return (ll2 + logdet) / n_samples, ll2 / n_samples


#: Initialization seeds by dataset (see :func:`_mne_seeds`); entries die with their dataset.
_seed_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _mne_seeds(forward: ForwardModel, data: RegressionData) -> tuple[dict[int, FloatArray], dict[int, FloatArray]]:
    """Per-segment Champagne initialization seeds (keyed by segment index), cached by dataset.

    The seeds are a pure function of ``(forward, data)`` and are only ever read,
    so they are shared: between the ``alpha='auto'`` grid derivation and the final
    fit on the same data, and across the candidates a cross-validation worker
    scores on the same folds.
    """
    cached = _seed_cache.get(data)
    if cached is not None and cached[0] is forward:
        return cached[1], cached[2]
    init_gamma = {}
    init_sigma_b = {}
    responses = data.responses
    for i_segment, blocks in data.segment_blocks.items():
        gamma, data_cov = forward.mne_initializer(np.concatenate([responses[i] for i in blocks], axis=1))
        init_gamma[i_segment] = gamma.reshape(-1, forward.dc, 1) * np.eye(forward.dc)
        init_sigma_b[i_segment] = forward.whitened_noise_covariance + data_cov
    _seed_cache[data] = (forward, init_gamma, init_sigma_b)
    return init_gamma, init_sigma_b


class _ChampLassoState:
    """Mutable state for one :meth:`ChampLasso.solve` call."""

    def __init__(
            self,
            solver: ChampLasso,
            forward: ForwardModel,
    ) -> None:
        # configuration (immutable)
        self.solver = solver
        self.forward = forward
        # initialization seeds (set by _initialize)
        self._init_gamma: dict[int, FloatArray] | None = None
        self._init_sigma_b: dict[int, FloatArray] | None = None
        # working estimate (set during run()), keyed by data segment
        self.theta: FloatArray | None = None
        self.Gamma: dict[int, FloatArray] | None = None
        self.Sigma_b: dict[int, FloatArray] | None = None

    def __repr__(self) -> str:
        solver = self.solver
        initialized = self.theta is not None
        details = f'{solver=!r}, {initialized=}'
        if initialized:
            details += f', {_theta_repr(self.theta)}'
        return f'<{type(self).__name__}: {details}>'

    def _initialize(self, data: RegressionData) -> None:
        """Seed the working state with a minimum-norm estimate."""
        # MNE-based seeds (re-read by _solve on every Champagne solve)
        self._init_gamma, self._init_sigma_b = _mne_seeds(self.forward, data)
        # Working estimate. _solve() replaces the per-segment entries wholesale
        # rather than writing into them, so the seeds can be shared.
        self.Gamma = dict(self._init_gamma)
        self.Sigma_b = dict(self._init_sigma_b)
        self.theta = np.zeros((self.forward.n_components, data.design.n_coefficients), dtype=np.float64)

    def _solve(
            self,
            data: RegressionData,
            theta: FloatArray,
            n_iterc: int | None = None,
    ) -> None:
        """Champagne steps implementation

        Parameters
        ----------
        data
            Whitened regression data to fit.
        theta
            Coefficients of the TRFs over the Gabor basis.

        Notes
        -----
        Implementation details can be found at:
        D. P. Wipf, J. P. Owen, H. T. Attias, K. Sekihara, and S. S. Nagarajan,
        “Robust Bayesian estimation of the location, orientation, and time course
        of multiple correlated neural sources using MEG,” NeuroImage, vol. 49,
        no. 1, pp. 641–655, 2010
        """
        logger = logging.getLogger('Champagne')
        if n_iterc is None:
            n_iterc = self.solver.n_iterc

        logger.debug('Champagne Iterations start:')
        logger.debug('segment \t time taken')
        for i_segment, blocks in data.segment_blocks.items():
            start = time.time()
            yhat = _residual_factor(self.forward, theta, data, blocks)
            gamma = self._init_gamma[i_segment]
            sigma_b = self._init_sigma_b[i_segment]
            for _ in range(n_iterc):
                (lhat, ytilde), _ = _whiten_by_sigma_b(sigma_b, self.forward.whitened_lead_field, yhat)
                gamma, sigma_b = self._update_gamma(gamma, lhat, ytilde)
            self.Gamma[i_segment] = gamma
            self.Sigma_b[i_segment] = sigma_b
            end = time.time()
            logger.debug(f'{i_segment} \t {end - start}')

    def _update_gamma(
            self,
            gamma: FloatArray,
            lhat: FloatArray,
            ytilde: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """One Champagne sweep, batched over the sources.

        Parameters
        ----------
        gamma
            Current source covariances, shape ``(n_sources, dc, dc)``.
        lhat, ytilde
            Lead field and data, whitened by the current ``sigma_b``.

        Returns
        -------
        gamma
            Updated source covariances.
        sigma_b
            Data covariance for the next iteration: the noise covariance plus
            the lead-field projection of the updated ``gamma``.
        """
        dc = self.forward.dc
        n_sensors = lhat.shape[0]
        lhat_i = lhat.reshape(n_sensors, -1, dc).transpose(1, 0, 2)  # (n_sources, n_sensors, dc)
        x = gamma @ (lhat.T @ ytilde).reshape(-1, dc, ytilde.shape[1])  # X_i = Gamma_i L_i' y
        z = lhat_i.transpose(0, 2, 1) @ lhat_i  # Z_i = L_i' L_i
        gamma = GAMMA_UPDATES[self.solver.gamma_update](z, x)
        lead_field = self.forward.whitened_lead_field
        lead_field_i = lead_field.reshape(n_sensors, -1, dc).transpose(1, 0, 2)
        # sum_i L_i Gamma_i L_i' as the single product (L_1 Gamma_1, L_2 Gamma_2, ...) L'
        lg = (lead_field_i @ gamma).transpose(1, 0, 2).reshape(n_sensors, -1)
        return gamma, self.forward.whitened_noise_covariance + lg @ lead_field.T

    def run(
            self,
            data: RegressionData,
            history: ChampLassoHistory,
            verbose: bool = False,
    ) -> None:
        """Run the alternating FASTA/Champagne optimization.

        Leaves ``theta``, ``Gamma`` and ``Sigma_b`` populated and records the
        requested per-iteration quantities into ``history``.
        """
        logger = logging.getLogger(__name__)
        alpha = float(self.solver.alpha)
        self._initialize(data)
        if alpha == 0.0:
            self._solve(data, self.theta, n_iterc=_N_ITERC_WARM)

        if self.forward.space:
            def g_funct(x): return g_group(x, alpha)
            def prox_g(x, t): return proxg_group(x, alpha * t)
        else:
            def g_funct(x): return g(x, alpha)
            def prox_g(x, t): return shrink(x, alpha * t)

        theta = self.theta
        myname = current_process().name

        if verbose:
            iter_o = tqdm(range(self.solver.n_iter))
        else:
            iter_o = range(self.solver.n_iter)

        # The objective is expensive to evaluate, so skip it when it would only
        # be discarded (e.g. cross-validation folds, which use store=())
        debug = logger.isEnabledFor(logging.DEBUG)
        logger.debug('process:iteration \t objective value \t %% change')
        for i in iter_o:
            funct, grad_funct = self._construct_f(data)
            if debug:
                logger.debug(f"Before FASTA:{funct(self.theta)}")
            Theta = Fasta(funct, g_funct, grad_funct, prox_g, n_iter=self.solver.n_iterf)
            Theta.learn(theta)

            change = self._relative_change(theta, Theta.coefs_)
            theta = Theta.coefs_
            self.theta = theta
            history.record(relative_change=change, theta=theta)
            if debug:
                logger.debug(f"After FASTA: {funct(self.theta)}")

            if change < self.solver.tol:
                break

            self._solve(data, theta)
            if debug or 'objective' in history.store:
                objective, _ = _evaluate_objective(self.forward, self.theta, self.Sigma_b, data)
                history.record(objective=objective)
                logger.debug(f'{myname}:{i} \t {objective} \t {change * 100}')
            history.record(gamma=self.Gamma, sigma_b=self.Sigma_b)

    def _construct_f(self, data: RegressionData) -> tuple[ObjectiveFunction, GradientFunction]:
        """Build the smooth objective and gradient passed to FASTA.

        Parameters
        ----------
        data
            Whitened regression data.
        """
        leadfields = []
        bEs = []
        bbts = []
        inv_sqrt = {i_segment: _inv_sqrtm(sigma_b) for i_segment, sigma_b in self.Sigma_b.items()}
        for i, (i_segment, _, _) in enumerate(data.blocks):
            Linv = inv_sqrt[i_segment]
            leadfields.append(np.dot(Linv, self.forward.whitened_lead_field))
            bEs.append(np.dot(Linv, data.bE[i]))
            bbts.append(np.trace(np.dot(Linv, np.dot(Linv, data.bbt[i]).T)))

        def f(L, x, bbt, bE, EtE):
            Lx = np.dot(L, x)
            y = bbt - 2 * np.sum(bE * Lx) + np.sum(Lx * np.dot(Lx, EtE))
            return 0.5 * y

        def gradf(L, x, bE, EtE):
            y = bE - np.dot(np.dot(L, x), EtE)
            return -np.dot(L.T, y)

        def funct(x):
            fval = 0.0
            for i in range(len(data)):
                fval = fval + f(leadfields[i], x, bbts[i], bEs[i], data.EtE[i])
            return fval

        def grad_funct(x):
            grad = gradf(leadfields[0], x, bEs[0], data.EtE[0]).astype(np.float64)
            for i in range(1, len(data)):
                grad += gradf(leadfields[i], x, bEs[i], data.EtE[i])
            return grad

        return funct, grad_funct

    def gradient(self, data: RegressionData) -> FloatArray:
        """Per-source gradient magnitude of the data-fit term at the zero estimate.

        Runs an unregularized warm covariance solve and returns the magnitude of
        the smooth objective's gradient at ``theta = 0``, used to calibrate the
        automatic regularization grid. Independent of ``alpha``.
        """
        self._initialize(data)
        self._solve(data, self.theta, n_iterc=_N_ITERC_WARM)
        _, grad_funct = self._construct_f(data)
        x = grad_funct(self.theta)
        if self.forward.space:
            x = x.reshape(-1, self.forward.dc, x.shape[1])
            return np.linalg.norm(x, axis=1)
        return np.abs(x)

    @staticmethod
    def _relative_change(theta0: FloatArray, theta1: FloatArray) -> float:
        diff = theta1 - theta0
        num = diff ** 2
        den = theta0 ** 2
        if den.sum() <= 0:
            return np.inf
        else:
            return sqrt(num.sum() / den.sum())


@dataclass(frozen=True, repr=False)
class ChampLassoFit(SolverFit):
    """Fitted state produced by :class:`ChampLasso`.

    Parameters
    ----------
    theta
        Coefficients of the TRFs over the Gaussian basis atoms, shape
        ``(n_components, n_coefficients)`` with one column per basis atom and
        stimulus channel (see :attr:`TRFDesign.n_coefficients`), and one row per
        source and orientation, or per :class:`~ncrf.SourceBasis` atom and
        orientation (see :attr:`ForwardModel.n_components`). This is not
        the response function itself: the covariates were projected onto the
        basis before fitting, so the TRF is recovered by multiplying the
        coefficients with the basis. Use :attr:`ncrf.NCRF.h` (or
        :attr:`ncrf.NCRF.h_scaled` for original stimulus units) to get the
        expanded response functions.
    history
        Per-iteration record of the quantities selected with ``ChampLasso(store=...)``.
    gamma
        Per-segment source covariance estimates, keyed by the index of the data
        segment (see :attr:`RegressionData.blocks`), each an array of shape
        ``(n_sources, dc, dc)`` holding the covariance of every source's
        orientation components (``dc`` is 1 for fixed orientation). With a
        :class:`~ncrf.SourceBasis`, the atoms take the place of the sources.
    sigma_b
        Per-segment estimates of the sensor covariance of the whitened data under
        the model, keyed like ``gamma``, i.e. the whitened noise covariance plus
        the lead field projection of ``gamma``. These weight the residual of the
        same segment in :meth:`score`.
    n_samples
        Number of training samples of each segment, keyed like ``gamma``; the
        weights of :attr:`sigma_b_pooled`.
    """

    history: ChampLassoHistory
    gamma: dict[int, FloatArray]
    sigma_b: dict[int, FloatArray]
    n_samples: dict[int, int]

    @cached_property
    def sigma_b_pooled(self) -> FloatArray:
        """Sensor covariance for segments the model was not fit on, i.e., :attr:`~ChampLassoFit.sigma_b` averaged over the training samples.

        If trials are draws from one population, each with its own source
        covariances, the data of a new trial has the average of their
        covariances, weighted here by each segment's number of training samples.
        Computed when :meth:`score` first needs it.
        """
        return sum(n * self.sigma_b[i] for i, n in self.n_samples.items()) / sum(self.n_samples.values())

    def __repr__(self) -> str:
        return f"<{type(self).__name__}: {_theta_repr(self.theta)}, {_count_repr(self.history.n_iterations, 'iteration')}, {_count_repr(len(self.sigma_b), 'segment')}>"

    def score(
            self,
            forward: ForwardModel,
            data: RegressionData,
    ) -> dict[str, float]:
        r"""ChampLasso's likelihood objective on whitened ``data``, and its residual term.

        Both scores are averaged over the samples of ``data``, and lower is
        better. For a sample of a segment with whitened sensor data :math:`y`
        and model prediction :math:`\hat y`, let :math:`r = y - \hat y` be the
        whitened residual and :math:`\Sigma_b` the segment's :attr:`sigma_b`:

        ``weighted_l2_error``
            The squared residual weighted by the inverse of the estimated data
            covariance, :math:`\tfrac{1}{2}\,\mathrm{tr}(\Sigma_b^{-1} r r^\top)`.
            Compared with the model metric ``l2_error``,
            :math:`\tfrac{1}{2}\,\mathrm{tr}(r r^\top)`, the residual is
            additionally scaled down in sensor directions that the model
            attributes to source activity.
        ``cross_fit``
            The weighted residual plus the log-determinant term,
            :math:`\tfrac{1}{2}\,\mathrm{tr}(\Sigma_b^{-1} r r^\top) + \tfrac{1}{2}\log\det\Sigma_b`.
            This is the Gaussian type-II likelihood cost function that Champagne
            minimizes :cite:p:`das2020neuro`, without the :math:`\ell_1` penalty
            on the TRF, which makes it comparable across values of ``alpha``. It is
            the criterion by which :class:`ChampLasso` selects ``alpha`` in
            cross-validation.

        On the training data (:attr:`NCRFFit.scores`) both reflect how well the
        final TRF and covariance estimates account for the data they were fitted
        to. On held-out data (``CVResult.scores``) the residual comes from the
        held-out window while :math:`\Sigma_b` was estimated on the training
        folds, so the scores measure how well the fitted covariance model
        generalizes. The covariances are estimated per segment; a segment the
        model was not fit on, such as a trial held out as a whole, is scored with
        :attr:`sigma_b_pooled`, the average covariance of the training segments.
        Its scores thus also reflect how the trials differ from each other, and
        are not comparable with scores of held-out parts of training segments.
        """
        sigma_b = {i: self.sigma_b[i] if i in self.sigma_b else self.sigma_b_pooled for i in data.segment_blocks}
        cross_fit, weighted_l2_error = _evaluate_objective(forward, self.theta, sigma_b, data)
        return {'cross_fit': cross_fit, 'weighted_l2_error': weighted_l2_error}


def select_by_criterion(cv_results: Sequence[CVResult], criterion: str = 'cross-fit') -> ChampLasso:
    """Pick the best solver from cross-validation results by the given criterion.

    Parameters
    ----------
    cv_results
        Results to choose from.
    criterion
        Criterion for best fit. Possible values:

        - ``'cross-fit'``: The smallest cross-fit value (default)
        - ``'l2'``: The smallest l2 error
        - ``'l2/alpha'``: The local minimum in the l2 error with the largest alpha, i.e.
          the most regularized one (and hence the smallest TRF); falls back to the
          smallest l2 error when the l2 error has no local minimum
    """
    if criterion == 'cross-fit':
        return min(cv_results, key=lambda result: result.scores['cross_fit']).solver
    elif criterion == 'l2':
        return min(cv_results, key=lambda result: result.scores['l2_error']).solver
    elif criterion == 'l2/alpha':
        results = sorted(cv_results, key=lambda result: result.solver.alpha)
        peaks, _ = find_peaks([-result.scores['l2_error'] for result in results])  # find local minima
        if len(peaks) > 0:
            # higher alpha -> smaller trf
            return max((results[peak] for peak in peaks), key=lambda result: result.solver.alpha).solver
        return min(results, key=lambda result: result.scores['l2_error']).solver
    else:
        raise ValueError(f'{criterion=}')


def _select_es_solver(cv_results: Sequence[CVResult], minimum_alpha: float) -> ChampLasso | None:
    """Return the solver at the first ES local minimum above ``minimum_alpha``."""
    results = sorted(cv_results, key=lambda result: result.solver.alpha)
    for i, result in enumerate(results[:-1]):
        if result.solver.alpha < minimum_alpha:
            continue
        if result.scores['estimation_stability'] < results[i + 1].scores['estimation_stability']:
            return result.solver
    return None


@dataclass(frozen=True)
class ChampLasso(Solver):
    """Alternating FASTA/Champagne solver for NCRF estimation.

    Parameters
    ----------
    alpha
        Regularizer parameter. A number fits one model, a sequence selects among
        an explicit grid with cross-validation, and ``'auto'`` derives and
        cross-validates a grid from the data (default). The penalty weighs
        against the average error per sample (see
        :class:`~ncrf.RegressionData`), so its meaning does not
        depend on how the data is divided into segments, or into blocks by
        cross-validation.
    n_iter
        Number of outer iterations of the algorithm.
    n_iterc
        Number of Champagne iterations within each outer iteration.
    n_iterf
        Number of FASTA iterations within each outer iteration.
    tol
        Tolerance factor deciding stopping criterion for the overall algorithm.
        Iteration stops when ``norm(trf_new - trf_old)/norm(trf_old) < tol``.
    use_es
        Refine the cross-validated ``alpha`` with the estimation stability (ES) criterion
        :cite:`limEstimationStabilityCrossValidation2016` (default ``False``): among
        the candidates with ``alpha`` equal or larger to the cross-fit winner, take the
        first local minimum of the ``estimation_stability`` score.
    store
        Which per-iteration quantities to keep in :attr:`ChampLassoFit.history`;
        any of ``'objective'``, ``'relative_change'``, ``'theta'``, ``'gamma'`` or
        ``'sigma_b'``. The two scalars (``'objective'`` and ``'relative_change'``, the
        default) are cheap; the other three retain the full trajectory and are
        correspondingly large.
    gamma_update
        Parameterization of the source covariances ``Gamma_i`` learned in the
        Champagne iterations (Wipf et al., 2010, Eq. 17): ``'full'`` (unrestricted
        ``dc x dc`` matrices, CHAMP_M; the default), ``'diagonal'`` (diagonal
        matrices, CHAMP_D) or ``'scalar'`` (a multiple of the identity, CHAMP_S).
        The restricted variants cannot represent correlations between the
        orientation components of a source. After every update, sources with
        ``trace(Gamma_i)`` below a relative tolerance of the largest are pruned
        (set to zero), the same way for all three.
    """

    alpha: AlphaArg = 'auto'
    n_iter: int = 30
    n_iterc: int = 10
    n_iterf: int = 100
    tol: float = 1e-5
    use_es: bool = False
    store: Sequence[str] = ('objective', 'relative_change')
    gamma_update: str = 'full'

    def __post_init__(self) -> None:
        # a bare string would be iterated character by character
        if isinstance(self.store, str) or not frozenset(self.store).issubset(QUANTITIES):
            raise ValueError(f"store={self.store!r}: expected a sequence with any of {QUANTITIES}")
        if not isinstance(self.gamma_update, str) or self.gamma_update not in GAMMA_UPDATES:
            raise ValueError(f"gamma_update={self.gamma_update!r}: expected one of {tuple(GAMMA_UPDATES)}")

    def __setstate__(self, state: dict[str, Any]) -> None:
        # ncrf <= 0.5 named the regularization parameter ``mu``; such a solver
        # would otherwise unpickle without an ``alpha`` attribute.
        if 'mu' in state:
            raise RuntimeError("this ChampLasso was pickled with an ncrf version that named the regularization parameter 'mu' (ncrf <= 0.5); load it with that version, or re-fit with the current version, which calls it 'alpha'")
        self.__dict__.update(state)

    def without_history(self) -> ChampLasso:
        """Disable all per-iteration storage for cross-validation folds."""
        return replace(self, store=())

    def search(
            self,
            data: RegressionData,
            cv: CrossValidation,
    ) -> tuple[ChampLasso, list[CVResult]]:
        """Resolve ``alpha``, and cross-validate unless it is a fixed number."""
        if isinstance(self.alpha, str) and self.alpha == 'auto':
            # 'auto' derives its grid with a solve on all of the data; check that
            # the folds can be formed first, rather than fail after that solve
            _fold_ranges(data, cv)
        candidates = self.candidates(data.forward, data)
        if _is_number(self.alpha):
            return candidates[0], []
        cv_results = crossvalidate(data, candidates, cv)
        # Extend before selecting, so that the estimation-stability criterion is
        # applied to the complete cross-fit search range
        extension = self._extend_grid(cv_results)
        if extension:
            cv_results.extend(crossvalidate(data, extension, cv))
        return self._select(cv_results), cv_results

    def _select(self, cv_results: Sequence[CVResult]) -> ChampLasso:
        """Select ``alpha`` by cross-fit, optionally refined by estimation stability."""
        logger = logging.getLogger(__name__)
        solver = select_by_criterion(cv_results, 'cross-fit')
        if not self.use_es:
            return solver

        if solver.alpha == max(result.solver.alpha for result in cv_results):
            logger.info(f'\nCross-validated alpha is {solver.alpha}: could not find alpha based on estimation stability criterion\nContinuing with cross-validation only.')
            return solver
        es_solver = _select_es_solver(cv_results, solver.alpha)
        if es_solver is None:
            logger.warning('\nNo ES minima found: could not find alpha based on estimation stability criterion.\nContinuing with cross-validation only.')
            return solver
        return es_solver

    def _extend_grid(
            self,
            cv_results: Sequence[CVResult],
    ) -> tuple[ChampLasso, ...]:
        """Return one additional decade when the cross-fit winner is on a grid boundary."""
        logger = logging.getLogger(__name__)
        best = select_by_criterion(cv_results, 'cross-fit')
        alphas = [result.solver.alpha for result in cv_results]
        if best.alpha == min(alphas):
            if best.alpha == 0.0:
                return ()  # cannot extend below the unregularized fit
            new_alphas = np.logspace(np.log10(best.alpha) - 1, np.log10(best.alpha), 4)[:-1]
            direction = 'left'
        elif best.alpha == max(alphas):
            new_alphas = np.logspace(np.log10(best.alpha), np.log10(best.alpha) + 1, 4)[1:]
            direction = 'right'
        else:
            return ()
        logger.info(f'Best cross-fit alpha is {best.alpha}: extending range of alpha towards the {direction}')
        return tuple(replace(best, alpha=float(alpha)) for alpha in new_alphas)

    def cv_table(self, cv_results: Sequence[CVResult]) -> fmtxt.Table:
        """Summarize cross-validation scores by ``alpha``.

        Call this on the solver that was selected by :meth:`search`;
        the table marks it among the candidates it was chosen from.
        The table also warns when its ``alpha`` is at the bottom of the grid it was chosen from.

        Parameters
        ----------
        cv_results
            The results the selection was made from.
        """
        results = sorted(cv_results, key=lambda result: result.solver.alpha)
        best_alpha = {criterion: select_by_criterion(cv_results, criterion).alpha for criterion in ('cross-fit', 'l2/alpha')}

        table = fmtxt.Table('lllll')
        table.cells('alpha', 'cross-fit', 'l2-error', 'weighted l2-error', 'ES metric')
        table.midrule()
        fmt = '%.5f'
        for result in results:
            text = fmtxt.stat(result.solver.alpha, fmt=fmt)
            if result.solver == self:
                text += '*'
            table.cell(text)
            table.cell(fmtxt.stat(result.scores['cross_fit'], fmt, 1 if result.solver.alpha == best_alpha['cross-fit'] else 0, 1))
            table.cell(fmtxt.stat(result.scores['l2_error'], fmt, 1 if result.solver.alpha == best_alpha['l2/alpha'] else 0, 1))
            table.cell(fmtxt.stat(result.scores['weighted_l2_error'], fmt=fmt))
            table.cell(fmtxt.stat(result.scores['estimation_stability'], fmt=fmt))
        if self.alpha == min(result.solver.alpha for result in results):
            table.caption("Warnings: Best alpha is smallest alpha")
        return table

    def candidates(
            self,
            forward: ForwardModel,
            data: RegressionData,
    ) -> tuple[ChampLasso, ...]:
        """Resolve ``alpha`` into fixed solver configurations."""
        alpha = self.alpha
        if isinstance(alpha, str):
            if alpha != 'auto':
                raise ValueError(f"{alpha=}: expected a number, a sequence of numbers, or 'auto'")
            return self.auto_candidates(forward, data)
        if _is_number(alpha):
            values = (alpha,)
        else:
            try:
                values = tuple(alpha)
            except TypeError:
                raise TypeError(f"{alpha=}: expected a number, a sequence of numbers, or 'auto'") from None
            if not values:
                raise ValueError(f"{alpha=}: grid must contain at least one value")
            if not all(_is_number(value) for value in values):
                raise TypeError(f"{alpha=}: all grid values must be numbers")
        if any(value < 0 for value in values):
            raise ValueError(f"{alpha=}: alpha must be non-negative")
        return tuple(replace(self, alpha=float(value)) for value in values)

    def solve(
            self,
            forward: ForwardModel,
            data: RegressionData,
            *,
            verbose: bool = False,
    ) -> ChampLassoFit:
        """Estimate NCRF weights for one whitened dataset."""
        if not _is_number(self.alpha):
            raise ValueError("ChampLasso.solve() requires a fixed numeric alpha; use NCRFEstimator.fit() to resolve a grid or alpha='auto'")
        history = ChampLassoHistory(frozenset(self.store))
        state = _ChampLassoState(self, forward)
        state.run(data, history, verbose)
        return ChampLassoFit(
            theta=state.theta,
            history=history,
            gamma=state.Gamma,
            sigma_b=state.Sigma_b,
            n_samples=data.segment_n_samples,
        )

    def auto_candidates(
            self,
            forward: ForwardModel,
            data: RegressionData,
    ) -> tuple[ChampLasso, ...]:
        """Derive the standard seven-value ``alpha`` grid from the data."""
        state = _ChampLassoState(self, forward)
        gradient = state.gradient(data)
        hi = log10(np.percentile(gradient, 99.0))
        alphas = np.logspace(hi - 2, hi, 7)
        return tuple(replace(self, alpha=float(alpha)) for alpha in alphas)
