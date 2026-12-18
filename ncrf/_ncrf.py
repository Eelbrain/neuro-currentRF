"""High-level orchestration for preparing inputs and fitting an NCRF model.

This module is the public entrypoint for the library. It prepares
:class:`RegressionData` from the inputs, and then delegates candidate selection
and fitting to :class:`NCRFEstimator`.
"""
# Authors: Proloy Das <email:proloyd94@gmail.com>
#          Christian Brodbeck <email:brodbecc@mcmaster.ca>
#          Marlies Gillis <email: >
# License: BSD (3-clause)
from __future__ import annotations

from collections.abc import Sequence

from eelbrain import Datalist, Dataset, NDVar, Splits

from ._crossvalidation import CrossValidation
from ._data import RegressionData
from ._model import NCRFEstimator, NCRFFit
from ._solvers import ChampLasso, Solver
from ._source_basis import ScalingArg, SourceBasis
from ._typing import MuArg, NoiseArg, ScaleArg


def fit_ncrf(
        meg: NDVar | list[NDVar] | str,
        stim: NDVar | Datalist | str | Sequence[NDVar | list[NDVar] | str],
        lead_field: NDVar,
        noise: NoiseArg,
        tstart: float | Sequence[float] = 0,
        tstop: float | Sequence[float] = 0.5,
        basis_stride: int = 1,
        n_iter: int = 10,
        n_iterc: int = 10,
        n_iterf: int = 100,
        scale: ScaleArg = 'spectral',
        mu: MuArg = 'auto',
        tol: float = 1e-3,
        verbose: bool = False,
        n_splits: int | Splits = 3,
        n_workers: int | None = None,
        validate: float | None = None,
        use_ES: bool = False,
        basis_std: float = 0.0085,
        solver: Solver | None = None,
        source_basis_std: float | None = None,
        source_basis_stride: int = 1,
        source_basis_scaling: ScalingArg = None,
        compute_explained_variance: bool = False,
        gamma_update: str = 'full',
        data: Dataset | None = None,
) -> NCRFFit:
    r"""One shot function for cortical TRF localization.

    Estimate both TRFs and source variance from the observed MEG data by solving
    the Bayesian optimization problem mentioned in :cite:p:`das2020neuro`.

    Parameters
    ----------
    meg
        Observed data. A single contiguous segment can be passed as an
        :class:`eelbrain.NDVar` with ``sensor`` and ``time`` dimensions, equal-length
        trials can be packed into an NDVar with a ``case`` dimension, and unequal-length
        trials can be supplied as a :class:`list` of :class:`eelbrain.NDVar`.
    stim
        Predictors, matching the layout of ``meg`` in trials and case/time axis.
        With ``meg=[meg_trial_1, meg_trial_2, ...]``, use
        ``stim=[[stim_1_trial_1, stim_1_trial_2]]`` or
        ``stim=[[stim_1_trial_1, stim_1_trial_2, ...], [stim_2_trial_1, ...], ...]``.
    lead_field
        Forward solution a.k.a. lead-field matrix.
    noise
        Empty-room noise covariance, either directly as :class:`mne.Covariance` or as
        an :class:`eelbrain.NDVar` from which a covariance will be estimated. Channels
        are matched by name: the noise channels must be a subset of the lead field's
        channels, and the ``meg`` channels must in turn be covered by the noise; the
        model is fit on the ``meg`` channels.
    tstart
        Start of the TRF in seconds. A scalar applies to all predictors; a sequence
        specifies one start time per predictor.
    tstop
        Stop of the TRF in seconds (exclusive, like ``tstop`` of an
        :class:`eelbrain.UTS`; see :func:`eelbrain.trf.lag_window`). A scalar
        applies to all predictors; a sequence specifies one stop time per predictor.
    basis_stride
        Spacing between neighboring Gabor atoms, in samples: with the default of
        ``1`` the atoms are one sample apart, and larger values make the basis
        sparser. ``basis_stride > 2`` should be used with caution.
    n_iter
        Number of outer iterations of the algorithm, by default set to 10.
    n_iterc
        Number of Champagne iterations within each outer iteration, by default set to 10.
    n_iterf
        Number of FASTA iterations within each outer iteration, by default set to 100.
    scale
        Normalization applied before model fitting: each predictor's mean is
        subtracted, and the covariates are divided by the ``'l2'`` (standard
        deviation of ``stim``), ``'l1'`` (mean absolute deviation of ``stim``) or
        ``'spectral'`` (spectral norm of the covariates per sample, which equalizes
        covariate scales across predictor variables; the default) scale. Use
        ``None`` to leave the covariates on their raw scale.
        :attr:`~ncrf.NCRF.h` undoes the scaling, whichever one is used
        (:attr:`~ncrf.NCRF.h_normalized` keeps it).
    mu
        Choice of regularizer parameters. Pass a single value to fit one model, a
        sequence to cross-validate over an explicit grid, or ``'auto'`` to derive a
        search range from the data. The penalty weighs against the average error
        per sample. To reproduce a fixed ``mu`` from ncrf 0.4 on data with
        several trials of equal length, divide it by the number of trials.
    tol
        Tolerance factor deciding stopping criterion for the overall algorithm. The iterations
        are stooped when ``norm(trf_new - trf_old)/norm(trf_old) < tol`` condition is met.
        By default ``tol=1e-3``.
    verbose
        If True prints intermediate results, by default False.
    n_splits
        Number of cross-validation folds (default 3): the last ``n_splits``
        windows of every segment are held out one at a time for validation,
        and the candidates are fit to the data preceding the window (see
        :class:`~ncrf.CrossValidation`). Alternatively, an
        :class:`eelbrain.Splits` object, e.g. one that holds out whole
        segments (``split='case'`` in :func:`eelbrain.split_data`).
    n_workers
        Number of worker processes for cross-validation. If ``None``, derive it
        from Eelbrain's ``n_workers`` setting (see :func:`eelbrain.configure`).
        Set to ``0`` to run without :mod:`multiprocessing`, for debugging.
    validate
        Length of each validation window as proportion of the samples with a
        complete lag window in each segment (default 0.05, i.e., 5%). Only
        applies when ``n_splits`` is the number of folds; a
        :class:`eelbrain.Splits` object defines its own validation sets.
    use_ES
        Use estimation stability criterion :cite:`limEstimationStabilityCrossValidation2016` to
        choose the best ``mu``. (``False`` by default, see :class:`~ncrf.ChampLasso`).
    basis_std
        Standard deviation of the Gaussian basis atoms in seconds
        (default ``0.0085``, approximately 20 ms FWHM).
        The standard deviation (std) is related to the fwmh by:
        :math:`std = fwhm / (2 * (sqrt(2 * log(2))))`.
    solver
        Solver configuration. When supplied, ``mu``, ``use_ES``, ``tol``,
        ``gamma_update`` and the iteration arguments are ignored; configure them on
        the solver. ``n_splits``, ``n_workers`` and ``validate`` still configure the
        folds a searching solver is scored on.
    source_basis_std
        Standard deviation of Gaussian atoms over the source space in meters, to
        estimate the response functions as sums of smooth, local patches of
        activity (see :class:`~ncrf.SourceBasis`). By default (``None``), they are
        estimated for each source.
    source_basis_stride
        Spacing between neighboring source basis atoms, in grid steps (see
        :meth:`~ncrf.SourceBasis.from_source`); only valid with
        ``source_basis_std``.
    source_basis_scaling
        For an MRI that is a scaled template brain (e.g., fsaverage scaled with
        :func:`mne.scale_mri`), its scale factor(s), so that
        ``source_basis_std`` is in meters of the template brain (see
        :meth:`~ncrf.SourceBasis.from_source`); only valid with
        ``source_basis_std``.
    compute_explained_variance
        Compute explained variance by source/voxel.
    gamma_update
        Parameterization of the source covariances learned in the Champagne
        iterations: ``'full'`` (unrestricted, the default), ``'diagonal'`` or
        ``'scalar'`` (see :class:`~ncrf.ChampLasso`).
    data
        If provided, ``meg`` and ``stim`` can be specified as strings for items
        in ``data``.

    Returns
    -------
    :class:`NCRFFit`
        Fit report. The fitted, reusable model is :attr:`NCRFFit.model` (an
        :class:`NCRF`); the response function is ``result.model.h``
        (in original stimulus units), and metrics for an arbitrary dataset are
        ``result.model.evaluate(data)``. Training-set metrics (``scores``,
        ``voxelwise_explained_variance``), solver state
        (``solver_fit``, including ``solver_fit.history``), and ``cv_info()``
        live on the result itself.

    Examples
    --------
    MEG data ``y`` with dimensions (case, sensor, time) and predictor ``x``
    with dimensions (case, time)::

        fit_ncrf(y, x, fwd, cov)

    ``x`` can always also have an additional predictor dimension, for example,
    if ``x`` represents a spectrogram: (case, frequency, time). The case
    dimension is optional, i.e. a single contiguous data segment is also
    accepted, but the case dimension should always match between ``y`` and
    ``x``.

    Multiple distinct predictor variables can be supplied as list; e.g., when
    modeling simultaneous responses to an attended and an unattended stimulus
    with ``x_attended`` and ``x_unattended``::

        fit_ncrf(y, [x_attended, x_unattended], fwd, cov)

    Trials of unequal length are specified as lists, with one list of trials for
    each predictor. E.g., if ``y1`` and ``y2`` are responses to stimuli ``x1`` and
    ``x2``, respectively::

        fit_ncrf([y1, y2], [[x1, x2]], fwd, cov)

    And with multiple predictors::

        fit_ncrf([y1, y2], [[x1_attended, x2_attended], [x1_unattended, x2_unattended]], fwd, cov)

    With the data in a :class:`eelbrain.Dataset`, ``meg`` and ``stim`` can be
    the names of its items::

        fit_ncrf('meg', ['attended', 'unattended'], fwd, cov, data=data)

    For complete workflows, see the gallery examples
    :ref:`Volume Source Example <sphx_glr_auto_examples_00_example-vol-src.py>`
    and
    :ref:`Surface source Example <sphx_glr_auto_examples_01_example-surf-src.py>`.

    References
    ----------
    .. bibliography::
        :cited:
    """
    if source_basis_std is None and source_basis_stride != 1:
        raise ValueError(f"{source_basis_stride=} without source_basis_std: the stride only applies to a source basis")
    if source_basis_std is None and source_basis_scaling is not None:
        raise ValueError(f"{source_basis_scaling=} without source_basis_std: the scaling only applies to a source basis")

    ds = RegressionData.from_data(meg, stim, tstart, tstop, basis_stride, scale, basis_std=basis_std, data=data)

    # the estimator trims the forward model to the noise channels, and its fit()
    # trims further to the sensors of the data
    if source_basis_std is None:
        source_basis = None
    else:
        source_basis = SourceBasis.from_source(lead_field.get_dim('source'), source_basis_std, source_basis_stride, source_basis_scaling)
    estimator = NCRFEstimator.from_lead_field(lead_field, noise, source_basis)
    if solver is None:
        solver = ChampLasso(
            mu=mu, n_iter=n_iter, n_iterc=n_iterc, n_iterf=n_iterf, tol=tol, use_es=use_ES,
            gamma_update=gamma_update,
        )

    return estimator.fit(
        ds,
        solver,
        cv=CrossValidation(n_splits, n_workers, validate),
        verbose=verbose,
        compute_explained_variance=compute_explained_variance,
    )
