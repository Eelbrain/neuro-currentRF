"""End-to-end tests for the public ``fit_ncrf()`` workflow and model outputs."""

# Author: Proloy Das <email:proloyd94@gmail.com>
# License: BSD (3-clause)
import pickle

from eelbrain import set_time, set_tmin, split_data
import numpy as np
import pytest

from ncrf import ChampLasso, fit_ncrf, NCRF, NCRFEstimator
from ncrf._solvers.champ_lasso import ChampLassoHistory
from ncrf.tests.fetch import load

from eelbrain import Case, Categorial, Datalist, Dataset, NDVar, concatenate
from eelbrain.testing import assert_dataobj_equal

#: Regularization of the reference fits on the 2 trials of the test data. The data
#: term of the objective is an average per sample, so this equals the 0.0019444 of
#: ncrf 0.4, whose data term was the sum of the average per trial.
ALPHA = 0.0019444 / 2


def test_champ_lasso_arguments(monkeypatch):
    """ChampLasso resolves alpha to its candidates, and rejects invalid alpha, store and gamma_update arguments."""
    for alpha, expected in [
        (0.1, (0.1,)),
        (1, (1.0,)),
        ([0.1], (0.1,)),
        ((0.1, 0.2), (0.1, 0.2)),
        (np.array([0.1, 0.2]), (0.1, 0.2)),
    ]:
        assert tuple(candidate.alpha for candidate in ChampLasso(alpha).candidates(None, None)) == expected
    for alpha in ([], 'invalid', [0.1, 'invalid']):
        with pytest.raises((TypeError, ValueError)):
            ChampLasso(alpha).candidates(None, None)
    # alpha='auto' (the default) derives its candidates from the data
    expected = (ChampLasso(0.1), ChampLasso(0.2))
    monkeypatch.setattr(ChampLasso, 'auto_candidates', lambda self, forward, data: expected)
    assert ChampLasso().candidates(None, None) == expected


@pytest.mark.parametrize('store', ['theta', ('theta', 'bogus')])
def test_champ_lasso_rejects_invalid_store(store):
    """A misspelled quantity has to be an error rather than silently storing nothing."""
    with pytest.raises(ValueError, match='store='):
        ChampLasso(alpha=0.1, store=store)


def test_champ_lasso_pickle_roundtrip_and_legacy_mu():
    solver = ChampLasso(alpha=0.1)
    assert pickle.loads(pickle.dumps(solver)) == solver
    # a solver pickled by ncrf <= 0.5 carries ``mu`` instead of ``alpha``
    legacy = ChampLasso(alpha=0.1)
    state = dict(legacy.__dict__)
    state['mu'] = state.pop('alpha')
    object.__setattr__(legacy, '__dict__', state)
    with pytest.raises(RuntimeError, match="ncrf <= 0.5"):
        pickle.loads(pickle.dumps(legacy))


@pytest.mark.parametrize('gamma_update', ['diagnol', 'Full', '', None, ['full']])
def test_champ_lasso_rejects_invalid_gamma_update(gamma_update):
    with pytest.raises(ValueError, match='gamma_update='):
        ChampLasso(alpha=0.1, gamma_update=gamma_update)


def test_champ_lasso_gamma_update_default_and_candidates():
    # a misspelled quantity has to be an error rather than silently storing nothing
    for store in ('theta', ('theta', 'bogus')):
        with pytest.raises(ValueError, match='store='):
            ChampLasso(alpha=0.1, store=store)
    for gamma_update in ('diagnol', 'Full', '', None, ['full']):
        with pytest.raises(ValueError, match='gamma_update='):
            ChampLasso(alpha=0.1, gamma_update=gamma_update)
    assert ChampLasso().gamma_update == 'full'
    # cross-validation candidates keep the setting
    candidates = ChampLasso((0.1, 0.2), gamma_update='scalar').candidates(None, None)
    assert [c.gamma_update for c in candidates] == ['scalar', 'scalar']
    assert ChampLasso(0.1, gamma_update='diagonal').without_history().gamma_update == 'diagonal'
    history = ChampLassoHistory(frozenset({'relative_change'}))
    history.record(relative_change=0.5, theta=None)
    assert history.relative_change == [0.5]
    with pytest.raises(ValueError, match='name=.relative_changes.'):
        history.record(relative_changes=0.5)


@pytest.mark.slow
def test_ncrf(monkeypatch):
    meg = load('meg').sub(time=(0, 5))
    stim = load('stim').sub(time=(0, 5))
    fwd = load('fwd_sol')
    emptyroom = load('emptyroom')

    # 1 stimulus
    result = fit_ncrf(meg, stim, fwd, emptyroom, tstop=0.2, scale='l1', alpha=ALPHA, n_iter=3, n_iterc=3, n_iterf=10, compute_explained_variance=True)
    # the fitted model is a reusable NCRF
    assert isinstance(result.model, NCRF)
    # check residual and explained var
    np.testing.assert_allclose(result.scores['explained_variance'], 0.006780584215243968, rtol=0.001)
    np.testing.assert_allclose(result.voxelwise_explained_variance.sum(), 0.0053790649440054175, rtol=0.001)
    np.testing.assert_allclose(result.scores['cross_fit'], 178.523, rtol=0.001)
    # check scaling
    stim_baseline = stim.mean()
    np.testing.assert_equal(result.model.design.stim_baseline[0], stim_baseline)
    np.testing.assert_equal(result.model.design.stim_scaling[0], (stim - stim_baseline).abs().mean())
    np.testing.assert_allclose(result.model.h.norm('time').norm('source').norm('space'), 9.240443e-10, rtol=0.001)
    # by default, objective/relative_change accumulate but trajectories are not stored
    assert len(result.solver_fit.history.objective) > 0
    assert len(result.solver_fit.history.relative_change) > 0
    assert result.solver_fit.history.theta == []
    assert result.solver_fit.history.gamma == []
    assert result.solver_fit.history.sigma_b == []

    # test persistence
    result_2 = pickle.loads(pickle.dumps(result, pickle.HIGHEST_PROTOCOL))
    assert_dataobj_equal(result_2.model.h, result.model.h)
    assert_dataobj_equal(result_2.model.h_scaled, result.model.h_scaled)
    np.testing.assert_equal(result_2.scores['cross_fit'], result.scores['cross_fit'])
    np.testing.assert_equal(result_2.model.design.basis_std, result.model.design.basis_std)
    assert result_2.execution_context == result.execution_context
    # the model alone round-trips and reproduces h
    model_2 = pickle.loads(pickle.dumps(result.model, pickle.HIGHEST_PROTOCOL))
    assert_dataobj_equal(model_2.h, result.model.h)

    # test Gaussian basis standard deviation; also opt-in trajectory storage, which is configured on the solver
    solver = ChampLasso(alpha=ALPHA, n_iter=1, n_iterc=1, n_iterf=1, store=('theta', 'gamma', 'sigma_b'))
    result = fit_ncrf(meg, stim, fwd, emptyroom, tstop=0.2, scale='spectral', solver=solver, basis_std=0.050)
    assert result.solver == solver
    assert set(result.scores) == {'explained_variance', 'l2_error', 'cross_fit', 'weighted_l2_error'}
    assert result.model.design.basis_std == 0.050
    assert len(result.solver_fit.history.theta) == 1
    assert len(result.solver_fit.history.gamma) == 1
    assert len(result.solver_fit.history.sigma_b) == 1
    assert all(theta.shape == result.model.theta.shape for theta in result.solver_fit.history.theta)

    # 2 stimuli, one of them 2-d, l2 normalization
    diff = stim.diff('time')
    stim2 = concatenate([diff.clip(0), diff.clip(max=0)], Categorial('rep', ['on', 'off']))
    result = fit_ncrf(meg, [stim, stim2], fwd, emptyroom, tstop=[0.2, 0.2], scale='l2', alpha=ALPHA, n_iter=3, n_iterc=3, n_iterf=10)
    # check scaling
    np.testing.assert_equal(result.model.design.stim_baseline[0], stim.mean())
    np.testing.assert_equal(result.model.design.stim_scaling[0], stim.std())
    np.testing.assert_allclose(result.model.h[0].norm('time').norm('source').norm('space'), 4.3177e-10, rtol=0.001)

    # 2 stimuli, different tstarts (-ve)
    diff = stim.diff('time')
    stim2 = concatenate([diff.clip(0), diff.clip(max=0)], Categorial('rep', ['on', 'off']))
    tstart = [-0.1, 0.1]
    tstop = [0.2, 0.3]
    result = fit_ncrf(meg, [stim, stim2], fwd, emptyroom, tstart=tstart, tstop=tstop, scale='l2', alpha=ALPHA, n_iter=3, n_iterc=3, n_iterf=10)

    # check residual and explained var
    np.testing.assert_allclose(result.scores['explained_variance'], 0.021405417036547858, rtol=0.001)
    np.testing.assert_allclose(result.scores['cross_fit'], 177.16340907078322, rtol=0.001)
    # check start and stop
    np.testing.assert_equal(result.model.design.tstart, tstart)
    np.testing.assert_equal(result.model.design.tstop, tstop)
    # check scaling
    np.testing.assert_equal(result.model.design.stim_baseline[0], stim.mean())
    np.testing.assert_equal(result.model.design.stim_scaling[0], stim.std())
    np.testing.assert_allclose(result.model.h[0].norm('time').norm('source').norm('space'), 7.3105016e-10, rtol=0.001)

    # cross-validation
    result = fit_ncrf(meg, stim, fwd, emptyroom, tstop=0.2, scale='l1', alpha='auto', n_iter=1, n_iterc=2, n_iterf=2)
    np.testing.assert_allclose(result.solver.alpha, 0.020424 / 2, rtol=0.001)
    result.cv_info()

    # test without multiprocessing
    result_no_mp = fit_ncrf(meg, stim, fwd, emptyroom, tstop=0.2, scale='l1', alpha='auto', n_iter=1, n_iterc=2, n_iterf=2, n_workers=0)
    assert_dataobj_equal(result_no_mp.model.h, result.model.h)

    # validate sets the length of the default validation windows, and can not be combined with a Splits object
    datas, cvs = [], []
    monkeypatch.setattr(NCRFEstimator, 'fit', lambda self, data, solver, cv, **kwargs: (datas.append(data), cvs.append(cv)))
    fit_ncrf(meg, stim, fwd, emptyroom, tstop=0.2, validate=0.1)
    assert cvs[0].validate == 0.1
    n = len(meg.time)
    splits = split_data(np.array([[0, n], [n, 2 * n]]), partitions=3, test=0)
    with pytest.raises(ValueError, match="the Splits object defines its own validation sets"):
        fit_ncrf(meg, stim, fwd, emptyroom, tstop=0.2, n_splits=splits, validate=0.1)

    # meg and stim can be names of items in a Dataset
    fit_ncrf(meg, [stim, stim2], fwd, emptyroom, tstop=0.2)
    fit_ncrf('meg', ['stim', 'stim2'], fwd, emptyroom, tstop=0.2, data=Dataset({'meg': meg, 'stim': stim, 'stim2': stim2}))
    assert datas[-1].design.stim_names == ['stim', 'stim2']
    for (y, x), (y_ref, x_ref) in zip(datas[-1], datas[-2]):
        np.testing.assert_array_equal(y, y_ref)
        np.testing.assert_array_equal(x, x_ref)

    # trials of unequal length are lists, with one list of trials for each predictor (as in eelbrain.boosting)
    meg_trials = [meg[0], meg[1].sub(time=(0, 4))]
    stim_trials, stim2_trials = ([x[0], x[1].sub(time=(0, 4))] for x in (stim, stim2))
    fit_ncrf(meg_trials, [stim_trials, stim2_trials], fwd, emptyroom, tstop=0.2, scale=None)
    assert datas[-1].design.stim_names == [stim.name, stim2.name]
    n_lags = round(0.2 / meg.time.tstep)
    assert list(datas[-1].segment_n_samples.values()) == [len(y.time) - n_lags + 1 for y in meg_trials]
    # a single predictor is a list with one item, or a Datalist
    for x in ([stim_trials], Datalist(stim_trials)):
        fit_ncrf(meg_trials, x, fwd, emptyroom, tstop=0.2, scale=None)
        assert datas[-1].design.stim_names == [stim.name]
        assert len(datas[-1].segment_n_samples) == 2
    # one item per trial is not the layout of the predictors
    with pytest.raises(ValueError, match="not all predictors have the same time dimension and cases"):
        fit_ncrf(meg_trials, [[stim_trials[0], stim2_trials[0]], [stim_trials[1], stim2_trials[1]]], fwd, emptyroom, tstop=0.2)


@pytest.mark.slow
def test_ncrf_rank_deficient_noise():
    """Data and noise with a sensor direction removed (as by ICA) are fit in the remaining subspace."""
    meg = load('meg').sub(time=(0, 5))
    stim = load('stim').sub(time=(0, 5))
    fwd = load('fwd_sol')
    emptyroom = load('emptyroom')

    rng = np.random.RandomState(0)
    u = rng.normal(size=len(meg.sensor))
    u /= np.linalg.norm(u)
    projector = np.eye(len(u)) - np.outer(u, u)
    meg = NDVar(np.einsum('ij,cjt->cit', projector, meg.get_data(('case', 'sensor', 'time'))), (Case, meg.sensor, meg.time))
    emptyroom = NDVar(np.dot(projector, emptyroom.get_data(('sensor', 'time'))), (emptyroom.sensor, emptyroom.time))

    result = fit_ncrf(meg, stim, fwd, emptyroom, tstop=0.2, scale='l1', alpha=ALPHA, n_iter=1, n_iterc=1, n_iterf=5)
    forward = result.model.forward
    assert forward.rank == len(u) - 1
    assert forward.whitening_filter.shape == (len(u) - 1, len(u))
    # the removed direction is invisible to the whitened space (relative to the filter's scale, which is 1/Tesla)
    assert (np.abs(np.dot(forward.whitening_filter, u)) / np.linalg.norm(forward.whitening_filter, axis=1) < 1e-8).all()
    assert np.isfinite(result.scores['explained_variance'])
    assert np.isfinite(result.model.h.x).all()


def test_ncrf_shifted_nonzero_lags():
    meg = load('meg').sub(case=0)
    stim = load('stim').sub(case=0)
    fwd = load('fwd_sol')
    emptyroom = load('emptyroom')

    # Use a short interior excerpt so the shifted windows below can extend by
    # ``shift`` without running past the available test data.
    tstep = meg.get_dim('time').tstep
    segment_start = 20 * tstep
    shift = 5 * tstep
    lag_stop = 10 * tstep
    segment_stop = segment_start + 75 * tstep

    # Baseline fit: predictor and MEG share the same 75-sample window, and the
    # model estimates lags from 0 to ``lag_stop``.
    stim_segment = set_tmin(stim.sub(time=(segment_start, segment_stop)), 0)
    meg_0 = set_time(set_tmin(meg, -segment_start), stim_segment)

    # Positive lag fit: include ``shift`` extra predictor samples at the end.
    # After dropping the first ``shift`` invalid design rows, this uses the same
    # predictor and MEG samples as the baseline fit.
    stim_positive = set_tmin(stim.sub(time=(segment_start, segment_stop + shift)), 0)
    meg_positive = set_time(set_tmin(meg, shift - segment_start), stim_positive)

    # Negative lag fit: keep the predictor window fixed and shift the MEG labels.
    # After dropping the last ``shift`` invalid design rows, the remaining rows
    # use the same predictor and MEG samples as the baseline fit.
    meg_negative = set_time(set_tmin(meg, -shift - segment_start), stim_segment)

    # Guard the test setup itself: all three fits should differ only in the
    # time labels/lag windows, not in the effective numeric samples.
    lag_samples = int(round(lag_stop / tstep))
    shift_samples = int(round(shift / tstep))
    np.testing.assert_array_equal(stim_positive.x[:-shift_samples], stim_segment.x)
    np.testing.assert_array_equal(meg_positive.x[:, lag_samples + shift_samples:], meg_0.x[:, lag_samples:])
    np.testing.assert_array_equal(meg_negative.x[:, shift_samples:-shift_samples], meg_0.x[:, lag_samples:])

    fit_kwargs = dict(
        alpha=0.001,
        tol=0,
        verbose=False,
        n_iter=1,
        n_iterc=1,
        n_iterf=5,
        scale=None,
    )
    result_0 = fit_ncrf(
        meg_0, stim_segment, fwd, emptyroom, tstart=0, tstop=lag_stop, **fit_kwargs,
    )
    result_positive = fit_ncrf(
        meg_positive, stim_positive, fwd, emptyroom, tstart=shift,
        tstop=lag_stop + shift, **fit_kwargs,
    )
    result_negative = fit_ncrf(
        meg_negative, stim_segment, fwd, emptyroom, tstart=-shift,
        tstop=lag_stop - shift, **fit_kwargs,
    )

    assert np.linalg.norm(result_0.model.theta) > 0
    for result_shifted in (result_positive, result_negative):
        np.testing.assert_allclose(result_shifted.model.theta, result_0.model.theta)
        np.testing.assert_allclose(result_shifted.scores['cross_fit'], result_0.scores['cross_fit'])
        np.testing.assert_allclose(result_shifted.scores['explained_variance'], result_0.scores['explained_variance'])


@pytest.mark.slow
def test_ncrf_gamma_update():
    """Each gamma parameterization fits, and its source covariances have the restricted structure."""
    meg = load('meg').sub(time=(0, 5))
    stim = load('stim').sub(time=(0, 5))
    fwd = load('fwd_sol')
    emptyroom = load('emptyroom')
    kwargs = {'tstop': 0.2, 'scale': 'l1', 'alpha': ALPHA, 'n_iter': 2, 'n_iterc': 3, 'n_iterf': 10}

    h = {}
    for gamma_update in ('full', 'diagonal', 'scalar'):
        solver = ChampLasso(
            alpha=kwargs['alpha'], n_iter=kwargs['n_iter'], n_iterc=kwargs['n_iterc'], n_iterf=kwargs['n_iterf'],
            tol=1e-3, store=('objective', 'gamma'), gamma_update=gamma_update,
        )
        result = fit_ncrf(meg, stim, fwd, emptyroom, **kwargs, solver=solver)
        assert np.isfinite(result.scores['explained_variance'])
        assert np.isfinite(result.model.h.x).all()
        h[gamma_update] = result.model.h.x
        gammas = result.solver_fit.history.gamma[-1]
        for gamma in gammas.values():
            dc = gamma.shape[1]
            assert dc > 1  # free-orientation test data, so the variants differ
            np.testing.assert_allclose(gamma, gamma.transpose(0, 2, 1))
            if gamma_update == 'diagonal':
                np.testing.assert_array_equal(gamma[:, ~np.eye(dc, dtype=bool)], 0)
            elif gamma_update == 'scalar':
                np.testing.assert_array_equal(gamma, gamma[:, :1, :1] * np.eye(dc))
            else:
                assert np.abs(gamma[:, ~np.eye(dc, dtype=bool)]).max() > 0

        # the fit_ncrf() keyword is equivalent to configuring the solver
        result_kw = fit_ncrf(meg, stim, fwd, emptyroom, **kwargs, tol=1e-3, gamma_update=gamma_update)
        np.testing.assert_array_equal(result_kw.model.h.x, h[gamma_update])

    # TRF values are ~1e-13, so compare relative to scale rather than with allclose's absolute tolerance
    for variant in ('diagonal', 'scalar'):
        assert np.linalg.norm(h[variant] - h['full']) > 1e-3 * np.linalg.norm(h['full'])
