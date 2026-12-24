"""Conditional-rank learning and market-joint projection, shared by train/infer."""
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import xgboost as xgb

import winner_rank_core as core
from race_distribution import RaceDistribution

EXPONENTS = (1., .85, .7)


def residuals(model, x, info):
    logm = np.log(info.market.to_numpy(float))
    values = []
    for k in (1, 2, 3):
        xx = x.assign(着順段階=np.float32(k))
        margin = logm*EXPONENTS[k-1]
        dm = xgb.DMatrix(xx, base_margin=margin, enable_categorical=True, nthread=4)
        values.append(model.predict(dm, output_margin=True)-margin)
    return np.column_stack(values)


def combine(info, fundamental_score, residual, coefficients, speed_score=None):
    starts, sizes = core.race_layout(info['URLコード'])
    logm = np.log(info.market.to_numpy(float))
    scores = []
    for k, beta in enumerate(coefficients):
        columns = [logm, fundamental_score, residual[:, k]]
        if len(beta) == 4:
            if speed_score is None:
                raise ValueError('Missing speed expert')
            columns.append(speed_score)
        scores.append(core.race_softmax(np.column_stack(columns)@np.asarray(beta), starts, sizes))
    return np.column_stack(scores)


def fit_experts(info, fundamental, residual, speed_score=None):
    groups = info['URLコード'].astype(str).to_numpy()
    starts, sizes = core.race_layout(groups)
    finish, logm = info['_finish'].to_numpy(float), np.log(info.market.to_numpy(float))
    coefficients = []
    for stage in (1, 2, 3):
        valid = np.ones(len(starts), bool)
        for k in range(1, stage+1):
            valid &= np.add.reduceat((finish == k).astype(int), starts) == 1
        keep = (finish >= stage) & np.repeat(valid, sizes)
        columns = [logm, fundamental, residual[:, stage-1]]
        if speed_score is not None:
            columns.append(speed_score)
        design = np.column_stack(columns)[keep]
        y = (finish[keep] == stage).astype(float)
        ss, nn = core.race_layout(groups[keep])
        if len(ss) < 100:
            raise ValueError('Insufficient out-of-time calibration races')
        prior = np.r_[EXPONENTS[stage-1], np.zeros(design.shape[1]-1)]

        def loss(beta):
            p = core.race_softmax(design@beta, ss, nn)
            delta = beta-prior
            return ((-np.log(np.clip(p[y == 1], 1e-15, 1)).sum()+15*(delta@delta))/len(ss),
                    (design.T@(p-y)+30*delta)/len(ss))

        bounds = [(.3, 1.8), ((-1., 2.) if speed_score is not None else (0., 2.)), (0., 2.)]
        if speed_score is not None:
            bounds.append((-1., 2.))
        fitted = minimize(loss, prior, jac=True, method='L-BFGS-B', bounds=bounds, options={'ftol': 1e-12})
        if not fitted.success:
            raise ValueError(f'Calibration failed: {fitted.message}')
        coefficients.append(fitted.x.tolist())
    return coefficients


def risk_matrix(x, info):
    starts, sizes = core.race_layout(info['URLコード'])
    finish = info['_finish'].to_numpy(float)
    frames, labels, margins, groups = [], [], [], []
    valid = np.ones(len(starts), bool)
    for stage in (1, 2, 3):
        valid &= np.add.reduceat((finish == stage).astype(int), starts) == 1
        keep = (finish >= stage) & np.repeat(valid, sizes)
        frames.append(x.loc[keep].assign(着順段階=np.float32(stage)))
        labels.append((finish[keep] == stage).astype(float))
        margins.append(np.log(info.market.to_numpy()[keep])*EXPONENTS[stage-1])
        groups.extend((info.loc[keep, 'URLコード'].astype(str)+f':{stage}').tolist())
    dm = xgb.DMatrix(pd.concat(frames, ignore_index=True), label=np.concatenate(labels),
                     base_margin=np.concatenate(margins), enable_categorical=True, nthread=8)
    _, nn = core.race_layout(groups)
    dm.set_group(nn)
    return dm


def objective(scores, data):
    nn = np.diff(data.get_uint_info('group_ptr')).astype(np.int64)
    ss = np.r_[0, np.cumsum(nn)[:-1]]
    p = core.race_softmax(scores, ss, nn)
    return p-data.get_label(), np.maximum(2*p*(1-p), 1e-6)


def project(weights, market, numbers, quotes, tolerance=1e-8, max_iterations=150):
    weights, market, numbers = np.asarray(weights, float), np.asarray(market, float), np.asarray(numbers, int)
    n = len(numbers)
    desired = RaceDistribution(weights[:, 0], stage_strengths=weights[:, 1:])
    public = RaceDistribution(market, (.85, .7))
    lookup = np.full(19, -1, int)
    lookup[numbers] = np.arange(n)
    exact, pair = np.zeros((n, n)), np.zeros((n, n))
    table = quotes['umatan']
    idx = lookup[table[['馬番1', '馬番2']].to_numpy(int)]
    q = 1/table['馬単オッズ'].to_numpy(float)
    q /= q.sum()
    exact[idx[:, 0], idx[:, 1]] = q
    table = quotes['umaren']
    idx = lookup[table[['馬番1', '馬番2']].to_numpy(int)]
    q = 1/table['馬連オッズ'].to_numpy(float)
    q /= q.sum()
    pair[idx[:, 0], idx[:, 1]], pair[idx[:, 1], idx[:, 0]] = q, q
    unordered = exact+exact.T
    ordered_prior = np.sqrt(unordered*pair)*np.divide(exact, unordered, out=np.zeros_like(exact), where=unordered > 0)
    ordered_prior /= ordered_prior.sum()
    trio = np.zeros((n, n, n))
    table = quotes['fuku3']
    idx = lookup[table[['馬番1', '馬番2', '馬番3']].to_numpy(int)]
    q = 1/table['3連複オッズ'].to_numpy(float)
    q /= q.sum()
    for perm in permutations(range(3)):
        trio[idx[:, perm[0]], idx[:, perm[1]], idx[:, perm[2]]] = q
    public_trio = sum(public.orders.transpose(perm) for perm in permutations(range(3)))
    factor = np.sqrt(np.divide(ordered_prior, public.exactas, out=np.zeros_like(exact), where=public.exactas > 0))
    prior = public.orders*np.divide(trio, public_trio, out=np.zeros_like(trio), where=public_trio > 0)*factor[:, :, None]
    valid = public.orders > 0
    if not np.isfinite(prior).all() or prior.sum() <= 0 or (prior[valid] <= 0).any():
        raise ValueError('Projection requires complete positive books')
    prior /= prior.sum()
    posterior = prior.copy()
    targets = (desired.orders.sum(axis=(1, 2)), desired.orders.sum(axis=(0, 2)), desired.orders.sum(axis=(0, 1)))
    error = np.inf
    for iteration in range(1, max_iterations+1):
        for axis, others in enumerate(((1, 2), (0, 2), (0, 1))):
            ratio = targets[axis]/np.maximum(posterior.sum(axis=others), 1e-300)
            shape = [1, 1, 1]
            shape[axis] = n
            posterior *= ratio.reshape(shape)
        error = max(float(np.max(np.abs(posterior.sum(axis=others)-target)))
                    for others, target in zip(((1, 2), (0, 2), (0, 1)), targets))
        if error < tolerance:
            break
    if not np.isfinite(posterior).all() or error >= 1e-6:
        return desired, {'fallback': True, 'iterations': iteration, 'marginal_error': error}
    return RaceDistribution.from_orders(posterior/posterior.sum()), {
        'fallback': False, 'iterations': iteration, 'marginal_error': error}
