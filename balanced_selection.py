"""Portable monthly gates for the audited balanced policy (no voting or network)."""
import gzip
import hashlib
import json
from pathlib import Path
import threading

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import gamma

P = '的中確率(推定)'
KINDS = ('枠連', '馬連', '3連複')
SPECS = (
    ('pool_month24', 'pool', 24, 365., 20., 'month', False),
    ('consensus_month24', 'consensus', 24, 365., 50., 'month', False),
    ('consensus_month12', 'consensus', 12, 180., 50., 'month', False),
    ('consensus_month6', 'consensus', 6, 90., 50., 'month', False),
    ('consensus_since2024', 'consensus', 24, 365., 50., 'month', True),
    ('consensus_year24', 'consensus', 24, 365., 50., 'year', False),
    ('tree_month24', 'tree', 24, 365., 50., 'month', False),
    ('bayes_month12', 'bayes', 12, 180., 50., 'month', False),
)
FEATURES = ('field_size', 'favorite_p', 'entropy', 'distance', 'going', 'turf', 'race_no')


def normalize(rows):
    data = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if data.empty:
        data = data.reindex(columns=['date', 'year', 'allocation_type', 'venue', 'hit', 'return_yen', 'stake_yen', P, 'オッズ',
                                     'speed_p', 'cross_p', 'public_p', 'mask_bits', *FEATURES])
    data['date'] = data.date.astype(str)
    data['day'] = pd.to_datetime(data.date, format='%Y%m%d')
    data['year'] = data.day.dt.year
    data['month'] = data.day.dt.strftime('%Y-%m')
    data['venue'] = data.venue.astype(str).str.zfill(2)
    for name in (P, 'オッズ', 'speed_p', 'cross_p', 'public_p', *FEATURES):
        data[name] = pd.to_numeric(data[name], errors='coerce')
    return data


def design(frame, family):
    p = np.clip(frame[P].to_numpy(float), 1e-8, 1-1e-8)
    if family == 'pool':
        values = {}
        for kind in KINDS:
            mask = frame.allocation_type.eq(kind).to_numpy(float)
            values['kind_'+kind] = mask
            values['odds_'+kind] = mask*np.log(frame['オッズ'].to_numpy(float))
    else:
        values = {'log_p': np.log(p), 'log_not_p': -np.log1p(-p)}
        for kind in KINDS:
            mask = frame.allocation_type.eq(kind).to_numpy(float)
            values['kind_'+kind] = mask
            values['odds_'+kind] = mask*np.log(frame['オッズ'].to_numpy(float))
        for name in FEATURES:
            values[name] = frame[name].to_numpy(float)
        for venue in range(1, 11):
            values[f'venue_{venue:02d}'] = frame.venue.eq(f'{venue:02d}').to_numpy(float)
        for name in ('speed_p', 'cross_p', 'public_p'):
            values[name+'_log_ratio'] = np.log(np.clip(frame[name].to_numpy(float), 1e-8, 1)/p)
    return pd.DataFrame(values, index=frame.index)


class Gate:
    def __init__(self, spec):
        self.spec = tuple(spec)

    def fit(self, frame, cutoff):
        self.cutoff = pd.Timestamp(cutoff)
        if len(frame) and frame.day.max() >= self.cutoff:
            raise ValueError('Monthly gate contains current/future labels')
        self.rows = len(frame)
        self.training_max_date = frame.date.max() if len(frame) else None
        self.fallback = len(frame) < 250
        if self.fallback:
            return self
        _, family, _, half_life, penalty, _, _ = self.spec
        weights = .5**((self.cutoff-frame.day).dt.days.to_numpy()/half_life)
        p = np.clip(frame[P].to_numpy(float), 1e-8, 1-1e-8)
        y = frame.hit.to_numpy(float)
        if family == 'bayes':
            multiplier = (8.+weights@y)/(8.+weights@p)
            self.posterior = {}
            bands = np.digitize(frame['オッズ'].to_numpy(float), [20., 40.])
            for kind in KINDS:
                mask = frame.allocation_type.eq(kind).to_numpy()
                a, rate = 8.*multiplier+weights[mask]@y[mask], 8.+weights[mask]@p[mask]
                for band in range(3):
                    keep = mask & (bands == band)
                    self.posterior[f'{kind}:{band}'] = [float(4.*a/rate+weights[keep]@y[keep]),
                                                       float(4.+weights[keep]@p[keep])]
            return self
        x = design(frame, family)
        if family == 'tree':
            dataset = lgb.Dataset(x, label=y, init_score=logit(p), weight=weights)
            self.model = lgb.train({'objective': 'binary', 'metric': 'binary_logloss', 'num_leaves': 4,
                'min_data_in_leaf': 100, 'lambda_l2': 50., 'learning_rate': .025, 'num_threads': 4,
                'verbosity': -1, 'deterministic': True, 'force_col_wise': True, 'seed': 20261114},
                dataset, num_boost_round=100)
            return self
        x = x.to_numpy(float)
        self.median = np.nanmedian(x, axis=0)
        self.median = np.where(np.isfinite(self.median), self.median, 0.)
        x = np.where(np.isfinite(x), x, self.median)
        self.mean = np.average(x, axis=0, weights=weights)
        self.scale = np.maximum(np.sqrt(np.average((x-self.mean)**2, axis=0, weights=weights)), .1)
        x = np.column_stack([np.ones(len(x)), (x-self.mean)/self.scale])
        offset, ridge = logit(p), np.r_[penalty*.1, np.full(x.shape[1]-1, penalty)]
        def objective(beta):
            z = offset+x@beta
            return (np.sum(weights*(np.logaddexp(0., z)-y*z))+.5*np.sum(ridge*beta**2),
                    x.T@(weights*(expit(z)-y))+ridge*beta)
        fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                       options={'maxiter': 500, 'ftol': 1e-11})
        if not fit.success:
            raise ValueError('Balanced calibration failed: '+fit.message)
        self.beta = fit.x
        return self

    def predict(self, frame, lower=False):
        if (frame.day < self.cutoff).any():
            raise ValueError('Prediction precedes monthly cutoff')
        p = np.clip(frame[P].to_numpy(float), 1e-8, 1-1e-8)
        if self.fallback:
            return p
        family = self.spec[1]
        if family == 'bayes':
            values = []
            for kind, band in zip(frame.allocation_type, np.digitize(frame['オッズ'].to_numpy(float), [20., 40.])):
                a, rate = self.posterior[f'{kind}:{band}']
                values.append(gamma.ppf(.25, a=a, scale=1/rate) if lower else a/rate)
            return np.clip(p*np.asarray(values), 1e-8, 1-1e-8)
        x = design(frame, family)
        if family == 'tree':
            return expit(logit(p)+self.model.predict(x, raw_score=True, num_threads=4))
        x = x.to_numpy(float)
        x = np.where(np.isfinite(x), x, self.median)
        x = np.column_stack([np.ones(len(x)), (x-self.mean)/self.scale])
        return expit(logit(p)+x@self.beta)

    def payload(self):
        value = {'spec': list(self.spec), 'cutoff': self.cutoff.strftime('%Y%m%d'), 'rows': self.rows,
                 'training_max_date': self.training_max_date, 'fallback': self.fallback}
        if self.fallback:
            return value
        if self.spec[1] == 'tree':
            value['model_text'] = self.model.model_to_string()
        elif self.spec[1] == 'bayes':
            value['posterior'] = self.posterior
        else:
            value.update({name: getattr(self, name).tolist() for name in ('median', 'mean', 'scale', 'beta')})
        return value

    @classmethod
    def restore(cls, value):
        self = cls(value['spec'])
        self.cutoff = pd.Timestamp(value['cutoff'])
        self.rows, self.training_max_date, self.fallback = value['rows'], value['training_max_date'], value['fallback']
        if not self.fallback:
            if self.spec[1] == 'tree':
                self.model = lgb.Booster(model_str=value['model_text'])
            elif self.spec[1] == 'bayes':
                self.posterior = value['posterior']
            else:
                for name in ('median', 'mean', 'scale', 'beta'):
                    setattr(self, name, np.asarray(value[name], float))
        return self


def names():
    result = ['baseline']
    for name, family, *_ in SPECS:
        result.extend([name+'_ev105', name+'_lower'] if family == 'bayes' else [name+'_ev100', name+'_ev105'])
    return result+['pool_regime12']


def build_snapshot(history, month):
    cutoff = pd.Timestamp(month[:4]+'-'+month[4:]+'-01')
    data = normalize(history)
    data = data.loc[(data.day < cutoff) & (data.year >= 2020)]
    models = {}
    for spec in SPECS:
        name, _, months, _, _, cadence, since = spec
        fit_cutoff = pd.Timestamp(cutoff.year, 1, 1) if cadence == 'year' else cutoff
        start = max(fit_cutoff-pd.DateOffset(months=months), pd.Timestamp('2020-01-01'))
        if since:
            start = max(start, pd.Timestamp('2024-01-01'))
        training = data.loc[(data.day >= start) & (data.day < fit_cutoff)]
        models[name] = Gate(spec).fit(training, fit_cutoff).payload()
    prior = data.loc[data.day >= cutoff-pd.DateOffset(months=12)]
    active = {}
    for kind in KINDS:
        g = prior.loc[prior.allocation_type == kind]
        weights = .5**((cutoff-g.day).dt.days.to_numpy()/180.)
        payout = g.return_yen.to_numpy(float)/g.stake_yen.to_numpy(float)
        roi = (100.+weights@payout)/(100.+weights.sum())
        active[kind] = bool(len(g) < 30 or roi >= 1.)
    value = {'version': 1, 'month': month, 'data_through': data.date.max() if len(data) else None,
        'training_rows': len(data), 'models': models, 'pool_active': active, 'choices': {}, 'choice_audit': []}
    if len(prior) and prior.mask_bits.isna().any():
        raise ValueError('Monthly selection requires prior-only candidate vote history')
    for kind in KINDS:
        g = prior.loc[prior.allocation_type == kind]
        selected, best, details = 'baseline', 0., []
        for i, name in enumerate(names()[1:], 1):
            bits = g.mask_bits.to_numpy(np.int64)
            keep = (bits & (1 << i)) != 0
            if keep.sum() < 50:
                continue
            profits = g.return_yen.to_numpy(float)-g.stake_yen.to_numpy(float)
            diff = pd.Series(np.where(keep, 0., -profits)).groupby(g.date.to_numpy()).sum()
            se = float(diff.std(ddof=1)*np.sqrt(len(diff))) if len(diff) > 1 else np.inf
            score = float(diff.sum()-se)
            if score > best:
                selected, best = name, score
            details.append({'policy': name, 'units': int(keep.sum()), 'score': score if np.isfinite(score) else None})
        value['choices'][kind] = selected
        value['choice_audit'].append({'kind': kind, 'chosen': selected, 'history_units': len(g),
            'history_max_date': g.date.max() if len(g) else None, 'candidates': details})
    return value


class Snapshot:
    def __init__(self, value):
        self.value = value
        self.month = value['month']
        self._prediction_lock = threading.RLock()
        self.gates = {name: Gate.restore(payload) for name, payload in value['models'].items()}
        if value['data_through'] is not None and value['data_through'] >= self.month+'01':
            raise ValueError('Monthly history includes current/future results')

    def masks(self, frame):
        frame = normalize(frame)
        if not frame.date.str.startswith(self.month).all():
            raise ValueError('Balanced snapshot and prediction month differ')
        odds = frame['オッズ'].to_numpy(float)
        out = {'baseline': np.ones(len(frame), bool)}
        for name, family, *_ in SPECS:
            p = self.gates[name].predict(frame)
            if family == 'bayes':
                out[name+'_ev105'] = p*odds >= 1.05
                out[name+'_lower'] = self.gates[name].predict(frame, lower=True)*odds >= 1.
            else:
                out[name+'_ev100'] = p*odds >= 1.
                out[name+'_ev105'] = p*odds >= 1.05
        out['pool_regime12'] = frame.allocation_type.map(self.value['pool_active']).to_numpy(bool)
        return out

    def decide(self, frame):
        frame = normalize(frame)
        with self._prediction_lock:
            masks = self.masks(frame)
        bits = sum(mask.astype(np.int64)*(1 << i) for i, mask in enumerate(masks.values()))
        keep = np.asarray([bool(masks[self.value['choices'][kind]][i]) for i, kind in enumerate(frame.allocation_type)])
        return keep, bits


def encode_rows(frame):
    cols = ['date', 'venue', 'allocation_type', P, 'オッズ', 'speed_p', 'cross_p', 'public_p', *FEATURES,
            'hit', 'return_yen', 'stake_yen', 'mask_bits', 'unit_id', 'race_code']
    data = frame.reindex(columns=cols).astype(object)
    data = data.where(pd.notna(data), None)
    return data.to_dict('records')


def json_fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


class BalancedSelector:
    def __init__(self, archive, runtime_dir):
        self.archive, self.runtime_dir = Path(archive), Path(runtime_dir)
        self.archive_sha = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.cache, self.lock = {}, threading.RLock()

    def history(self):
        with gzip.open(self.archive, 'rt', encoding='utf-8') as stream:
            values = json.load(stream)
        if values.get('version') != 1:
            raise ValueError('Unknown balanced history version')
        rows = values['rows']
        known = {row['unit_id'] for row in rows}
        for path in sorted((self.runtime_dir/'settled').glob('*.json')):
            update = json.loads(path.read_text(encoding='utf-8'))
            for row in update['rows']:
                if row['unit_id'] not in known:
                    rows.append(row)
                    known.add(row['unit_id'])
        return normalize(rows)

    def snapshot(self, month):
        from diverse_pacing import file_lock
        from winner_rank import _atomic_json
        if len(month) != 6 or not month.isdigit():
            raise ValueError('Invalid prediction month')
        key = self.archive_sha[:16]+'_'+month
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            path = self.runtime_dir/'snapshots'/(key+'.json')
            with file_lock(path.with_suffix('.lock')):
                if path.exists():
                    value = json.loads(path.read_text(encoding='utf-8'))
                    digest = value.pop('sha256')
                    if value['archive_sha256'] != self.archive_sha or json_fingerprint(value) != digest:
                        raise ValueError('Invalid balanced snapshot integrity')
                else:
                    value = build_snapshot(self.history(), month)
                    value['archive_sha256'] = self.archive_sha
                    _atomic_json(path, {**value, 'sha256': json_fingerprint(value)})
            self.cache[key] = Snapshot(value)
            return self.cache[key]


def record_outcomes(runtime_dir, race_code, prediction_date, shadow_rows, payouts):
    """Store LABELS for all pre-race base proposals, including filtered units."""
    from diverse_pacing import file_lock
    from winner_rank import _atomic_json
    if not shadow_rows:
        return
    path = Path(runtime_dir)/'settled'/f'{race_code}.json'
    with file_lock(path.with_suffix('.lock')):
        if path.exists():
            return
        rows = []
        for source in shadow_rows:
            row = dict(source)
            if row['date'] != prediction_date or row.get('model_training_cutoff', prediction_date) >= prediction_date:
                raise ValueError('Shadow proposal was not strictly out of training')
            if row['式別'] not in payouts:
                raise ValueError('Incomplete payout pools for shadow settlement')
            combo = tuple(sorted(int(n.replace('枠', '')) for n in row['買い目'].split('-')))
            matches = [int(value) for nums, value in payouts[row['式別']] if tuple(sorted(nums)) == combo]
            if len(matches) > 1:
                raise ValueError('Ambiguous shadow payout')
            row.update(hit=bool(matches), return_yen=matches[0]*5 if matches else 0, stake_yen=500)
            rows.append(row)
        _atomic_json(path, {'race_code': race_code, 'date': prediction_date, 'rows': rows,
                           'source': 'pre_race_shadow_proposals_and_confirmed_payouts'})
