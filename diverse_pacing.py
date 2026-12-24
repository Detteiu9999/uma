"""Persistent purchase pacing, with a frame anchor and profit-priority additions."""
from contextlib import contextmanager
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

import diverse_books as books
import winner_rank_core as core
from winner_rank import _atomic_json, JST

_LOCK_GUARD = threading.RLock()
_LOCAL_LOCKS = {}


def local_lock(path):
    key = os.path.normcase(str(Path(path).resolve()))
    with _LOCK_GUARD:
        return _LOCAL_LOCKS.setdefault(key, threading.RLock())


@contextmanager
def file_lock(path, timeout=30.):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with local_lock(path), path.open('a+b') as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        deadline = time.monotonic()+timeout
        while True:
            try:
                handle.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError('Timed out locking persistent betting state')
                time.sleep(.05)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def policy_signature(policy):
    values = {k: policy[k] for k in ('rates', 'family_by_type', 'buffer', 'window', 'race_cap')}
    if policy.get('mode') == 'profit_priority':
        values.update({k: policy[k] for k in ('mode', 'anchor_type', 'buffer_by_type')})
    if policy.get('selection') == 'adaptive_monthly_balanced':
        values.update({k: policy[k] for k in ('selection', 'excluded_venues', 'wide')})
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def initial_state(policy, year):
    return {'version': 1, 'year': year, 'policy_signature': policy_signature(policy), 'venues': {}, 'races': {}}


def ensure_state_policy(state, policy, path=None, persist=False):
    expected = policy_signature(policy)
    if state['policy_signature'] == expected:
        return state
    old_signature = state['policy_signature']
    if old_signature not in policy.get('migrate_from_signatures', []):
        raise ValueError('Unknown pacing policy migration; existing state was preserved')
    archive = None
    if persist:
        if path is None:
            raise ValueError('Persistent migration requires a state path')
        stamp = datetime.now(JST).strftime('%Y%m%d_%H%M%S_%f')
        archive = Path(path).parent/'archive'/f'{Path(path).stem}_{old_signature[:12]}_{stamp}.json'
        _atomic_json(archive, state)
    retired = set()
    for venue in state['venues'].values():
        kinds = venue['kinds']
        retired.update(set(kinds)-set(policy['rates']))
        venue['kinds'] = {k: kinds.get(k, {'credit': 0., 'history': [], 'pending_scores': []}) for k in policy['rates']}
        if policy.get('selection') == 'adaptive_monthly_balanced':
            venue.setdefault('balanced_wide_credit', 0.)
    state['policy_signature'] = expected
    state.setdefault('policy_migrations', []).append({'from_signature': old_signature, 'to_signature': expected,
        'changed_at_jst': datetime.now(JST).isoformat(), 'archive': str(archive) if archive else None,
        'retired_types': sorted(retired), 'existing_race_decisions_preserved': True,
        'existing_active_balances_preserved': True, 'retroactive_credit_topup': False})
    return state


def venue_state(state, policy, seed, code, date):
    venue = code[2:4]
    rates = policy['rates']
    if venue not in state['venues']:
        kinds = {}
        for kind in rates:
            old = seed.get('venues', {}).get(venue, {}).get(kind, {})
            history = [r for r in old.get('history', []) if str(r['date']) < date][-policy['window']:]
            kinds[kind] = {'credit': 0., 'history': history, 'pending_scores': []}
        state['venues'][venue] = {'active_date': date, 'last_race_number': 0, 'kinds': kinds}
    v = state['venues'][venue]
    if date < v['active_date']:
        raise ValueError('Out-of-order venue date')
    if date > v['active_date']:
        for kind in rates:
            k = v['kinds'][kind]
            k['history'].extend({'date': v['active_date'], 'score': s} for s in k['pending_scores'])
            k['history'] = k['history'][-policy['window']:]
            k['pending_scores'] = []
        v['active_date'], v['last_race_number'] = date, 0
    if int(code[-2:]) <= v['last_race_number']:
        raise ValueError('Out-of-order venue race; cannot consume purchase balances')
    return v


def validate_candidate(candidate, kind, policy):
    p, odds, ev = (float(candidate[c]) for c in ('的中確率(推定)', 'オッズ', '期待値'))
    if (candidate['式別'] != kind or candidate['family'] != policy['family_by_type'][kind]
            or not np.isfinite([p, odds, ev, candidate['score']]).all()
            or not .015 <= p <= 1 or not 1.05 <= ev <= 1.5 or not 1 <= odds <= 100
            or (kind == '枠連' and odds < 10) or not np.isclose(p*odds, ev, rtol=1e-9)):
        raise ValueError('Prediction candidate violates the frozen purchase policy')


def decide_profit_in_state(state, policy, seed, meta, numbers, frames, normalized_quotes):
    """Preserve the frame anchor, then add validated higher-profit opportunities."""
    date, code = str(meta['race_date']), str(meta['race_code'])
    race_id = '20'+code
    if race_id in state['races']:
        if code[2:4] in policy.get('excluded_venues', []):
            return [], dict(state['races'][race_id], bets=[], excluded_venue=True)
        return state['races'][race_id]['bets'], state['races'][race_id]
    if state['policy_signature'] != policy_signature(policy) or state['year'] != int(date[:4]):
        raise ValueError('Persistent pacing policy/year differs')
    v = venue_state(state, policy, seed, code, date)
    eligible, scores, history_dates = {}, {}, {}
    for kind, rate in policy['rates'].items():
        k = v['kinds'][kind]
        k['credit'] += rate
        history_dates[kind] = max((str(r['date']) for r in k['history']), default='')
        if history_dates[kind] and history_dates[kind] >= date:
            raise ValueError('Pace history includes same/future-day scores')
        values = [r['score'] if r['score'] is not None else -np.inf for r in k['history']]
        threshold = float(np.quantile(np.asarray(values), 1-rate, method='higher')) if values else -np.inf
        candidate = meta['best_candidates'].get(kind)
        scores[kind] = None
        if candidate is None:
            continue
        validate_candidate(candidate, kind, policy)
        score = float(candidate['score'])
        scores[kind] = score
        forced = policy['buffer_by_type'][kind] == 0 or k['credit']+1e-10 >= policy['buffer_by_type'][kind]
        if k['credit']+1e-10 >= 1 and (forced or score >= threshold):
            eligible[kind] = candidate
    selected = []
    anchor = policy['anchor_type']
    if anchor in eligible:
        selected.append((anchor, eligible[anchor]))
    extras = [(v['kinds'][k]['credit']/policy['rates'][k], float(c['score']), k, c)
              for k, c in eligible.items() if k != anchor]
    extras.sort(key=lambda r: r[:3], reverse=True)
    selected.extend((k, c) for _, _, k, c in extras[:max(0, policy['race_cap']-len(selected))])
    bets = []
    for kind, raw in selected:
        v['kinds'][kind]['credit'] -= 1.
        chosen = books.better_equivalent_quote(raw, numbers, frames, normalized_quotes)
        bets.append({'式別': chosen['式別'], '買い目': chosen['買い目'],
            '的中確率(推定)': float(chosen['的中確率(推定)']), 'オッズ': float(chosen['オッズ']),
            '期待値': float(chosen['期待値']), '備考': f'収支重視・枠連軸＋追加・元の配分={kind}',
            'allocation_type': kind, 'source_family': raw['family'], 'stake_yen': policy['stake_yen']})
    shadow_rows, wide_credit, excluded = [], None, code[2:4] in policy.get('excluded_venues', [])
    if policy.get('selection') == 'adaptive_monthly_balanced':
        balanced = meta.get('balanced')
        if not balanced or balanced.get('snapshot_month') != date[:6]:
            raise ValueError('Balanced prediction requires this month\'s portable selection snapshot')
        filtered = []
        for bet in bets:
            gate = balanced['gates'].get(bet['allocation_type'])
            if gate is None:
                raise ValueError('Missing balanced base-event gate')
            row = gate['row']
            if (bet['式別'], bet['買い目']) != (row['式別'], row['買い目']) or not np.isclose(bet['オッズ'], row['オッズ'], rtol=1e-12):
                raise ValueError('Balanced routed price differs from pre-race gate')
            shadow_rows.append(row)
            if gate['keep']:
                filtered.append(bet)
        bets = filtered
        wide_credit = v.get('balanced_wide_credit', 0.)+policy['wide']['rate']
        wide = balanced.get('wide_candidate')
        if len(bets) < policy['race_cap'] and wide_credit+1e-9 >= 1 and wide is not None:
            p, odds = float(wide['的中確率(推定)']), float(wide['オッズ'])
            if (wide['式別'] != 'ワイド' or not policy['wide']['min_probability'] <= p <= 1
                or not 1 <= odds <= policy['wide']['max_odds'] or not policy['wide']['min_ev'] <= p*odds <= policy['wide']['max_ev']):
                raise ValueError('Wide candidate violates the formal balanced line')
            wide_credit -= 1
            bets.append(dict(wide, 備考='正式バランス型・ワイド追加'))
        v['balanced_wide_credit'] = wide_credit
        if excluded:
            bets = []
    for kind in policy['rates']:
        v['kinds'][kind]['pending_scores'].append(scores[kind])
    v['last_race_number'] = int(code[-2:])
    kinds = [kind for kind, _ in selected]
    record = {'race_id': race_id, 'date': date, 'bets': bets, 'allocation_types': kinds,
        'allocation_type': kinds[0] if len(kinds) == 1 else None, 'strategy': 'profit_priority',
        'model_sha256': meta['model_sha256'], 'credit_after': {k: v['kinds'][k]['credit'] for k in policy['rates']},
        'history_max_dates': history_dates, 'candidate_scores': scores, 'stake_yen': policy['stake_yen']}
    if policy.get('selection') == 'adaptive_monthly_balanced':
        record.update(strategy='formal_balanced', shadow_base_bets=shadow_rows, wide_credit_after=wide_credit,
            excluded_venue=excluded, monthly_choices=meta['balanced']['choices'], snapshot_month=date[:6])
    state['races'][race_id] = record
    return bets, record


def decide_in_state(state, policy, seed, meta, numbers, frames, normalized_quotes):
    """Pure state transition; inputs contain predictions/prices, not results."""
    if policy.get('mode') == 'profit_priority':
        return decide_profit_in_state(state, policy, seed, meta, numbers, frames, normalized_quotes)
    date, code = str(meta['race_date']), str(meta['race_code'])
    race_id = '20'+code
    if race_id in state['races']:
        return state['races'][race_id]['bets'], state['races'][race_id]
    if state['policy_signature'] != policy_signature(policy) or state['year'] != int(date[:4]):
        raise ValueError('Persistent pacing policy/year differs')
    rates = policy['rates']
    v = venue_state(state, policy, seed, code, date)
    candidates = meta['best_candidates']
    options, scores, history_dates = [], {}, {}
    for kind, rate in rates.items():
        k = v['kinds'][kind]
        k['credit'] += rate
        history_dates[kind] = max((str(r['date']) for r in k['history']), default='')
        if history_dates[kind] and history_dates[kind] >= date:
            raise ValueError('Pace history includes same/future-day scores')
        values = [r['score'] if r['score'] is not None else -np.inf for r in k['history']]
        threshold = float(np.quantile(np.asarray(values), 1-rate, method='higher')) if values else -np.inf
        candidate = candidates.get(kind)
        score = None
        if candidate is not None:
            validate_candidate(candidate, kind, policy)
            score = float(candidate['score'])
            forced = k['credit']+1e-10 >= policy['buffer']
            if k['credit']+1e-10 >= 1 and (forced or score >= threshold):
                options.append((k['credit']/rate, score, kind, candidate))
        scores[kind] = score
    options.sort(key=lambda r: r[:3], reverse=True)
    bets, allocation_type = [], None
    if options:
        _, _, allocation_type, raw = options[0]
        v['kinds'][allocation_type]['credit'] -= 1.
        chosen = books.better_equivalent_quote(raw, numbers, frames, normalized_quotes)
        bets = [{'式別': chosen['式別'], '買い目': chosen['買い目'],
                 '的中確率(推定)': float(chosen['的中確率(推定)']), 'オッズ': float(chosen['オッズ']),
                 '期待値': float(chosen['期待値']), '備考': f'5式別配分・元の配分={allocation_type}',
                 'allocation_type': allocation_type, 'source_family': raw['family'], 'stake_yen': policy['stake_yen']}]
    for kind in rates:
        v['kinds'][kind]['pending_scores'].append(scores[kind])
    v['last_race_number'] = int(code[-2:])
    record = {'race_id': race_id, 'date': date, 'bets': bets, 'allocation_type': allocation_type,
              'model_sha256': meta['model_sha256'], 'credit_after': {k: v['kinds'][k]['credit'] for k in rates},
              'history_max_dates': history_dates, 'candidate_scores': scores, 'stake_yen': policy['stake_yen']}
    state['races'][race_id] = record
    return bets, record


class PacingBook:
    def __init__(self, base_dir, model):
        self.base_dir, self.model = Path(base_dir), model

    def decide(self, prediction, odds, race_date, persist=True):
        meta = prediction.attrs.get('winner_rank') or {}
        if meta.get('method') != 'diverse_rank' or meta.get('model_sha256') != self.model.sha256:
            raise ValueError('Pacing requires the loaded production model prediction')
        if meta.get('body_weight_fallback'):
            # 馬体重が得られず代替モデルで予測した結果は、このモデルが検証済みで持つ代替モデルのものに限る
            fallback = getattr(self.model, 'fallback', None)
            if fallback is None or meta.get('fallback_model_sha256') != fallback.sha256:
                raise ValueError('Fallback prediction does not match the loaded body-weight fallback model')
        if str(race_date) != meta['race_date']:
            raise ValueError('Official race date differs from prediction date')
        self.model.validate_prediction_date(meta['race_code'], str(race_date))
        path = self.base_dir/'suggestions/diverse_state'/f'pacing_{str(race_date)[:4]}.json'
        numbers, frames = prediction['馬番'].to_numpy(int), prediction['枠番'].to_numpy(int)
        quotes = books.normalize_quotes(odds, numbers, frames)
        with file_lock(path.with_suffix('.lock')):
            state = core.read_json(path) if path.exists() else initial_state(self.model.policy, int(str(race_date)[:4]))
            if not persist:
                state = copy.deepcopy(state)
            ensure_state_policy(state, self.model.policy, path, persist)
            race_id = '20'+str(meta['race_code'])
            decided_before = race_id in state['races']
            bets, record = decide_in_state(state, self.model.policy, self.model.seed_history, meta, numbers, frames, quotes)
            if meta.get('body_weight_fallback') and not decided_before:
                # 代替モデルで予測したことを購入枠の状態にも残す（判断済みのレースの記録は、そのときの予測のまま変えない）
                record = dict(record, body_weight_fallback=True, fallback_model_sha256=meta['fallback_model_sha256'])
                state['races'][race_id] = record
            if persist:
                _atomic_json(path, state)
            return bets, record
