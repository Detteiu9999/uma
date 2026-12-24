"""Complete active-runner odds books and five-pool probability pricing."""
from collections import Counter
from itertools import combinations, permutations, product

import numpy as np
import pandas as pd

KINDS = ('枠連', '馬連', 'ワイド', '3連複', '馬単')


class OddsUnavailableError(ValueError):
    """The published book is not ready for production inference yet."""


def api_quotes(data, numbers, frames):
    odds = data['odds']
    single = []
    for n in numbers:
        win, place = odds.get('1', {}).get(f'{int(n):02d}'), odds.get('2', {}).get(f'{int(n):02d}')
        if win is None or place is None:
            raise ValueError('API has no active win/place price')
        single.append({'馬番': int(n), '単勝オッズ': win[0], '複勝オッズ下限': place[0], '複勝オッズ上限': place[1]})
    tables = {'tanpuku': pd.DataFrame(single)}
    for pool, key, kind, width in (('3', 'wakuren', '枠連', 2), ('4', 'umaren', '馬連', 2),
                                   ('5', 'wide', 'ワイド', 2), ('6', 'umatan', '馬単', 2), ('7', 'fuku3', '3連複', 3)):
        records = []
        for text, value in odds.get(pool, {}).items():
            if len(text) != width*2 or not text.isdigit():
                raise ValueError('Malformed API combination')
            ns = tuple(int(text[i:i+2]) for i in range(0, len(text), 2))
            prefix = '枠番' if key == 'wakuren' else '馬番'
            records.append({**{prefix+str(i+1): n for i, n in enumerate(ns)},
                            kind+'オッズ': f'{value[0]}-{value[1]}' if key == 'wide' else value[0]})
        tables[key] = pd.DataFrame(records)
    return normalize_quotes(tables, numbers, frames)


def number(value):
    try:
        out = float(str(value).replace(',', '').strip())
    except (ValueError, TypeError):
        return None
    return out if np.isfinite(out) and out >= 1 else None


def normalize_quotes(quotes, numbers, frames):
    numbers, frames = np.asarray(numbers, int), np.asarray(frames, int)
    active = set(numbers)
    if len(active) != len(numbers) or not set(frames) <= set(range(1, 9)):
        raise ValueError('Invalid active horses or frames')
    single = quotes.get('tanpuku')
    if single is None:
        raise OddsUnavailableError('Missing win/place odds')
    single = single.copy()
    single['馬番'] = pd.to_numeric(single['馬番']).astype(int)
    if single['馬番'].duplicated().any():
        raise ValueError('Duplicate win/place runner')
    single = single.set_index('馬番').reindex(numbers).reset_index()
    for col in ('単勝オッズ', '複勝オッズ下限', '複勝オッズ上限'):
        single[col] = single[col].map(number)
        if single[col].isna().any():
            raise OddsUnavailableError('Incomplete active win/place prices')
    if (single['複勝オッズ上限'] < single['複勝オッズ下限']).any():
        raise ValueError('Reversed place interval')
    out = {'tanpuku': single}
    counts = Counter(frames)
    for key, kind, width in (('wakuren', '枠連', 2), ('umaren', '馬連', 2), ('wide', 'ワイド', 2),
                             ('umatan', '馬単', 2), ('fuku3', '3連複', 3)):
        table = quotes.get(key)
        if key == 'wakuren' and (table is None or table.empty) and len(numbers) <= 8:
            continue
        if table is None or table.empty:
            raise OddsUnavailableError('Missing quoted pool: '+kind)
        prefix = '枠番' if key == 'wakuren' else '馬番'
        rows, seen = [], set()
        for record in table.to_dict('records'):
            ns = tuple(int(record[prefix+str(i+1)]) for i in range(width))
            if key != 'wakuren' and not set(ns) <= active:
                continue  # Explicit withdrawals were already removed by align_quotes.
            if key == 'wakuren' and not set(ns) <= set(counts):
                continue
            if key == 'wakuren' and ns[0] == ns[1] and counts[ns[0]] < 2:
                continue  # A withdrawal can close a formerly offered same-frame pair.
            ns = ns if key == 'umatan' else tuple(sorted(ns))
            if ns in seen or (key != 'wakuren' and len(set(ns)) != width):
                raise ValueError('Duplicate/invalid '+kind+' combination')
            price = str(record[kind+'オッズ']).replace(' ', '')
            parts = price.split('-')
            values = [number(v) for v in parts]
            if any(v is None for v in values) or (key == 'wide' and len(values) != 2):
                raise OddsUnavailableError(f'Unavailable {kind} price: {ns} ({price})')
            if key == 'wide' and values[1] < values[0]:
                raise ValueError('Reversed wide interval')
            seen.add(ns)
            rows.append({**{prefix+str(i+1): n for i, n in enumerate(ns)},
                         kind+'オッズ': f'{values[0]}-{values[1]}' if key == 'wide' else values[0]})
        expected = (set(combinations(sorted(counts), 2)) | {(f, f) for f, n in counts.items() if n >= 2}
                    if key == 'wakuren' else set(permutations(sorted(active), 2)) if key == 'umatan'
                    else set(combinations(sorted(active), width)))
        if seen != expected:
            raise OddsUnavailableError(f'Incomplete {kind} prices: {len(seen)}/{len(expected)}')
        out[key] = pd.DataFrame(rows)
    return out


def price_candidates(numbers, frames, distribution, quotes, kind=None):
    lookup = {int(n): i for i, n in enumerate(numbers)}
    records = []
    for key, name, width in (('wakuren', '枠連', 2), ('umaren', '馬連', 2), ('wide', 'ワイド', 2),
                             ('umatan', '馬単', 2), ('fuku3', '3連複', 3)):
        if kind is not None and name != kind:
            continue
        table = quotes.get(key)
        if table is None or table.empty:
            continue
        frame_prob = None
        if key == 'wakuren':
            incidence = np.eye(9)[np.asarray(frames, int)]
            exact = incidence.T@distribution.exactas@incidence
            frame_prob = exact+exact.T
            np.fill_diagonal(frame_prob, np.diag(exact))
        for row in table.to_dict('records'):
            prefix = '枠番' if key == 'wakuren' else '馬番'
            ns = tuple(int(row[prefix+str(i+1)]) for i in range(width))
            if key == 'wakuren':
                p = float(frame_prob[ns])
                combo = f'枠{ns[0]}-枠{ns[1]}'
            else:
                indices = tuple(lookup[n] for n in ns)
                if key == 'umaren':
                    p = distribution.quinella(*indices)
                elif key == 'wide':
                    p = distribution.wide(*indices)
                elif key == 'umatan':
                    p = distribution.exacta(*indices)
                else:
                    p = distribution.trio(*indices)
                combo = ('→' if key == 'umatan' else '-').join(map(str, ns))
            odds = float(str(row[name+'オッズ']).split('-')[0])
            ev = p*odds
            if p < .015 or ev < 1.05 or ev > 1.5 or (name == '枠連' and odds < 10) or odds > 100:
                continue
            records.append({'式別': name, '買い目': combo, '的中確率(推定)': p, 'オッズ': odds,
                            '期待値': ev, 'score': (.95*ev-1)/max(.95*odds-1, 1e-9)})
    return records


def better_equivalent_quote(bet, numbers, frames, quotes):
    if bet['式別'] not in ('枠連', '馬連'):
        return dict(bet)
    frame_of = dict(zip(map(int, numbers), map(int, frames)))
    if bet['式別'] == '枠連':
        a, b = (int(v.replace('枠', '')) for v in bet['買い目'].split('-'))
        left = [n for n, f in frame_of.items() if f == a]
        right = [n for n, f in frame_of.items() if f == b]
        pairs = list(combinations(left, 2)) if a == b else list(product(left, right))
        if len(pairs) != 1:
            return dict(bet)
        pair, frame_pair = tuple(sorted(pairs[0])), tuple(sorted((a, b)))
    else:
        pair = tuple(sorted(map(int, bet['買い目'].split('-'))))
        frame_pair = tuple(sorted(frame_of[n] for n in pair))
        possible = [tuple(sorted((a, b))) for a, b in combinations(frame_of, 2)
                    if tuple(sorted((frame_of[a], frame_of[b]))) == frame_pair]
        if possible != [pair]:
            return dict(bet)
    result = dict(bet)
    result['元の式別'], result['元の買い目'] = bet['式別'], bet['買い目']
    for name, key, prefix, ns in (('馬連', 'umaren', '馬番', pair), ('枠連', 'wakuren', '枠番', frame_pair)):
        table = quotes.get(key)
        if table is None or table.empty:
            continue
        prices = table.loc[(table[prefix+'1'] == ns[0]) & (table[prefix+'2'] == ns[1]), name+'オッズ']
        if len(prices) == 1 and float(prices.iloc[0]) > result['オッズ']:
            result.update({'式別': name, '買い目': '-'.join(map(str, ns)) if name == '馬連' else f'枠{ns[0]}-枠{ns[1]}',
                           'オッズ': float(prices.iloc[0])})
    result['期待値'] = result['的中確率(推定)']*result['オッズ']
    return result


def event_probability(distribution, kind, combo, numbers, frames):
    if kind == '枠連':
        a, b = map(lambda n: int(n.replace('枠', '')), combo.split('-'))
        incidence = np.eye(9)[np.asarray(frames, int)]
        exact = incidence.T@distribution.exactas@incidence
        return float(exact[a, b]+(exact[b, a] if a != b else 0.))
    lookup = {int(n): i for i, n in enumerate(numbers)}
    indices = tuple(lookup[int(n)] for n in combo.split('-'))
    if kind == '馬連':
        return distribution.quinella(*indices)
    if kind == '3連複':
        return distribution.trio(*indices)
    if kind == 'ワイド':
        return distribution.wide(*indices)
    raise ValueError('Unsupported balanced event')


def balanced_wide_candidate(numbers, frames, speed, cross, quotes, policy):
    table = quotes['wide']
    records = []
    for row in table.to_dict('records'):
        combo = f"{int(row['馬番1'])}-{int(row['馬番2'])}"
        p = .5*event_probability(speed, 'ワイド', combo, numbers, frames)+.5*event_probability(cross, 'ワイド', combo, numbers, frames)
        odds = float(str(row['ワイドオッズ']).split('-')[0])
        ev = p*odds
        if p < policy['min_probability'] or ev < policy['min_ev'] or ev > policy['max_ev'] or odds > policy['max_odds']:
            continue
        records.append({'式別': 'ワイド', '買い目': combo, '的中確率(推定)': p, 'オッズ': odds,
            '期待値': ev, 'score': (.95*ev-1)/max(.95*odds-1, 1e-9), 'allocation_type': 'ワイド',
            'source_family': policy['family'], 'stake_yen': 500})
    return min(records, key=lambda b: (-b['score'], -b['期待値'], tuple(map(int, b['買い目'].split('-'))))) if records else None
