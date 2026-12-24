"""Portable pre-race feature recipe used by the five-pool production model."""
import numpy as np
import pandas as pd

import winner_rank_core as core
from race_distribution import RaceDistribution

UNKNOWN = '__UNKNOWN__'
CONTEXTS = ('sire', 'sire_surface', 'sire_distance', 'bms', 'bms_surface', 'sire_bms',
            'jockey', 'jockey_venue', 'trainer', 'trainer_surface')


def clean(series):
    return series.fillna(UNKNOWN).astype(str).str.strip().replace({'': UNKNOWN, 'nan': UNKNOWN})


def context_keys(x, info, static):
    sire, bms = clean(static['父馬']), clean(static['母父馬'])
    jockey, trainer = clean(x['騎手__cat']), clean(x['調教師__cat'])
    surface = clean(x['芝orダート__cat'])
    distance = pd.to_numeric(x['距離'], errors='coerce').fillna(0).floordiv(400).astype(int).astype(str)
    venue = info['URLコード'].astype(str).str[2:4]
    return {'sire': sire, 'sire_surface': sire+'|'+surface, 'sire_distance': sire+'|'+distance,
            'bms': bms, 'bms_surface': bms+'|'+surface, 'sire_bms': sire+'|'+bms,
            'jockey': jockey, 'jockey_venue': jockey+'|'+venue,
            'trainer': trainer, 'trainer_surface': trainer+'|'+surface}


def fundamental_features(x, info, static, history):
    if history['training_max_year'] >= history['feature_year']:
        raise ValueError('History includes prediction-year outcomes')
    years = pd.to_numeric(info['URLコード'].astype(str).str[:2])+2000
    if not years.eq(history['feature_year']).all():
        raise ValueError('History snapshot is not aligned to prediction year')
    result = x.drop(columns=[c for c in x if c.startswith('市場_')]).copy()
    result['父馬__cat'], result['母父馬__cat'] = clean(static['父馬']).to_numpy(), clean(static['母父馬']).to_numpy()
    keys = context_keys(x, info, static)
    for name in CONTEXTS:
        prior = history['contexts'][name]
        rows = np.array([prior.get(key, [0.]*5) for key in keys[name]], dtype=float)
        result['履歴_'+name+'_勝率'] = (rows[:, 1]+50*history['base_win'])/(rows[:, 0]+50.)
        result['履歴_'+name+'_複勝率'] = (rows[:, 2]+50*history['base_place'])/(rows[:, 0]+50.)
        result['履歴_'+name+'_勝率残差'] = np.log((rows[:, 1]+10.)/(rows[:, 3]+10.))
        result['履歴_'+name+'_複勝残差'] = np.log((rows[:, 2]+30.)/(rows[:, 4]+30.))
        result['履歴_'+name+'_標本数'] = np.log1p(rows[:, 0])
    surprises, distances, surfaces, venues = [], [], [], []
    for prefix in core.base.PAST_PREFIXES:
        field = pd.to_numeric(x[prefix+'_頭数'], errors='coerce').to_numpy(float)
        finish = pd.to_numeric(x[prefix+'_着順'], errors='coerce').to_numpy(float)
        popularity = pd.to_numeric(x[prefix+'_人気'], errors='coerce').to_numpy(float)
        valid = (field > 1) & (finish >= 1) & (finish <= field) & (popularity >= 1) & (popularity <= field)
        surprises.append(np.where(valid, (popularity-finish)/np.maximum(field, 1), np.nan))
        distances.append(pd.to_numeric(x[prefix+'_距離'], errors='coerce').to_numpy(float))
        surfaces.append(pd.to_numeric(x[prefix+'_同トラック'], errors='coerce').to_numpy(float))
        venues.append(pd.to_numeric(x[prefix+'_同競馬場'], errors='coerce').to_numpy(float))
    surprise, distance = np.column_stack(surprises), np.column_stack(distances)
    valid = np.isfinite(surprise)
    recency = .65**np.arange(len(core.base.PAST_PREFIXES))
    gap = np.abs(distance-x['距離'].to_numpy(float)[:, None])
    for name, weights in [('全体', np.ones_like(surprise)), ('距離', np.exp(-gap/400.)),
                          ('トラック', np.column_stack(surfaces)), ('競馬場', np.column_stack(venues))]:
        w = np.where(valid, np.nan_to_num(weights)*recency, 0.)
        result['過去人気残差_'+name] = (np.nan_to_num(surprise)*w).sum(axis=1)/(2.+w.sum(axis=1))
    result['過去人気残差_履歴数'] = valid.sum(axis=1)
    diff = (distance-x['距離'].to_numpy(float)[:, None])/1000.
    w = valid*recency
    result['距離適性_残差傾き'] = np.nansum(w*diff*surprise, axis=1)/(1.+np.nansum(w*diff**2, axis=1))
    groups = info['URLコード']
    result['相手_速度分散'] = result['スピード指数_直近'].groupby(groups).transform('std')
    result['相手_履歴保有率'] = pd.Series(valid.any(axis=1), index=x.index).groupby(groups).transform('mean')
    early, close = [], []
    for prefix in core.base.PAST_PREFIXES:
        field = pd.to_numeric(x[prefix+'_頭数'], errors='coerce').to_numpy(float)
        first = pd.to_numeric(x.get(prefix+'_通過1', pd.Series(np.nan, index=x.index)), errors='coerce').to_numpy(float)
        finish = pd.to_numeric(x[prefix+'_着順'], errors='coerce').to_numpy(float)
        known = (field > 1) & (first >= 1) & (first <= field)
        position = np.where(known, first/np.maximum(field, 1), np.nan)
        early.append(position)
        close.append(np.where(known & (finish >= 1) & (finish <= field), position-finish/np.maximum(field, 1), np.nan))
    early, close = np.column_stack(early), np.column_stack(close)
    known = np.isfinite(early)
    w = known*recency
    expected_early = (.5+np.nansum(w*early, axis=1))/(1.+w.sum(axis=1))
    gain_w = np.isfinite(close)*recency
    closing_gain = np.nansum(gain_w*close, axis=1)/(1.+gain_w.sum(axis=1))
    leader = (expected_early <= .25).astype(float)
    result['展開_先行位置'], result['展開_追い上げ'], result['展開_履歴数'] = expected_early, closing_gain, known.sum(axis=1)
    result['展開_逃げ先行候補数'] = pd.Series(leader, index=x.index).groupby(groups).transform('sum')
    result['展開_他先行候補数'] = result['展開_逃げ先行候補数']-leader
    result['展開_先行位置平均との差'] = expected_early-pd.Series(expected_early, index=x.index).groupby(groups).transform('mean')
    result['展開_先行競合'] = result['展開_他先行候補数']*(1-expected_early)
    result['展開_追込恩恵'] = result['展開_逃げ先行候補数']*closing_gain
    result['展開_位置分散'] = pd.Series(expected_early, index=x.index).groupby(groups).transform('std')
    for column in result:
        if not column.endswith(core.base.CAT_SUFFIX):
            result[column] = pd.to_numeric(result[column], errors='coerce').astype('float32')
    return result


def clip(p):
    return np.clip(p, 1e-6, 1-1e-6)


def market_features(market, nums, frames, quotes):
    market, nums, frames = np.asarray(market, float), np.asarray(nums, int), np.asarray(frames, int)
    n = len(nums)
    lookup = np.full(19, -1, dtype=int)
    lookup[nums] = np.arange(n)
    prior = RaceDistribution(market, [.85, .7])
    projected, overround = {}, {}
    for key, name, width in (('umaren', '馬連', 2), ('umatan', '馬単', 2), ('fuku3', '3連複', 3)):
        table = quotes[key]
        indices = lookup[table[['馬番'+str(k+1) for k in range(width)]].to_numpy(int)]
        prices = pd.to_numeric(table[name+'オッズ']).to_numpy(float)
        if (indices < 0).any() or not np.isfinite(prices).all() or (prices < 1).any():
            raise ValueError('Invalid complete cross-pool book')
        q = 1/prices
        overround[key] = q.sum()
        q /= q.sum()
        if key == 'umatan':
            first, second = np.zeros(n), np.zeros(n)
            np.add.at(first, indices[:, 0], q)
            np.add.at(second, indices[:, 1], q)
            projected['exact_first'], projected['exact_second'] = first, second
        else:
            marginal = np.zeros(n)
            for k in range(width):
                np.add.at(marginal, indices[:, k], q)
            projected['pair_top2' if width == 2 else 'trio_top3'] = marginal
    table = quotes['wide']
    intervals = table['ワイドオッズ'].astype(str).str.split('-', expand=True)
    low, high = intervals[0].to_numpy(float), intervals[1].to_numpy(float)
    if not np.isfinite(low).all() or not np.isfinite(high).all() or (low < 1).any() or (high < low).any():
        raise ValueError('Invalid wide interval')
    q = 1/np.sqrt(low*high)
    overround['wide'] = q.sum()
    q = q/q.sum()*3
    wide = np.zeros(n)
    indices = lookup[table[['馬番1', '馬番2']].to_numpy(int)]
    np.add.at(wide, indices[:, 0], q/2)
    np.add.at(wide, indices[:, 1], q/2)
    projected['wide_top3'] = wide
    place = quotes['tanpuku'].set_index('馬番').reindex(nums)
    pmin, pmax = place['複勝オッズ下限'].to_numpy(float), place['複勝オッズ上限'].to_numpy(float)
    q = 1/np.sqrt(pmin*pmax)
    overround['place'] = q.sum()
    projected['place'] = q/q.sum()*(2 if n <= 7 else 3)
    frame_prob = np.zeros(9)
    frame_mass = np.bincount(frames, weights=market, minlength=9)
    frame_table = quotes.get('wakuren')
    if frame_table is not None and not frame_table.empty:
        q = 1/frame_table['枠連オッズ'].to_numpy(float)
        overround['waku'] = q.sum()
        q /= q.sum()
        for column in ('枠番1', '枠番2'):
            np.add.at(frame_prob, frame_table[column].to_numpy(int), q)
        projected['frame_top2'] = frame_prob[frames]*market/frame_mass[frames]
    else:
        overround['waku'] = 0.
        projected['frame_top2'] = prior.top2
    reference = {'exact_first': market, 'exact_second': prior.top2-market, 'pair_top2': prior.top2,
                 'trio_top3': prior.top3, 'wide_top3': prior.top3, 'place': prior.top2 if n <= 7 else prior.top3,
                 'frame_top2': prior.top2}
    payload = {'市場_単勝log': np.log(market), '市場_単勝順位': pd.Series(-market).rank(method='min').to_numpy(),
               '市場_本命確率': market.max(), '市場_単勝entropy': float(-(market*np.log(market)).sum()),
               '市場_上位3集中': float(np.sort(market)[-3:].sum()),
               '市場_枠連発売': float(frame_table is not None and not frame_table.empty)}
    disagreements = []
    for name, p in projected.items():
        payload['市場_'+name+'_log'] = np.log(clip(p))
        ratio = np.log(clip(p))-np.log(clip(reference[name]))
        payload['市場_'+name+'_差'] = ratio
        payload['市場_'+name+'_順位差'] = pd.Series(-p).rank(method='min').to_numpy()-pd.Series(-market).rank(method='min').to_numpy()
        disagreements.append(ratio)
    payload['市場_不一致平均'] = np.mean(np.abs(np.column_stack(disagreements)), axis=1)
    for name, amount in overround.items():
        payload['市場_'+name+'_book'] = amount
    return pd.DataFrame(payload).astype('float32')
