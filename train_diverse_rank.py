"""Train the deployed five-pool experts using every valid completed 2026 race."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime, timezone, timedelta
import base64
import gc
import gzip
import hashlib
import json
from pathlib import Path
import time
import zlib

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import xgboost as xgb

import diverse_books as books
import diverse_features as features
import diverse_math as math_model
import winner_rank_core as core
from winner_rank import _atomic_json

ROOT = Path(__file__).resolve().parent
MODEL = ROOT/'models/diverse_rank'
JST = timezone(timedelta(hours=9))
# 特徴量セット。既定 '' は従来どおり（当日の馬体重なし）。'bw1' は当日の馬体重・体重増減
# （発走約65〜70分前の JRA 発表値。学習では CSV_past の値）を含み、train(body_weight=True) / --body-weight で選ぶ。
# キャッシュのファイル名に付け、旧セット（features_{year}.pkl、研究の再現に使う）を上書きしない。
BODY_WEIGHT_FEATURE_SET = 'bw1'


def feature_set_name(body_weight):
    return BODY_WEIGHT_FEATURE_SET if body_weight else ''


def cache_name(kind, year, feature_set=''):
    return f'{kind}_{feature_set}_{year}' if feature_set else f'{kind}_{year}'


def file_key(paths):
    parts = []
    for p in paths:
        st = p.stat()
        parts.append(f'{p.name}:{st.st_size}:{st.st_mtime_ns};')
    return hashlib.sha256(''.join(parts).encode()).hexdigest()


def load_year(year, cache, body_weight=False):
    feature_set = feature_set_name(body_weight)
    files = sorted((ROOT/'CSV_past').glob(f'horse_racing_data_{year%100:02d}*.csv'))
    path, key = cache/(cache_name('features', year, feature_set)+'.pkl'), cache/(cache_name('features', year, feature_set)+'.json')
    source_key = file_key(files)
    if path.exists() and key.exists():
        meta = core.read_json(key)
        if (meta.get('raw_files') == source_key and meta.get('content_verified')
                and meta.get('feature_set', '') == feature_set):
            print('FEATURE cached verified', year, flush=True)
            return pd.read_pickle(path)
    if body_weight:
        derived = _body_weight_from_base_cache(year, cache, files, source_key)
        if derived is not None:
            x, info, excluded = derived
            pd.to_pickle(derived, path)
            core.dump(key, {'raw_files': source_key, 'content_verified': True, 'feature_set': feature_set,
                            'derived_from': cache_name('features', year)+'.pkl',
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                            'rows': len(info), 'races': info['URLコード'].nunique(), 'excluded': excluded})
            print('FEATURE derived from verified base cache', year, x.shape, flush=True)
            return derived
    history = core.read_json(MODEL/'research_inputs/history'/f'{year}.json')
    excluded = Counter()

    def read(path):
        return path, pd.read_csv(path, dtype=str, encoding='utf-8-sig')

    parts = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for source, r in pool.map(read, files):
            code = source.stem.rsplit('_', 1)[-1]
            if r.empty or not r['URLコード'].eq(code).all():
                raise ValueError('Invalid training race identifier')
            if core.base.norm_track(r['芝orダート'].iloc[0]) == '障害':
                excluded['obstacle'] += 1
                continue
            active = ~r['着順'].fillna('').str.contains('取消|除外')
            r = r.loc[active].copy()
            finish = pd.to_numeric(r['着順'].str.extract(r'^\s*(\d+)着', expand=False), errors='coerce')
            odds = pd.to_numeric(r['単勝オッズ'].str.replace(',', '', regex=False).str.extract(r'^\s*(\d+(?:\.\d+)?)', expand=False), errors='coerce')
            nums = pd.to_numeric(r['馬番'], errors='coerce')
            known = finish.notna() | r['着順'].fillna('').str.contains('中止|失格')
            if (len(r) < 3 or not known.all() or (finish == 1).sum() != 1 or nums.duplicated().any()
                    or not nums.between(1, 18).all() or not np.isfinite(odds).all() or (odds < 1).any()):
                excluded['incomplete_or_ambiguous'] += 1
                continue
            r['_finish'], r['_odds'] = finish.fillna(99), odds
            r['馬番'] = nums.astype(int)
            parts.append(r)
    raw = pd.concat(parts, ignore_index=True).sort_values(['URLコード', '馬番'], kind='stable').reset_index(drop=True)
    base, market = core.features(raw, raw['_odds'].to_numpy(float), body_weight=body_weight)
    info = raw[['URLコード', '馬番', '馬名', '_finish', '_odds']].copy()
    info['year'], info['market'], info['win'] = year, market, (info['_finish'] == 1).astype(float)
    x = features.fundamental_features(base, info, raw[['父馬', '母父馬']], history)
    target = info[['URLコード', '馬番']].copy()
    target['_speed_target'] = raw['スピード指数'].map(core.base.parse_num)
    target.to_pickle(cache/f'speed_targets_{year}.pkl')
    result = x, info, dict(excluded)
    pd.to_pickle(result, path)
    core.dump(key, {'raw_files': source_key, 'content_verified': True, 'feature_set': feature_set, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'rows': len(info), 'races': info['URLコード'].nunique(), 'excluded': dict(excluded)})
    print('FEATURE built', year, x.shape, excluded, flush=True)
    return result


def _body_weight_from_base_cache(year, cache, files, source_key):
    """馬体重なしの検証済みキャッシュ（同じ生データ）に、当日の馬体重・体重増減の2列を足す。

    年別の履歴（research_inputs/history）は最新年しか保存されていないため、過去年はこの方法で作る。
    2列は core.features(body_weight=True) と同じ規則（normalize_body_weight → parse_num → float32）で、
    同じ位置（回り__cat の後・斤量 の前）に入れる。行は (URLコード, 馬番) で1対1に結合し、取りこぼしは許さない。
    """
    base_path, base_key = cache/(cache_name('features', year)+'.pkl'), cache/(cache_name('features', year)+'.json')
    if not (base_path.exists() and base_key.exists()):
        return None
    meta = core.read_json(base_key)
    if meta.get('raw_files') != source_key or not meta.get('content_verified') or meta.get('feature_set', ''):
        return None
    x, info, excluded = pd.read_pickle(base_path)
    if any(c in x for c in core.BODY_WEIGHT_COLUMNS):
        raise ValueError('Base feature cache already has body-weight columns')
    cols = ['URLコード', '馬番', '馬体重', '体重増減', '前走の馬体重']

    def read(p):
        return pd.read_csv(p, dtype=str, encoding='utf-8-sig', usecols=lambda c: c in cols)

    with ThreadPoolExecutor(max_workers=8) as pool:
        raw = pd.concat(list(pool.map(read, files)), ignore_index=True)
    raw = core.normalize_body_weight(raw)
    raw['馬番'] = pd.to_numeric(raw['馬番'], errors='coerce')
    raw = raw.dropna(subset=['馬番'])
    raw['馬番'] = raw['馬番'].astype(int)
    raw['URLコード'] = raw['URLコード'].astype(str)
    for c in core.BODY_WEIGHT_COLUMNS:
        raw[c] = pd.to_numeric(raw[c].map(core.base.parse_num), errors='coerce').astype('float32')
    keys = pd.DataFrame({'URLコード': info['URLコード'].astype(str).to_numpy(), '馬番': info['馬番'].astype(int).to_numpy()})
    merged = keys.merge(raw[['URLコード', '馬番', *core.BODY_WEIGHT_COLUMNS]], on=['URLコード', '馬番'],
                        how='left', validate='one_to_one', indicator=True)
    if len(merged) != len(keys) or (merged['_merge'] != 'both').any():
        raise ValueError(f'Body weights could not be joined one-to-one for {year}')
    columns = list(x.columns)
    pos = columns.index('回り__cat')+1
    if columns[pos] != '斤量':
        raise ValueError('Unexpected base feature layout for body-weight insertion')
    x = x.reset_index(drop=True).copy()
    for k, c in enumerate(core.BODY_WEIGHT_COLUMNS):
        x.insert(pos+k, c, merged[c].to_numpy(np.float32))
    return x, info.reset_index(drop=True), excluded


def model_inputs(feature_set=''):
    """年別の事前予測モデル（基礎・速度・市場補正・積み上げの較正）の置き場所。

    馬体重あり（'bw1'）は research_inputs_bw1：研究 body_weight_wf の B1（馬体重ありのウォークフォワード）の成果物から
    research/build_bw1_inputs.py で作る。市場補正の入力の基礎点と較正を、馬体重ありの事前予測でそろえるため。
    市場の文脈（markets）・履歴（history）・購入枠の種（seed_history）は特徴量に依らないので共通の research_inputs を使う。
    """
    folder = MODEL/(f'research_inputs_{feature_set}' if feature_set else 'research_inputs')
    if feature_set:
        manifest = core.read_json(folder/'manifest.json')
        if manifest.get('feature_set') != feature_set:
            raise ValueError('Research inputs feature set differs: '+str(folder))
    return folder


def require_columns(frame, columns, label):
    """reindex で欠けた列を黙って欠損にしない（事前予測モデルの列がすべて揃っていることを確かめる）。"""
    missing = [c for c in columns if c not in frame]
    if missing:
        raise ValueError(f'{label}: missing feature columns {missing[:5]}')


def old_fundamental(year, x, feature_set=''):
    folder = model_inputs(feature_set)/'fundamental'/str(year)
    meta = core.read_json(folder/'meta.json')
    require_columns(x, meta['feature_cols'], f'fundamental inputs {year}')
    encoded, _ = core.base.apply_category_maps(x.reindex(columns=meta['feature_cols']), meta['cat_maps'])
    scores = [lgb.Booster(model_file=str(folder/f'fundamental_{seed}.txt')).predict(encoded, num_threads=8)
              for seed in meta['seeds']]
    return np.mean(scores, axis=0)


def api_book(code, numbers, frames, cache, session, allow_fetch):
    path = cache/'odds_2026'/(code+'.json.gz')
    if path.exists():
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            data = json.load(stream)
    elif allow_fetch:
        response = session.get('https://race.netkeiba.com/api/api_get_jra_odds.html',
            params={'race_id': '20'+code, 'type': 'all', 'action': 'init', 'compress': '1'},
            headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://race.netkeiba.com/odds/index.html?race_id=20'+code}, timeout=25)
        response.raise_for_status()
        value = response.json()
        if value.get('status') != 'result':
            raise ValueError('No final market book')
        data = value['data']
        if isinstance(data, str):
            data = json.loads(zlib.decompress(base64.b64decode(data)))
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False)
        time.sleep(.3)
    else:
        return None
    return books.api_quotes(data, numbers, frames)


def build_markets(year, x, info, cache, feature_set=''):
    path = cache/(cache_name('market', year, feature_set)+'.pkl')
    signature_bytes = (cache/(cache_name('features', year, feature_set)+'.json')).read_bytes()
    if feature_set:
        # 基礎_score_oos は特徴量セットの事前予測モデルから作るので、その入力もキャッシュの鍵に含める
        signature_bytes += (model_inputs(feature_set)/'fundamental'/str(year)/'meta.json').read_bytes()
    signature = hashlib.sha256(signature_bytes).hexdigest()
    key = path.with_suffix('.json')
    if path.exists() and key.exists() and core.read_json(key)['features_key'] == signature:
        return pd.read_pickle(path)
    old_x, old_info = pd.read_pickle(MODEL/'research_inputs/markets'/f'{year}.pkl')
    context_cols = [c for c in old_x if c.startswith('市場_')]
    xx = x.copy()
    context = pd.DataFrame(np.nan, index=range(len(info)), columns=context_cols, dtype='float32')
    old_groups = {str(code): idx for code, idx in old_info.groupby('URLコード', sort=False).indices.items()}
    starts, sizes = core.race_layout(info['URLコード'])
    available = np.zeros(len(info), dtype='float32')
    failures = []
    session, consecutive = requests.Session(), 0
    for s, n in zip(starts, sizes):
        r = info.iloc[s:s+n]
        code = str(r['URLコード'].iloc[0])
        indices = old_groups.get(code)
        if indices is not None:
            old = old_info.iloc[indices]
            if (np.array_equal(old['馬番'].to_numpy(int), r['馬番'].to_numpy(int))
                    and np.allclose(old['_odds'], r['_odds'], atol=1e-8, rtol=0)):
                context.iloc[s:s+n] = old_x.iloc[indices][context_cols].to_numpy()
                available[s:s+n] = 1.
                continue
        if year == 2026:
            try:
                q = api_book(code, r['馬番'].to_numpy(int), x.iloc[s:s+n]['枠番'].to_numpy(int), cache, session, consecutive < 3)
                if q is not None and np.allclose(q['tanpuku']['単勝オッズ'], r['_odds'], atol=1e-8, rtol=0):
                    c = features.market_features(r.market.to_numpy(), r['馬番'].to_numpy(int), x.iloc[s:s+n]['枠番'].to_numpy(int), q)
                    context.iloc[s:s+n] = c.reindex(columns=context_cols).to_numpy()
                    available[s:s+n] = 1.
                    consecutive = 0
            except Exception as exc:
                failures.append({'code': code, 'error': type(exc).__name__+': '+str(exc)})
                consecutive += 1
    session.close()
    for col in context:
        xx[col] = context[col].to_numpy()
    score = old_fundamental(year, x, feature_set)
    xx['基礎_score_oos'] = score.astype('float32')
    xx['市場_完全市場あり'] = available
    ii = info.copy()
    ii['fundamental_score'] = score
    if year == 2026:
        ii['date'] = ii['URLコード'].map(core.read_json(MODEL/'data_dates.json')['dates'])
    result = xx, ii
    pd.to_pickle(result, path)
    core.dump(key, {'features_key': signature, 'races': len(starts),
                    'complete_context_rows': int(available.sum()), 'missing_context_rows': int((available == 0).sum()),
                    'all_valid_labels_retained': True, 'fetch_errors': failures})
    print('MARKET', year, xx.shape, 'full context rows', int(available.sum()), 'missing', int((available == 0).sum()), flush=True)
    return result


def body_weight_fallback(model_dir, folder):
    """馬体重ありモデル（folder に公開する）の代替に使う、馬体重なしモデルの参照。

    同じモデルフォルダで公開中のモデルを使う。先に馬体重なしで学習・公開してから --body-weight で学習すると、
    直前に公開した馬体重なしモデルが代替になる。公開中が馬体重ありモデルなら、その代替を引き継ぐ。
    directory は folder からの相対パス（同じ versions フォルダ内）。
    """
    import os
    from diverse_rank import DiverseRank
    model_dir = Path(model_dir).resolve()
    if not (model_dir/'current.json').exists():
        raise ValueError('馬体重ありモデルの学習には、代替に使う馬体重なしモデルの公開が先に必要です')
    current = DiverseRank(model_dir)
    target = current.fallback if current.body_weight else current
    if target is None:
        raise ValueError('公開中の馬体重ありモデルに代替モデルがありません')
    if (target.body_weight or target.directory.parent != Path(folder).resolve().parent
            or target.directory == Path(folder).resolve()):
        raise ValueError('代替モデルは同じ versions フォルダの馬体重なしモデルに限ります')
    return {'directory': os.path.relpath(target.directory, Path(folder).resolve()).replace(os.sep, '/'),
            'bundle_sha256': target.sha256, 'training_cutoff_date': target.meta['training_cutoff_date']}


def train(model_dir=MODEL, through_year=2026, start_year=2010, device='auto', body_weight=False):
    feature_set = feature_set_name(body_weight)
    if through_year != 2026 or start_year != 2010:
        raise ValueError('This deployment recipe is defined for 2010 through the latest completed 2026 data')
    model_dir = Path(model_dir).resolve()
    cache = MODEL/'cache'
    cache.mkdir(parents=True, exist_ok=True)
    dates_record = core.read_json(MODEL/'data_dates.json')
    dates = dates_record['dates']
    update = core.read_json(MODEL/'data_update/progress.json')
    if update['errors']:
        raise ValueError('Resolve public result acquisition errors before training')
    files_2026 = sorted((ROOT/'CSV_past').glob('horse_racing_data_26*.csv'))
    if any(p.stem.rsplit('_', 1)[-1] not in dates for p in files_2026):
        raise ValueError('2026 race dates are missing')
    cutoff = max(dates[p.stem.rsplit('_', 1)[-1]] for p in files_2026)
    print('TRAIN all available data', start_year, through_year, 'through', cutoff, 'CSV count2026', len(files_2026), flush=True)
    sets = [load_year(y, cache, body_weight) for y in range(start_year, through_year+1)]
    if any(list(s[0].columns) != list(sets[0][0].columns) for s in sets):
        raise ValueError('Annual fundamental feature schemas differ')
    x = pd.concat([s[0] for s in sets], ignore_index=True)
    info = pd.concat([s[1] for s in sets], ignore_index=True)
    targets = []
    for year, (_, ii, _) in zip(range(start_year, through_year+1), sets):
        t = pd.read_pickle(cache/f'speed_targets_{year}.pkl')
        keys = ['URLコード', '馬番']
        wanted = ii[keys].copy()
        wanted['URLコード'], wanted['馬番'] = wanted['URLコード'].astype(str), wanted['馬番'].astype(int)
        t['URLコード'], t['馬番'] = t['URLコード'].astype(str), t['馬番'].astype(int)
        aligned = wanted.merge(t, on=keys, how='left', validate='one_to_one')
        targets.append(aligned['_speed_target'].to_numpy(float))
    target = np.concatenate(targets)
    inputs = model_inputs(feature_set)
    fm = core.read_json(inputs/'fundamental/2026/meta.json')
    sm = core.read_json(inputs/'speed/2026/meta.json')
    cm = core.read_json(inputs/'cross/2026/meta.json')
    if body_weight and not all(c in fm['feature_cols'] and c in sm['feature_cols'] and c in cm['feature_cols']
                               for c in core.BODY_WEIGHT_COLUMNS):
        raise ValueError('Body-weight training requires body-weight research inputs')
    source_signature = file_key([p for y in range(2010, 2027) for p in sorted((ROOT/'CSV_past').glob(f'horse_racing_data_{y%100:02d}*.csv'))])
    # 特徴量セットを署名に含め、馬体重あり・なしの学習が同じバージョンフォルダ（チェックポイント）を共有しないようにする
    signature = hashlib.sha256((source_signature+feature_set+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()
    version = 'versions/'+cutoff+'_'+signature[:12]
    folder = model_dir/version
    # 代替モデルは数時間の学習の前に確かめる
    fallback = body_weight_fallback(model_dir, folder) if body_weight else None
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_path = folder/'checkpoint.json'
    checkpoint = core.read_json(checkpoint_path) if checkpoint_path.exists() else {'signature': signature, 'models': {}}
    if checkpoint['signature'] != signature:
        raise ValueError('Mixed training checkpoints')

    def saved(name):
        p = folder/name
        return p.exists() and checkpoint['models'].get(name) == hashlib.sha256(p.read_bytes()).hexdigest()

    def record(name):
        checkpoint['models'][name] = hashlib.sha256((folder/name).read_bytes()).hexdigest()
        core.dump(checkpoint_path, checkpoint)

    maps = core.base.fit_category_maps(x)
    encoded, _ = core.base.apply_category_maps(x, maps)
    _, sizes = core.race_layout(info['URLコード'])
    rank_data = lgb.Dataset(encoded, label=np.clip(4-info['_finish'].to_numpy(float), 0, 3).astype(int), group=sizes,
                            free_raw_data=False)
    for seed in (42, 2025):
        name = f'fundamental_{seed}.txt'
        if not saved(name):
            params = dict(fm['params'], seed=seed, num_threads=8)
            print('FIT', name, 'all', len(info), 'rows', flush=True)
            model = lgb.train(params, rank_data, num_boost_round=fm['selected']['rounds'], callbacks=[lgb.log_evaluation(200)])
            model.save_model(str(folder/name))
            record(name)
    del rank_data
    gc.collect()
    known = np.isfinite(target)
    speed_data = lgb.Dataset(encoded.loc[known], label=target[known],
                            weight=.9**(2026-info.year.to_numpy()[known]), free_raw_data=False)
    for seed in (42, 2025):
        name = f'speed_{seed}.txt'
        if not saved(name):
            print('FIT', name, 'all known labels', int(known.sum()), flush=True)
            params = dict(sm['params'], seed=seed, num_threads=8)
            model = lgb.train(params, speed_data, num_boost_round=sm['selected']['rounds'], callbacks=[lgb.log_evaluation(300)])
            model.save_model(str(folder/name))
            record(name)
    del speed_data, encoded, x
    gc.collect()
    market_sets = [build_markets(year, sets[year-2010][0], sets[year-2010][1], cache, feature_set) for year in range(2018, 2027)]
    xx = pd.concat([v[0] for v in market_sets], ignore_index=True)
    ii = pd.concat([v[1] for v in market_sets], ignore_index=True)
    cross_maps = core.base.fit_category_maps(xx)
    cross_encoded, _ = core.base.apply_category_maps(xx, cross_maps)
    if not saved('cross.ubj'):
        params = dict(cm['params'], device=core.base.detect_device() if device == 'auto' else device,
                      nthread=8, max_depth=cm['selected']['depth'])
        print('FIT cross.ubj', len(ii), 'rows including ALL valid2026 labels', flush=True)
        booster = xgb.train(params, math_model.risk_matrix(cross_encoded, ii),
                            num_boost_round=cm['selected']['rounds'], obj=math_model.objective)
        booster.save_model(folder/'cross.ubj')
        record('cross.ubj')
    # Through-2025 forecasters generate independent 2026 calibration scores.
    cal_x, cal_info = market_sets[-1]
    require_columns(cal_x, cm['feature_cols'], 'cross inputs 2026')
    require_columns(sets[-1][0], sm['feature_cols'], 'speed inputs 2026')
    old_encoded, _ = core.base.apply_category_maps(cal_x.reindex(columns=cm['feature_cols']), cm['cat_maps'])
    old_cross = xgb.Booster()
    old_cross.load_model(inputs/'cross/2026/cross.ubj')
    old_cross.set_param({'device': 'cpu', 'nthread': 4})
    residual = math_model.residuals(old_cross, old_encoded, cal_info)
    sx, _ = core.base.apply_category_maps(sets[-1][0].reindex(columns=sm['feature_cols']), sm['cat_maps'])
    expected_speed = np.mean([lgb.Booster(model_file=str(inputs/'speed/2026'/f'speed_{s}.txt')).predict(sx, num_threads=8)
                              for s in (42, 2025)], axis=0)
    speed_score = (expected_speed-pd.Series(expected_speed).groupby(cal_info['URLコード']).transform('mean').to_numpy())/10.
    calibration = {'cross': math_model.fit_experts(cal_info, cal_info.fundamental_score.to_numpy(), residual),
                   'speed': math_model.fit_experts(cal_info, cal_info.fundamental_score.to_numpy(), residual, speed_score)}
    history = core.read_json(MODEL/'research_inputs/history/2026.json')
    core.dump(folder/'history.json', history)
    core.dump(folder/'trained_codes.json', {p.stem.rsplit('_', 1)[-1]: dates[p.stem.rsplit('_', 1)[-1]] for p in files_2026})
    # Seed histories are explicitly pre-cutoff, out-of-time candidate scores.
    seed_path = MODEL/'research_inputs/seed_history.json'
    seed_history = core.read_json(seed_path) if seed_path.exists() else {'venues': {}, 'through': '20251231'}
    old_stack = core.read_json(inputs/'stack/2026/meta.json')
    old_cw = math_model.combine(cal_info, cal_info.fundamental_score.to_numpy(), residual, cm['calibration']['coefficients'])
    old_sw = math_model.combine(cal_info, cal_info.fundamental_score.to_numpy(), residual,
                               old_stack['calibration']['coefficients'], speed_score)
    groups = cal_info.groupby('URLコード', sort=False).indices
    recent = sorted(((dates[str(code)], str(code), indices) for code, indices in groups.items()
                     if dates[str(code)] > seed_history.get('through', '20251231')))
    missing_seed_books = []
    for day, code, indices in recent:
        r = cal_info.iloc[indices]
        numbers, frames = r['馬番'].to_numpy(int), sets[-1][0].iloc[indices]['枠番'].to_numpy(int)
        try:
            q = api_book(code, numbers, frames, cache, None, False)
        except (ValueError, KeyError):
            q = None
        ds = None
        if q is not None:
            ds = {'cross': math_model.RaceDistribution(old_cw[indices, 0], stage_strengths=old_cw[indices, 1:]),
                  'speed': math_model.RaceDistribution(old_sw[indices, 0], stage_strengths=old_sw[indices, 1:])}
            ds['speed_projected'] = math_model.project(old_sw[indices], r.market.to_numpy(), numbers, q)[0]
        else:
            missing_seed_books.append(code)
        for kind, family in {'枠連': 'speed_projected', '馬連': 'speed', 'ワイド': 'speed', '3連複': 'cross', '馬単': 'speed'}.items():
            options = books.price_candidates(numbers, frames, ds[family], q, kind) if ds is not None else []
            score = max((p['score'] for p in options), default=None)
            state = seed_history['venues'].setdefault(code[2:4], {}).setdefault(kind, {'history': [], 'last_date': ''})
            state['history'].append({'date': day, 'score': score})
            state['history'] = state['history'][-512:]
            state['last_date'] = day
    seed_history['through'] = cutoff
    seed_history['missing_new_book_races'] = missing_seed_books
    seed_history['additional_source'] = 'out-of-time through2025 experts on latest production2026 features and saved complete market books'
    core.dump(folder/'seed_history.json', seed_history)
    from production_policy import balanced_policy
    import shutil
    policy = balanced_policy()
    balanced_source = MODEL/'balanced_staging/history.json.gz'
    if not balanced_source.exists():
        raise ValueError('Balanced OOS selection history is missing; restore balanced_staging before retraining')
    shutil.copy2(balanced_source, folder/'balanced_history.json.gz')
    artifacts = {name: hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in
                 ['fundamental_42.txt', 'fundamental_2025.txt', 'speed_42.txt', 'speed_2025.txt', 'cross.ubj',
                   'history.json', 'trained_codes.json', 'seed_history.json']}
    artifacts['balanced_history.json.gz'] = hashlib.sha256((folder/'balanced_history.json.gz').read_bytes()).hexdigest()
    meta = {'version': 1, 'method': 'diverse_rank', 'feature_set': feature_set, 'body_weight': body_weight,
            'fallback': fallback, 'research_inputs': inputs.name,
            'training_min_year': 2010, 'training_max_year': 2026,
            'training_cutoff_date': cutoff, 'trained_at': datetime.now(JST).isoformat(), 'source_signature': source_signature,
            'fundamental': {'feature_cols': list(sets[0][0].columns), 'cat_maps': maps, 'seeds': [42, 2025], 'selected': fm['selected']},
            'speed': {'feature_cols': list(sets[0][0].columns), 'cat_maps': maps, 'seeds': [42, 2025], 'selected': sm['selected']},
            'cross': {'feature_cols': list(xx.columns), 'cat_maps': cross_maps, 'selected': cm['selected']},
            'calibration': calibration, 'calibration_forecaster_training_max_year': 2025, 'calibration_year': 2026,
            'policy': policy, 'artifact_sha256': artifacts,
            'rows_by_year': {str(y): int(n) for y, n in info.groupby('year').size().items()},
            'races_by_year': {str(y): int(t['URLコード'].nunique()) for y, t in info.groupby('year')},
            'exclusions_by_year': {str(y): sets[y-2010][2] for y in range(2010, 2027)},
            'input_2026_files': len(files_2026), 'all_valid_2026_rows_used_in_all_final_models': True,
            'speed_target_coverage': float(known.mean()), 'cash_evaluation_is_independent': False}
    from diverse_rank import DiverseRank, fingerprint
    meta['bundle_sha256'] = fingerprint(meta)
    core.dump(folder/'meta.json', meta)
    DiverseRank(folder, resolve_current=False)
    _atomic_json(model_dir/'current.json', {'directory': version, 'bundle_sha256': meta['bundle_sha256']})
    core.dump(model_dir/'training_report.json', {**{k: meta[k] for k in ('training_cutoff_date', 'rows_by_year', 'races_by_year',
        'exclusions_by_year', 'input_2026_files', 'speed_target_coverage', 'bundle_sha256')},
        'market_2026': core.read_json(cache/(cache_name('market', 2026, feature_set)+'.json')), 'version': version,
        'final_tree_rows_include_all_valid_2026': True, 'seed_history_source': str(seed_path)})
    print('DIVERSE MODEL PUBLISHED', folder, 'cutoff', cutoff, 'stake500', flush=True)
    return folder


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--body-weight', action='store_true',
                        help="当日の馬体重・体重増減を特徴量に含める（特徴量セット 'bw1'）。予測時は JRA 発表後でないと予測しない")
    args = parser.parse_args()
    train(device=args.device, body_weight=args.body_weight)
