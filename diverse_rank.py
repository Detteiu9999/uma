"""Production racing experts, retaining the existing prediction CSV schema."""
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import threading

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import xgboost as xgb

import diverse_books as books
import diverse_features as features
import diverse_math as math_model
import winner_rank_core as core
from race_distribution import RaceDistribution
from winner_rank import ROOT, JST, align_quotes, race_code, read_entries, entry_path, write_prediction, refresh_aggregate

MODEL_DIR = ROOT/'models/diverse_rank'


# 当日の馬体重を使うモデルで、馬体重（または前走のある馬の体重増減）が読めない出走馬の許容数。
# 学習データでは出走馬の馬体重が欠けることがない（欠損時の分岐は学習されていない）ので、全頭そろわなければ予測しない。
# JRA は全馬を同時に発表するので、欠けるのは未発表・取得や解析の異常・まれな計量不能。
MAX_MISSING_BODY_WEIGHTS = 0


class BodyWeightUnavailable(ValueError):
    """当日の馬体重が未発表、または取得できない（そのレースは予測・購入しない）。"""


def check_body_weight(frame):
    """当日の馬体重の取得状況を検査し、欠けた頭数を返す。許容数を超えれば BodyWeightUnavailable。"""
    frame = core.normalize_body_weight(frame)
    weight = frame['馬体重'].map(core.base.parse_num) if '馬体重' in frame else pd.Series(np.nan, index=frame.index)
    missing_weight = int(weight.isna().sum())
    if '前走の馬体重' in frame:
        has_previous = frame['前走の馬体重'].map(core.base.parse_num).notna()
        change = frame['体重増減'].map(core.base.parse_num) if '体重増減' in frame else pd.Series(np.nan, index=frame.index)
        missing_change = int((has_previous & weight.notna() & change.isna()).sum())
    else:
        missing_change = 0
    if missing_weight > MAX_MISSING_BODY_WEIGHTS or missing_change > MAX_MISSING_BODY_WEIGHTS:
        raise BodyWeightUnavailable(f'当日の馬体重が未発表または取得できません（{len(frame)}頭中 馬体重の欠け {missing_weight}頭・'
                                    f'体重増減の欠け {missing_change}頭）')
    return {'missing_weight': missing_weight, 'missing_change': missing_change}


def apply_announced_body_weight(frame, single):
    """オッズ取得時の単勝・複勝表にある当日の馬体重（JRA 発表値）で、出馬表の馬体重・体重増減を置き換える。

    単勝・複勝表に馬体重の列がないときは出馬表の値をそのまま使う（過去レースの検証で CSV_past の値を使う場合）。
    本番（weight_source='jra'）では predict_frame が列の存在を必須にする。初出走の扱いは core.features で学習と共通。
    """
    frame = frame.copy()
    if '馬体重' in single:
        q = single.assign(馬番=pd.to_numeric(single['馬番'], errors='raise').astype(int)).set_index('馬番')
        nums = frame['馬番'].astype(int)
        for col in core.BODY_WEIGHT_COLUMNS:
            values = q[col] if col in q else pd.Series('', index=q.index)
            frame[col] = nums.map(values.fillna('').astype(str)).fillna('').to_numpy()
    return frame


def fingerprint(meta):
    value = dict(meta)
    value.pop('bundle_sha256', None)
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


class DiverseRank:
    def __init__(self, model_dir=MODEL_DIR, resolve_current=True):
        self.root_directory = Path(model_dir).resolve()
        self.directory = self.root_directory
        if resolve_current and (self.root_directory/'current.json').exists():
            pointer = core.read_json(self.root_directory/'current.json')
            self.directory = (self.root_directory/pointer['directory']).resolve()
            if self.root_directory not in self.directory.parents:
                raise ValueError('Model pointer escapes its directory')
        self.meta = core.read_json(self.directory/'meta.json')
        if self.meta['method'] != 'diverse_rank' or fingerprint(self.meta) != self.meta['bundle_sha256']:
            raise ValueError('Invalid production model manifest')
        for name, expected in self.meta['artifact_sha256'].items():
            path = (self.directory/name).resolve()
            if path.parent != self.directory or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('Invalid model artifact: '+name)
        self.sha256 = self.meta['bundle_sha256']
        self.exponents = [1., 1.]
        self.policy = self.meta['policy']
        if self.policy.get('selection') == 'adaptive_monthly_balanced':
            from production_policy import validate_balanced_policy
            from balanced_selection import BalancedSelector
            validate_balanced_policy(self.policy)
            self.balanced_selector = BalancedSelector(self.directory/'balanced_history.json.gz',
                self.root_directory/'balanced_runtime')
        elif self.policy.get('mode') == 'profit_priority':
            from production_policy import validate_profit_policy
            validate_profit_policy(self.policy)
        self.history = core.read_json(self.directory/'history.json')
        self.trained_codes = set(core.read_json(self.directory/'trained_codes.json'))
        self.seed_history = core.read_json(self.directory/'seed_history.json')
        self.fundamental = [lgb.Booster(model_file=str(self.directory/f'fundamental_{s}.txt')) for s in self.meta['fundamental']['seeds']]
        self.speed = [lgb.Booster(model_file=str(self.directory/f'speed_{s}.txt')) for s in self.meta['speed']['seeds']]
        self.cross = xgb.Booster()
        self.cross.load_model(self.directory/'cross.ubj')
        self.cross.set_param({'device': 'cpu', 'nthread': 4})
        # 当日の馬体重を特徴量に含むモデルか（feature_set 'bw1' 以降）
        self.body_weight = core.BODY_WEIGHT_COLUMNS[0] in self.meta['fundamental']['feature_cols']
        # 馬体重が得られないレースで代わりに予測する、馬体重なしのモデル。
        # meta['fallback']['directory'] はこのモデルのフォルダからの相対パスで、同じ versions フォルダ内に限る。
        self.fallback = None
        if self.body_weight and self.meta.get('fallback'):
            spec = self.meta['fallback']
            directory = (self.directory/spec['directory']).resolve()
            if directory.parent != self.directory.parent or directory == self.directory:
                raise ValueError('Fallback model must be a sibling model version')
            fallback = DiverseRank(directory, resolve_current=False)
            if fallback.sha256 != spec['bundle_sha256'] or fallback.body_weight:
                raise ValueError('Invalid body-weight fallback model')
            if fallback.policy != self.policy:
                raise ValueError('Fallback model purchase policy differs')
            if hasattr(self, 'balanced_selector'):
                # 月次選別の履歴・実行時の記録（models/diverse_rank/balanced_runtime）は、代替モデルもこのモデルと共有する。
                # 版フォルダから直接読んだ代替モデルの既定（版フォルダ下の balanced_runtime）は使わない。
                if fallback.balanced_selector.archive_sha != self.balanced_selector.archive_sha:
                    raise ValueError('Fallback model balanced selection history differs')
                fallback.balanced_selector = self.balanced_selector
            self.fallback = fallback
        self._lock = threading.RLock()

    def _predict_with_fallback(self, entries, odds_for_race, race_date, weight_source, reason):
        """馬体重が得られないレースを、馬体重なしのモデルで予測する。

        購入判断（購入枠の状態・履歴・方式）はこのモデルのものを使い続けるため、予測のモデル識別情報はこのモデルにそろえ、
        代わりに予測したモデルは fallback_* に記録する。
        """
        result = self.fallback.predict_frame(entries, odds_for_race, race_date, weight_source)
        meta = dict(result.attrs['winner_rank'])
        self.validate_prediction_date(meta['race_code'], race_date)
        meta.update({'model_root': str(self.root_directory), 'model_sha256': self.sha256,
                     'model_directory': str(self.directory), 'policy': self.policy,
                     'training_max_year': self.meta['training_max_year'],
                     'training_cutoff_date': self.meta['training_cutoff_date'],
                     'body_weight': True, 'body_weight_fallback': True, 'body_weight_fallback_reason': str(reason),
                     'fallback_model_sha256': self.fallback.sha256, 'fallback_model_directory': str(self.fallback.directory)})
        result.attrs['winner_rank'] = meta
        return result

    def validate_prediction_date(self, code, race_date):
        datetime.strptime(str(race_date), '%Y%m%d')
        if str(race_date)[:4] != '20'+str(code)[:2]:
            raise ValueError('Race code and calendar year differ')
        if str(race_date) <= self.meta['training_cutoff_date'] or str(code) in self.trained_codes:
            raise ValueError('Training data include this race/date; retrospective voting is prohibited')

    def predict_frame(self, entries, odds_for_race, race_date, weight_source='jra'):
        """weight_source: 'jra' は単複表の当日馬体重（JRA 発表値）を必須にする（本番）。
        'entries' は単複表に列がなければ出馬表の値を使う（CSV_past を使う過去レースの検証用）。"""
        if weight_source not in ('jra', 'entries'):
            raise ValueError('weight_source must be jra or entries')
        if not isinstance(odds_for_race, dict):
            raise ValueError('Production inference requires complete public odds')
        raw_single = odds_for_race.get('tanpuku')
        if raw_single is None:
            raise ValueError('Missing win/place market')
        single = raw_single.copy()
        single['単勝オッズ'] = single['単勝オッズ'].astype(str).str.replace(',', '', regex=False)
        frame, win_odds = align_quotes(entries, single)
        code = str(frame['URLコード'].iloc[0])
        if frame['URLコード'].nunique() != 1:
            raise ValueError('One race per inference call is required')
        self.validate_prediction_date(code, race_date)
        if core.base.norm_track(frame['芝orダート'].iloc[0]) == '障害':
            raise ValueError('Obstacle races are outside the production model')
        normalized = books.normalize_quotes(dict(odds_for_race, tanpuku=single), frame['馬番'].to_numpy(int), frame['枠番'].to_numpy(int))
        weight_coverage = None
        if self.body_weight:
            try:
                if weight_source == 'jra' and '馬体重' not in single:
                    raise BodyWeightUnavailable('単勝・複勝表に当日の馬体重の列がありません')
                frame = apply_announced_body_weight(frame, single)
                weight_coverage = check_body_weight(frame)
            except BodyWeightUnavailable as exc:
                if self.fallback is None:
                    raise
                return self._predict_with_fallback(entries, odds_for_race, race_date, weight_source, exc)
        base, market = core.features(frame, win_odds, body_weight=self.body_weight)
        info = frame[['URLコード', '馬番', '馬名']].copy()
        info['market'] = market
        history = dict(self.history, feature_year=int(str(race_date)[:4]))
        xx = features.fundamental_features(base, info, frame[['父馬', '母父馬']], history)
        fm, sm, cm = self.meta['fundamental'], self.meta['speed'], self.meta['cross']
        xf, _ = core.base.apply_category_maps(xx.reindex(columns=fm['feature_cols']), fm['cat_maps'])
        xs, _ = core.base.apply_category_maps(xx.reindex(columns=sm['feature_cols']), sm['cat_maps'])
        with self._lock:
            fundamental_score = np.mean([m.predict(xf, num_threads=4) for m in self.fundamental], axis=0)
            expected_speed = np.mean([m.predict(xs, num_threads=4) for m in self.speed], axis=0)
            context = features.market_features(market, frame['馬番'].to_numpy(int), frame['枠番'].to_numpy(int), normalized)
            current = pd.concat([xx.reset_index(drop=True), context], axis=1)
            current['基礎_score_oos'] = fundamental_score.astype('float32')
            current['市場_完全市場あり'] = np.float32(1.)
            xc, _ = core.base.apply_category_maps(current.reindex(columns=cm['feature_cols']), cm['cat_maps'])
            residual = math_model.residuals(self.cross, xc, info)
        speed_score = (expected_speed-expected_speed.mean())/10.
        cw = math_model.combine(info, fundamental_score, residual, self.meta['calibration']['cross'])
        sw = math_model.combine(info, fundamental_score, residual, self.meta['calibration']['speed'], speed_score)
        distributions = {'cross': RaceDistribution(cw[:, 0], stage_strengths=cw[:, 1:]),
                         'speed': RaceDistribution(sw[:, 0], stage_strengths=sw[:, 1:])}
        projected, diagnostic = math_model.project(sw, market, frame['馬番'].to_numpy(int), normalized)
        distributions['speed_projected'] = projected
        best = {}
        for kind, family in self.policy['family_by_type'].items():
            candidates = books.price_candidates(frame['馬番'].to_numpy(int), frame['枠番'].to_numpy(int), distributions[family], normalized, kind)
            best[kind] = ({**min(candidates, key=lambda b: (-b['score'], -b['期待値'], b['買い目'])),
                           'family': family, 'allocation_type': kind} if candidates else None)
        decoded = core.base.decode_url_code(code)
        d = projected
        result = pd.DataFrame({'開催日': f"{decoded['年']}年 第{decoded['回']}回{decoded['日']}日目", '競馬場': decoded['競馬場名'],
            'レース番号': f"{decoded['レース番号']}R", 'URLコード': code,
            '枠番': frame['枠番'].astype('Int64'), '馬番': frame['馬番'].astype('Int64'), '馬名': frame['馬名'],
            '騎手': frame.get('騎手', ''), 'スコア': np.log(np.maximum(d.win, 1e-300)),
            '1着確率': d.win, '2着以内確率': d.top2, '3着以内確率': d.top3})
        result.attrs['winner_rank'] = {'method': 'diverse_rank', 'inference_recipe': 'diverse_rank',
            'model_root': str(self.root_directory), 'model_sha256': self.sha256, 'race_code': code,
            'model_directory': str(self.directory),
            'race_date': str(race_date), 'training_max_year': self.meta['training_max_year'],
            'body_weight': self.body_weight, 'body_weight_coverage': weight_coverage, 'body_weight_fallback': False,
            'body_weight_source': weight_source if self.body_weight else None,
            'body_weights': ({str(int(n)): [str(w), str(c)] for n, w, c in zip(frame['馬番'], frame['馬体重'], frame['体重増減'])}
                             if self.body_weight else None),
            'training_cutoff_date': self.meta['training_cutoff_date'], 'stage_exponents': self.exponents,
            'policy': self.policy, 'best_candidates': best, 'projection': diagnostic,
            'joint_order_numbers': frame['馬番'].astype(int).tolist(), 'joint_orders': d.orders.tolist(),
            'win_odds': {str(int(n)): float(o) for n, o in zip(frame['馬番'], win_odds)},
             'probabilities': {str(int(n)): [float(a), float(b), float(c)] for n, a, b, c in zip(frame['馬番'], d.win, d.top2, d.top3)}}
        if self.policy.get('selection') == 'adaptive_monthly_balanced':
            snapshot = self.balanced_selector.snapshot(str(race_date)[:6])
            public = RaceDistribution(market, (.85, .7))
            numbers, frames = frame['馬番'].to_numpy(int), frame['枠番'].to_numpy(int)
            ctx = {'date': str(race_date), 'race_code': code, 'venue': code[2:4], 'field_size': len(frame),
                'favorite_p': float(market.max()), 'entropy': float(-(market*np.log(market)).sum()/np.log(len(frame))),
                'distance': float(xx['距離'].iloc[0]), 'going': float(xx['馬場_数値'].iloc[0]),
                'turf': float(xx['芝orダート__cat'].iloc[0] == '芝'), 'race_no': int(code[-2:]),
                'model_training_cutoff': self.meta['training_cutoff_date'], 'stake_yen': 500,
                # どのモデルで予測した提案か（馬体重ありの本体か、馬体重なしの代替か）を月次選別の記録に残す
                'prediction_model_sha256': self.sha256}
            gates = {}
            for kind, raw in best.items():
                if raw is None:
                    continue
                routed = books.better_equivalent_quote(raw, numbers, frames, normalized)
                row = {**ctx, 'unit_id': f'live:{code}:{kind}', 'allocation_type': kind,
                    '式別': routed['式別'], '買い目': routed['買い目'], '的中確率(推定)': routed['的中確率(推定)'],
                    'オッズ': routed['オッズ'], 'hit': False, 'return_yen': 0}
                for name, distribution in (('speed', distributions['speed']), ('cross', distributions['cross']), ('public', public)):
                    row[name+'_p'] = books.event_probability(distribution, routed['式別'], routed['買い目'], numbers, frames)
                keep, bits = snapshot.decide(pd.DataFrame([row]))
                # JSON sidecars cannot contain nonfinite explanatory context.
                row = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
                row['mask_bits'] = int(bits[0])
                gates[kind] = {'keep': bool(keep[0]), 'row': row}
            result.attrs['winner_rank']['balanced'] = {'snapshot_month': snapshot.month,
                'choices': snapshot.value['choices'], 'history_through': snapshot.value['data_through'], 'gates': gates,
                'wide_candidate': books.balanced_wide_candidate(numbers, frames, distributions['speed'], distributions['cross'], normalized, self.policy['wide'])}
        return result

    def predict_live(self, code, odds_for_race, base_dir=ROOT, save=True, race_date=None):
        code = race_code(code)
        if race_date is None:
            raise ValueError('The official scheduled race date is required')
        frame = read_entries(entry_path(code, Path(base_dir)/'CSV_predict'), code)
        result = self.predict_frame(frame, odds_for_race, race_date)
        if save:
            write_prediction(result, Path(base_dir)/'predictions', odds_for_race.get('tanpuku'))
        return result


def resolve_all_quotes(frame, odds_dir, date=None, no_fetch=False, refresh=False, base_dir=ROOT):
    code = str(frame['URLコード'].iloc[0])
    info = core.base.decode_url_code(code)
    pattern = f"odds_*_{info['競馬場名']}{info['回']}回{info['日']}日_{info['レース番号']}R_*.csv"
    paths = [p for p in Path(odds_dir).glob(pattern) if p.name.split('_')[1].startswith(str(info['年']))
             and (date is None or p.name.split('_')[1] == date)]
    days = {p.name.split('_')[1] for p in paths}
    if not refresh and len(days) == 1:
        day = days.pop()
        return {p.stem.rsplit('_', 1)[-1]: pd.read_csv(p) for p in paths if not p.name.endswith('_tan3.csv')}, day
    if not refresh and len(days) > 1:
        raise ValueError('Saved odds date is ambiguous')
    if no_fetch:
        raise books.OddsUnavailableError('Complete saved odds are unavailable')
    from fetch_odds import fetch_live_race_odds
    day = date or datetime.now(JST).strftime('%Y%m%d')
    try:
        return fetch_live_race_odds('20'+code, day, base_dir), day
    except (requests.RequestException, RuntimeError) as exc:
        raise books.OddsUnavailableError(str(exc)) from exc


def run_cli(args):
    if args.tune or args.lgb or args.win_blend or args.pace:
        raise ValueError('Legacy model options cannot be used with diverse_rank')
    if not args.predict_only:
        from train_diverse_rank import train
        train(args.model_dir or MODEL_DIR, args.train_through, args.min_year, args.device)
    if args.train:
        return
    model = DiverseRank(args.model_dir or MODEL_DIR)
    if args.refresh_odds and args.no_fetch_odds:
        raise ValueError('Select either refresh or saved-only odds')
    entries = Path(args.input_dir or ROOT/'CSV_predict')
    results = []
    skipped = 0
    deferred = []
    for path in sorted(entries.glob('horse_racing_data_*.csv')):
        code = race_code(path.stem.rsplit('_', 1)[-1])
        if args.race_code and code != args.race_code:
            continue
        frame = read_entries(path, code)
        if core.base.norm_track(frame['芝orダート'].iloc[0]) == '障害':
            continue
        print('Preparing production prediction', code, flush=True)
        try:
            odds, day = resolve_all_quotes(frame, args.odds_dir or ROOT/'odds', args.date,
                                          args.no_fetch_odds, args.refresh_odds)
            result = model.predict_frame(frame, odds, day)
        except books.OddsUnavailableError as exc:
            if not getattr(args, 'skip_unavailable_odds', False):
                raise
            skipped += 1
            print(f'[SKIP] {code}: odds unavailable: {exc}. '
                  'The scheduler will retry with live odds before the race.', flush=True)
            continue
        except BodyWeightUnavailable as exc:
            # 代替モデルのない馬体重モデルでは、朝の一括予測で馬体重が未発表なのは普通。発走直前の予測（schedule_bets）に任せる。
            deferred.append(code)
            print('Prediction skipped (body weight unavailable)', code, exc, flush=True)
            continue
        results.append((result, odds))
    if not results:
        if deferred:
            print('All predictions deferred until body weights are announced:', len(deferred), 'races', flush=True)
        if skipped or deferred:
            print('No initial predictions: waiting for complete odds or announced body weights. '
                  'Continue to the live scheduler.', flush=True)
            return
        raise ValueError('No eligible future flat races matched')
    for result, odds in results:
        write_prediction(result, args.output_dir, odds.get('tanpuku'), aggregate=False)
        print('Production prediction saved', result['URLコード'].iloc[0], flush=True)
    refresh_aggregate(args.output_dir)


@lru_cache(maxsize=2)
def _preview_model(directory, sha256):
    model = DiverseRank(directory, resolve_current=False)
    if model.sha256 != sha256:
        raise ValueError('Preview model differs from the prediction bundle')
    return model


def preview_for_prediction(prediction, odds, base_dir, states=None):
    """Simulate quota selection without mutating the live persistent balances."""
    import copy
    from diverse_pacing import decide_in_state, initial_state, file_lock, ensure_state_policy
    meta = prediction.attrs['winner_rank']
    model = _preview_model(meta.get('model_directory', meta['model_root']), meta['model_sha256'])
    model.validate_prediction_date(meta['race_code'], meta['race_date'])
    states = states if states is not None else {}
    year = int(meta['race_date'][:4])
    if year not in states:
        path = Path(base_dir)/'suggestions/diverse_state'/f'pacing_{year}.json'
        with file_lock(path.with_suffix('.lock')):
            states[year] = copy.deepcopy(core.read_json(path) if path.exists() else initial_state(model.policy, year))
    numbers, frames = prediction['馬番'].to_numpy(int), prediction['枠番'].to_numpy(int)
    normalized = books.normalize_quotes(odds, numbers, frames)
    ensure_state_policy(states[year], model.policy)
    return decide_in_state(states[year], model.policy, model.seed_history, meta, numbers, frames, normalized)[0]
