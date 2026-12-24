"""Offline research/production parity and published-model integrity validation."""
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import winner_rank_core as core
from diverse_rank import DiverseRank, MODEL_DIR
from winner_rank import write_prediction, prediction_metadata


def validate_parity():
    root = MODEL_DIR/'deployment_check'
    model = DiverseRank(root/'precursor_bundle', resolve_current=False)
    report = core.read_json(root/'expected.json')
    checks = []
    for case in report['checks']:
        folder = root/case['code']
        entries = pd.read_csv(folder/'entries.csv', dtype=str)
        odds = {p.stem: pd.read_csv(p) for p in folder.glob('*.csv') if p.name != 'entries.csv'}
        predicted = model.predict_frame(entries, odds, case['date'])
        indexed = predicted.set_index('馬番')
        for num, expected in case['probabilities'].items():
            actual = indexed.loc[int(num), ['1着確率', '2着以内確率', '3着以内確率']].to_numpy(float)
            np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
        best = predicted.attrs['winner_rank']['best_candidates']
        for kind, expected in case['best_candidates'].items():
            if expected is None:
                if best[kind] is not None:
                    raise ValueError('Unexpected production candidate')
            else:
                if best[kind] is None or best[kind]['買い目'] != expected['買い目']:
                    raise ValueError('Production candidate differs from research')
                np.testing.assert_allclose([best[kind][c] for c in ('的中確率(推定)', 'オッズ', '期待値')],
                                           [expected[c] for c in ('的中確率(推定)', 'オッズ', '期待値')], rtol=1e-7, atol=1e-8)
        path = write_prediction(predicted, root/'actual_predictions')
        restored = pd.read_csv(path)
        meta = prediction_metadata(restored, path.parent)
        if meta['method'] != 'diverse_rank' or meta['model_sha256'] != model.sha256:
            raise ValueError('Invalid persisted prediction metadata')
        checks.append({'code': case['code'], 'probabilities_and_five_pool_candidates_match': True})
    core.dump(MODEL_DIR/'portable_parity_validation.json', {'checks': checks, 'network_requests': 0, 'purchases': 0})
    print('Portable parity verified', len(checks), 'races')


def validate_current():
    model = DiverseRank()
    report = core.read_json(MODEL_DIR/'training_report.json')
    dates = core.read_json(MODEL_DIR/'data_dates.json')['dates']
    csvs = list((MODEL_DIR.parents[1]/'CSV_past').glob('horse_racing_data_26*.csv'))
    if report['input_2026_files'] != len(csvs):
        raise ValueError('Published model does not cover current 2026 CSV set')
    if model.meta['training_cutoff_date'] != max(dates[p.stem.rsplit('_', 1)[-1]] for p in csvs):
        raise ValueError('Published model data cutoff is stale')
    from train_diverse_rank import file_key
    all_sources = [p for year in range(model.meta['training_min_year'], model.meta['training_max_year']+1)
                   for p in sorted((MODEL_DIR.parents[1]/'CSV_past').glob(f'horse_racing_data_{year%100:02d}*.csv'))]
    if model.meta['source_signature'] != file_key(all_sources):
        raise ValueError('Training CSV contents/timestamps changed after publication; rebuild the model')
    from production_policy import validate_profit_policy, validate_balanced_policy
    if model.policy.get('selection') == 'adaptive_monthly_balanced':
        validate_balanced_policy(model.policy)
    else:
        validate_profit_policy(model.policy)
    if model.meta['training_max_year'] != 2026 or not model.meta['all_valid_2026_rows_used_in_all_final_models']:
        raise ValueError('2026 final training data coverage is incomplete')
    for kinds in model.seed_history.get('venues', {}).values():
        for kind in kinds.values():
            if any(str(row['date']) > model.meta['training_cutoff_date'] for row in kind.get('history', [])):
                raise ValueError('Pacing seed contains future dates')
    smoke = final_model_smoke(model, MODEL_DIR/'deployment_check')
    _record_validation(model, csvs, smoke)


def final_model_smoke(model, check):
    """名前を変えた過去のレース（偽の未来日）で、配備するモデルの推論の互換性を確かめる（購入・通信なし）。"""
    smoke = []
    future = (datetime.strptime(model.meta['training_cutoff_date'], '%Y%m%d')+timedelta(days=7)).strftime('%Y%m%d')
    for i, case in enumerate(core.read_json(check/'expected.json')['checks']):
        folder = check/case['code']
        entries = pd.read_csv(folder/'entries.csv', dtype=str)
        odds = {p.stem: pd.read_csv(p) for p in folder.glob('*.csv') if p.name != 'entries.csv'}
        # An explicitly renamed fixture checks inference compatibility only;
        # it is never a claim about a real future race or a betting result.
        code = f"{future[2:4]}{case['code'][2:4]}06{i+1:02d}01"
        entries['URLコード'], entries['開催年月日'] = code, future
        entries['年'], entries['競馬場'], entries['回'], entries['日'], entries['レース'] = (
            future[:4], str(int(code[2:4])), '6', str(i+1), '1')
        weight_paths = {}
        if model.body_weight:
            # 馬体重ありモデル: 発表前（単複表に馬体重の列なし）は代替モデル、発表後は本体で予測することを確かめる。
            if model.fallback is None:
                raise ValueError('Body-weight model has no verified fallback model')
            before = model.predict_frame(entries, odds, future)
            meta = before.attrs['winner_rank']
            if (not meta['body_weight_fallback'] or meta['model_sha256'] != model.sha256
                    or meta['fallback_model_sha256'] != model.fallback.sha256):
                raise ValueError('Body-weight fallback path failed')
            previous = entries['前走の馬体重'].map(core.base.parse_num) if '前走の馬体重' in entries else None
            announced = odds['tanpuku'].copy()
            announced['馬体重'] = '470'
            announced['体重増減'] = '+2'
            if previous is not None:
                by_number = dict(zip(pd.to_numeric(entries['馬番']).astype(int), previous))
                announced['体重増減'] = [('+2' if np.isfinite(by_number.get(int(n), np.nan)) else '')
                                       for n in pd.to_numeric(announced['馬番'])]
            odds = dict(odds, tanpuku=announced)
            weight_paths = {'fallback_before_announcement': True}
        predicted = model.predict_frame(entries, odds, future)
        if model.body_weight:
            if predicted.attrs['winner_rank']['body_weight_fallback']:
                raise ValueError('Body-weight model did not use announced weights')
            weight_paths['body_weight_after_announcement'] = True
        np.testing.assert_allclose(predicted[['1着確率', '2着以内確率', '3着以内確率']].sum(), [1., 2., 3.], rtol=0, atol=1e-8)
        if not ((predicted['1着確率'] <= predicted['2着以内確率']+1e-12)
                & (predicted['2着以内確率'] <= predicted['3着以内確率']+1e-12)).all():
            raise ValueError('Incoherent final-model marginals')
        path = write_prediction(predicted, check/'final_model_smoke')
        if prediction_metadata(pd.read_csv(path), path.parent)['model_sha256'] != model.sha256:
            raise ValueError('Final-model CSV sidecar differs')
        try:
            model.validate_prediction_date(case['code'], case['date'])
        except ValueError:
            pass
        else:
            raise ValueError('Final model permitted a training-period prediction')
        smoke.append({'fixture_source': case['code'], 'synthetic_code': code,
                      'probability_sums_and_csv_match': True, 'training_race_rejected': True, **weight_paths,
                      'available_candidate_types': [k for k, v in predicted.attrs['winner_rank']['best_candidates'].items() if v]})
    return smoke


def _record_validation(model, csvs, smoke):
    from ipat_login_info import IPAT_USER_ID, IPAT_PASSCODE, IPAT_PARS_ID
    from discord_webhook_url import DISCORD_WEBHOOK_URL
    from schedule_bets import validate_webhook
    credentials_present = all(isinstance(v, str) and bool(v.strip()) and v.isdigit()
                              for v in (IPAT_USER_ID, IPAT_PASSCODE, IPAT_PARS_ID))
    try:
        validate_webhook(DISCORD_WEBHOOK_URL)
        webhook_valid = True
    except ValueError:
        webhook_valid = False
    core.dump(MODEL_DIR/'deployment_validation.json', {
        'model_sha256': model.sha256, 'training_cutoff_date': model.meta['training_cutoff_date'],
        'input_2026_files': len(csvs), 'valid_2026_races': model.meta['races_by_year']['2026'],
        'stake_yen': 500, 'max_tickets_per_race': model.policy['race_cap'],
        'max_stake_per_race_yen': model.policy['race_cap']*500,
        'purchase_policy': model.policy['name'], 'fixed_five_pool_allocation': False,
        'final_model_smoke': smoke, 'synthetic_smoke_is_not_performance_evaluation': True,
        'ipat_config_values_present': credentials_present, 'discord_webhook_syntax_valid': webhook_valid,
        'authenticated_ipat_login_tested': False,
        'network_requests': 0, 'purchases': 0})
    print('Published model verified', model.meta['training_cutoff_date'], model.meta['races_by_year']['2026'], 'races')
    print('Configured IPAT values present:', credentials_present, '/ Discord syntax valid:', webhook_valid)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity-only', action='store_true')
    args = parser.parse_args()
    validate_parity()
    if not args.parity_only:
        validate_current()
