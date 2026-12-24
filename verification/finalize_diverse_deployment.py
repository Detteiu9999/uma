"""Record the verified deployment without storing credentials or placing votes."""
import argparse
from datetime import datetime
import hashlib
import platform
import shutil
from pathlib import Path

import lightgbm
import numpy
import pandas
import xgboost

import winner_rank_core as core
from diverse_rank import DiverseRank, MODEL_DIR
from winner_rank import JST

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-count', required=True, type=int)
    args = parser.parse_args()
    model = DiverseRank()
    validation = core.read_json(MODEL_DIR/'deployment_validation.json')
    parity = core.read_json(MODEL_DIR/'portable_parity_validation.json')
    report = core.read_json(MODEL_DIR/'training_report.json')
    if validation['model_sha256'] != model.sha256 or report['bundle_sha256'] != model.sha256:
        raise ValueError('Final deployment validation is stale')
    names = ('diverse_rank.py', 'diverse_features.py', 'diverse_math.py', 'diverse_books.py', 'diverse_pacing.py',
             'train_diverse_rank.py', 'update_training_data.py', 'verification/validate_diverse_rank.py',
             'verification/finalize_diverse_deployment.py', 'verification/audit_diverse_training_exclusions.py',
             'winner_rank_core.py', 'uma.py', 'uma_past.py',
             'predict_model.py', 'winner_rank.py', 'schedule_bets.py', 'suggest_bets.py', 'ipat_auto_bet.py',
             'race_distribution.py', 'run_daily_predictions.bat', 'run_auto_bet.bat', 'run_daily_auto_bet.bat',
             'update_and_train_diverse.bat', 'tests/test_diverse_rank.py', 'tests/test_winner_rank.py',
             'diverse_rank本番運用.md', '収支重視本番運用.md', '手順書.md', 'production_policy.py',
             'switch_profit_policy.py', 'tests/test_profit_priority_policy.py', 'verification/validate_profit_policy.py')
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
    data_progress = core.read_json(MODEL_DIR/'data_update/progress.json')
    manifest_path = MODEL_DIR/'deployment_manifest.json'
    manifest = core.read_json(manifest_path)
    manifest.setdefault('original_deployment_method', manifest.get('method'))
    manifest.update({'completed_at_jst': datetime.now(JST).isoformat(), 'final_source_sha256': hashes,
        'method': 'profit_priority_diverse_rank' if model.policy.get('mode') == 'profit_priority' else manifest.get('method'),
        'model_directory': str(model.directory), 'model_sha256': model.sha256,
        'training_cutoff_date': model.meta['training_cutoff_date'],
        'input_2026_files': model.meta['input_2026_files'], 'valid_2026_races': model.meta['races_by_year']['2026'],
        'valid_2026_rows': model.meta['rows_by_year']['2026'], 'total_training_rows': sum(model.meta['rows_by_year'].values()),
        'test_command': 'python -X utf8 -W ignore -m unittest discover -s tests -t . -q', 'tests_passed': args.test_count,
        'portable_parity_cases': len(parity['checks']), 'final_smoke_cases': len(validation['final_model_smoke']),
        'configured_stake_yen': 500, 'max_tickets_per_race': model.policy['race_cap'],
        'max_stake_per_race_yen': 500*model.policy['race_cap'], 'purchase_policy': model.policy['name'],
        'fixed_five_pool_allocation': model.policy.get('mode') != 'profit_priority', 'default_model': 'diverse_rank',
        'authenticated_ipat_login_tested': False, 'actual_purchases_during_deployment': 0,
        'initial_2026_files': 2688, 'new_2026_result_files': model.meta['input_2026_files']-2688,
        'existing_csv_status_repairs': len(data_progress.get('repaired_existing_codes', [])),
        'additional_flat_races_enabled_by_status_repair': model.meta['races_by_year']['2026']-2555,
        'data_repair_progress': str(MODEL_DIR/'data_update/progress.json'),
        'package_versions': {'python': platform.python_version(), 'numpy': numpy.__version__,
            'pandas': pandas.__version__, 'lightgbm': lightgbm.__version__, 'xgboost': xgboost.__version__}})
    core.dump(manifest_path, manifest)
    output = ROOT/'reports/diverse_rank_deployment_20261028.json'
    change_path = MODEL_DIR/'profit_policy_change.json'
    if model.policy.get('mode') == 'profit_priority' and change_path.exists():
        change = core.read_json(change_path)
        backup = Path(change['backup_directory'])/'initial_deployment_report.json'
        if output.exists() and not backup.exists():
            shutil.copy2(output, backup)
        selector = core.read_json(MODEL_DIR/'profit_policy_validation.json')
        if selector['model_sha256'] != model.sha256:
            raise ValueError('Profit selector validation is stale')
        manifest['latest_purchase_policy_change'] = str(change_path)
        manifest['latest_policy_backup_directory'] = change['backup_directory']
        core.dump(manifest_path, manifest)
        core.dump(ROOT/'reports/profit_priority_switch_20261028.json', {
            'manifest': manifest, 'policy_change': change, 'selector_validation': selector,
            'model_validation': validation})
    core.dump(output, {**manifest, 'validation': validation, 'training': report})
    print('Final deployment recorded', output, model.meta['training_cutoff_date'], model.sha256)


if __name__ == '__main__':
    main()
