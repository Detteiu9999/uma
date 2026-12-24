"""Back up the deployment and republish the same learned weights with a profit policy."""
import argparse
import copy
from datetime import datetime
import hashlib
from pathlib import Path
import shutil
import uuid

import winner_rank_core as core
from winner_rank import JST, _atomic_json

ROOT = Path(__file__).resolve().parent
MODEL = ROOT/'models/diverse_rank'


def backup():
    folder = ROOT/'models'/('profit_policy_backup_'+datetime.now(JST).strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(parents=True)
    names = ('diverse_rank.py', 'diverse_pacing.py', 'schedule_bets.py', 'predict_model.py', 'train_diverse_rank.py',
             'verification/validate_diverse_rank.py', 'verification/finalize_diverse_deployment.py', 'tests/test_diverse_rank.py',
             'diverse_rank本番運用.md', '手順書.md', 'run_auto_bet.bat', 'run_daily_auto_bet.bat')
    hashes = {}
    for name in names:
        source = ROOT/name
        target = folder/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    old = core.read_json(MODEL/'current.json')
    shutil.copy2(MODEL/'current.json', folder/'model_current.json')
    shutil.copy2(MODEL/old['directory']/'meta.json', folder/'model_meta.json')
    for name in ('training_report.json', 'deployment_manifest.json', 'deployment_validation.json'):
        if (MODEL/name).exists():
            shutil.copy2(MODEL/name, folder/name)
    state_dir = ROOT/'suggestions/diverse_state'
    states = list(state_dir.glob('pacing_*.json')) if state_dir.exists() else []
    for state in states:
        target = folder/'pacing_state'/state.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(state, target)
    core.dump(MODEL/'profit_policy_change.json', {'backup_directory': str(folder), 'original_source_sha256': hashes,
        'previous_model_pointer': old, 'existing_pacing_state_files': [str(p) for p in states],
        'requested_stake_yen': 500, 'approved_max_tickets_per_race': 2, 'approved_max_stake_per_race_yen': 1000})
    print('PROFIT POLICY BACKUP', folder, 'pacing files', len(states))


def publish():
    from diverse_rank import DiverseRank, fingerprint
    from production_policy import profit_policy
    old = DiverseRank()
    if old.policy.get('mode') == 'profit_priority':
        print('Profit-priority policy already published', old.directory)
        return
    policy = profit_policy()
    version = 'versions/'+old.meta['training_cutoff_date']+'_profit_'+datetime.now(JST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    folder = MODEL/version
    folder.mkdir(parents=True)
    for name in old.meta['artifact_sha256']:
        shutil.copy2(old.directory/name, folder/name)
    meta = copy.deepcopy(old.meta)
    meta.pop('bundle_sha256')
    meta.update({'policy': policy, 'policy_changed_at': datetime.now(JST).isoformat(),
                 'previous_policy_bundle_sha256': old.sha256, 'weights_retrained_for_policy_change': False})
    meta['bundle_sha256'] = fingerprint(meta)
    core.dump(folder/'meta.json', meta)
    model = DiverseRank(folder, resolve_current=False)
    if model.meta['artifact_sha256'] != old.meta['artifact_sha256']:
        raise ValueError('Policy-only change altered model weights or data artifacts')
    _atomic_json(MODEL/'current.json', {'directory': version, 'bundle_sha256': model.sha256})
    report = core.read_json(MODEL/'training_report.json')
    report.update({'model_training_version': report.get('model_training_version', report['version']),
                   'version': version, 'bundle_sha256': model.sha256, 'purchase_policy': policy['name'],
                   'weights_retrained_for_policy_change': False})
    _atomic_json(MODEL/'training_report.json', report)
    change = core.read_json(MODEL/'profit_policy_change.json')
    change.update({'new_model_pointer': {'directory': version, 'bundle_sha256': model.sha256},
                   'policy': policy, 'learned_artifacts_unchanged': True,
                   'training_cutoff_date': model.meta['training_cutoff_date'], 'actual_purchases': 0})
    _atomic_json(MODEL/'profit_policy_change.json', change)
    print('PROFIT POLICY PUBLISHED', folder, '500yen x maximum2', model.sha256)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('backup', 'publish'))
    args = parser.parse_args()
    {'backup': backup, 'publish': publish}[args.action]()
