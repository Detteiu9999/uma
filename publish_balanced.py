"""Back up and publish the formal balanced purchase policy without placing votes."""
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def backup():
    folder = ROOT/'models'/('balanced_backup_'+datetime.now(JST).strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(parents=True)
    names = ('production_policy.py', 'diverse_rank.py', 'diverse_pacing.py', 'diverse_books.py',
        'schedule_bets.py', 'ipat_auto_bet.py', 'train_diverse_rank.py', 'verification/validate_diverse_rank.py',
        'tests/test_diverse_rank.py', 'run_daily_predictions.bat', 'run_auto_bet.bat', 'run_daily_auto_bet.bat',
        'update_and_train_diverse.bat', '収支重視本番運用.md', 'diverse_rank本番運用.md', '手順書.md')
    hashes = {}
    for name in names:
        if (ROOT/name).exists():
            target = folder/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/name, target)
            hashes[name] = sha(ROOT/name)
    pointer = core.read_json(MODEL/'current.json')
    shutil.copy2(MODEL/'current.json', folder/'current.json')
    shutil.copy2(MODEL/pointer['directory']/'meta.json', folder/'meta.json')
    for name in ('training_report.json', 'deployment_manifest.json', 'deployment_validation.json'):
        if (MODEL/name).exists():
            shutil.copy2(MODEL/name, folder/name)
    states = list((ROOT/'suggestions/diverse_state').glob('pacing_*.json'))
    for state in states:
        target = folder/'pacing'/state.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(state, target)
    core.dump(MODEL/'balanced_change.json', {'backup_directory': str(folder), 'previous_pointer': pointer,
        'previous_source_sha256': hashes, 'pacing_states_backed_up': [str(p) for p in states],
        'requested_policy': 'balanced_with_wide_excluding_fukushima', 'stake_yen': 500, 'race_cap': 2,
        'actual_purchases': 0})
    print('BALANCED BACKUP', folder, 'pacing files', len(states))


def publish():
    from diverse_rank import DiverseRank, fingerprint
    from production_policy import balanced_policy
    change = core.read_json(MODEL/'balanced_change.json')
    old = DiverseRank()
    policy = balanced_policy()
    if old.policy == policy:
        print('Balanced policy already active', old.directory)
        return
    archive = MODEL/'balanced_staging/history.json.gz'
    if not archive.exists():
        raise ValueError('Build the audited balanced history archive before publishing')
    version = 'versions/'+old.meta['training_cutoff_date']+'_balanced_'+datetime.now(JST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    folder = MODEL/version
    folder.mkdir(parents=True)
    for name in old.meta['artifact_sha256']:
        shutil.copy2(old.directory/name, folder/name)
    shutil.copy2(archive, folder/'balanced_history.json.gz')
    meta = copy.deepcopy(old.meta)
    meta.pop('bundle_sha256')
    meta['artifact_sha256']['balanced_history.json.gz'] = sha(folder/'balanced_history.json.gz')
    meta.update(policy=policy, previous_policy_bundle_sha256=old.sha256,
        policy_changed_at=datetime.now(JST).isoformat(), weights_retrained_for_policy_change=False)
    meta['bundle_sha256'] = fingerprint(meta)
    core.dump(folder/'meta.json', meta)
    model = DiverseRank(folder, resolve_current=False)
    for name, digest in old.meta['artifact_sha256'].items():
        if model.meta['artifact_sha256'][name] != digest:
            raise ValueError('Learned artifact changed during policy-only publication')
    model.balanced_selector.snapshot('202611')
    _atomic_json(MODEL/'current.json', {'directory': version, 'bundle_sha256': model.sha256})
    from diverse_pacing import file_lock, ensure_state_policy
    migrated = []
    for path in (ROOT/'suggestions/diverse_state').glob('pacing_*.json'):
        with file_lock(path.with_suffix('.lock')):
            state = core.read_json(path)
            race_decisions = copy.deepcopy(state['races'])
            ensure_state_policy(state, policy, path, persist=True)
            if state['races'] != race_decisions:
                raise ValueError('Migration modified previous race decisions')
            _atomic_json(path, state)
            migrated.append({'path': str(path), 'preserved_decisions': len(race_decisions)})
    report = core.read_json(MODEL/'training_report.json')
    report.update(version=version, bundle_sha256=model.sha256, purchase_policy=policy['name'],
                  weights_retrained_for_policy_change=False)
    _atomic_json(MODEL/'training_report.json', report)
    change.update(new_pointer={'directory': version, 'bundle_sha256': model.sha256}, policy=policy,
        learned_artifacts_unchanged=True, training_cutoff_date=model.meta['training_cutoff_date'],
        history_sha256=sha(archive), actual_purchases=0)
    change['migrated_pacing_states'] = migrated
    _atomic_json(MODEL/'balanced_change.json', change)
    print('BALANCED PUBLISHED', folder, model.sha256, 'excluded venue03; 500yen x max2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('backup', 'publish'))
    {'backup': backup, 'publish': publish}[parser.parse_args().action]()
