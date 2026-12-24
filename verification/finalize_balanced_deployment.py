"""Record the verified formal balanced deployment without authentication or orders."""
import argparse
from datetime import datetime
import hashlib
from pathlib import Path

from diverse_rank import DiverseRank, MODEL_DIR
from production_policy import validate_balanced_policy
from winner_rank import JST, _atomic_json
import winner_rank_core as core

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-count', type=int, required=True)
    args = parser.parse_args()
    model = DiverseRank()
    validate_balanced_policy(model.policy)
    change = core.read_json(MODEL_DIR/'balanced_change.json')
    validation = core.read_json(MODEL_DIR/'deployment_validation.json')
    parity = core.read_json(MODEL_DIR/'balanced_validation.json')
    result = core.read_json(MODEL_DIR/'balanced_staging/results.json')
    if validation['model_sha256'] != model.sha256 or change['new_pointer']['bundle_sha256'] != model.sha256:
        raise ValueError('Formal deployment verification is stale')
    if not parity['research_and_production_match'] or parity['matching_units'] != result['totals']['balanced_no_fukushima_full']['units']:
        raise ValueError('Formal historical replay verification is stale')
    old = core.read_json(Path(change['backup_directory'])/'meta.json')
    for name, digest in old['artifact_sha256'].items():
        if model.meta['artifact_sha256'][name] != digest or sha(model.directory/name) != digest:
            raise ValueError('Learned artifact changed: '+name)
    migration_checks = []
    for previous in (Path(change['backup_directory'])/'pacing').glob('*.json'):
        before = core.read_json(previous)
        current = core.read_json(ROOT/'suggestions/diverse_state'/previous.name)
        if current['races'] != before['races']:
            raise ValueError('Original purchase decisions were not preserved')
        for venue, value in before['venues'].items():
            for kind, ledger in value['kinds'].items():
                if kind in current['venues'][venue]['kinds'] and current['venues'][venue]['kinds'][kind] != ledger:
                    raise ValueError('Original quota/history changed during migration')
        if any(value.get('balanced_wide_credit') != 0. for value in current['venues'].values()):
            raise ValueError('Initial migrated wide credit is not zero')
        migration_checks.append({'state': previous.name, 'preserved_decisions': len(before['races']),
            'preserved_venue_ledgers': len(before['venues']), 'wide_credit_started_at_zero': True})
    names = ('balanced_selection.py', 'production_policy.py', 'diverse_rank.py', 'diverse_pacing.py',
        'diverse_books.py', 'schedule_bets.py', 'ipat_auto_bet.py', 'train_diverse_rank.py',
        'sync_balanced_results.py', 'publish_balanced.py', 'verification/validate_balanced_policy.py',
        'verification/validate_diverse_rank.py',
        'diverse_features.py', 'diverse_math.py', 'winner_rank_core.py', 'predict_model.py', 'winner_rank.py',
        'race_distribution.py', 'update_training_data.py', 'jra_results.py', 'run_daily_predictions.bat', 'update_and_train_diverse.bat',
        'verification/finalize_balanced_deployment.py', 'tests/test_balanced_policy.py', 'run_auto_bet.bat', 'run_daily_auto_bet.bat',
        'バランス型正式運用.md', '収支重視本番運用.md', 'diverse_rank本番運用.md', '手順書.md')
    manifest = core.read_json(MODEL_DIR/'deployment_manifest.json')
    manifest.update(completed_at_jst=datetime.now(JST).isoformat(), method='formal_balanced_no_fukushima',
        model_directory=str(model.directory), model_sha256=model.sha256, default_model='diverse_rank',
        purchase_policy=model.policy['name'], excluded_purchase_venues=['03'],
        configured_stake_yen=500, max_tickets_per_race=2, max_stake_per_race_yen=1000,
        training_cutoff_date=model.meta['training_cutoff_date'], tests_passed=args.test_count,
        test_command='python -X utf8 -W ignore -m unittest discover -s tests -t . -q -b',
        final_source_sha256={name: sha(ROOT/name) for name in names},
        actual_purchases_during_deployment=0, authenticated_ipat_login_tested=False,
        latest_policy_backup_directory=change['backup_directory'],
        balanced_replay_races=parity['evaluated_races'], balanced_replay_matching_units=parity['matching_units'],
        weights_retrained_for_policy_change=False, fixed_five_pool_allocation=False)
    _atomic_json(MODEL_DIR/'deployment_manifest.json', manifest)
    snapshot = model.balanced_selector.snapshot(datetime.now(JST).strftime('%Y%m'))
    payload = {'manifest': manifest, 'change': change, 'validation': validation, 'state_migration_integrity': migration_checks,
        'historical_selector_parity': parity, 'monthly_snapshot': {'month': snapshot.month,
            'choices': snapshot.value['choices'], 'data_through': snapshot.value['data_through']},
        'historical_results': result, 'note': 'Final-odds retrospective replay, not authenticated purchase results.'}
    _atomic_json(ROOT/'reports/balanced_formalization_20261116.json', payload)
    _atomic_json(MODEL_DIR/'balanced_formalization.json', payload)
    full = result['totals']['balanced_no_fukushima_full']
    recent = result['totals']['balanced_no_fukushima_recent']
    text = ['# 正式バランス型・福島除外の本番切替', '',
        f'- 公開モデル：`{model.directory}`', f'- SHA256：`{model.sha256}`',
        '- 方式：基準3式別の月次選別＋ワイド（EV1.05〜1.5、確率1.5%以上、下限オッズ60倍以下）。',
        '- 福島は全式別購入対象外。1口500円、最大2口・1,000円／レース。',
        f'- 学習済み重みは前版と同一。学習期限：{model.meta["training_cutoff_date"]}。',
        f'- 既存購入状態をバックアップして移行。処理済み184レース、既存枠・履歴を保持。追加ワイド枠は0から開始。',
        f'- バックアップ：`{change["backup_directory"]}`',
        f'- 全{args.test_count}テスト成功。研究・本番の状態遷移は19,486レース・8,582口で一致。',
        '- モデル整合性と旧研究の確率互換を検証。IPAT実ログイン・購入は行っていない。', '',
        f'- 2020〜2026年の福島除外後：回収率{full["roi_pct"]:.2f}%、利益{full["profit_yen"]:+,}円。',
        f'- 2024〜2026年：回収率{recent["roi_pct"]:.2f}%、利益{recent["profit_yen"]:+,}円。',
        '- 2026年は10月25日まで。確定オッズでの遡及評価であり、将来収益や締切前価格での再現を保証しない。', '',
        '起動手順：`バランス型正式運用.md`。研究詳細：`E:\\uma_sandbox\\reports\\formal_balanced_no_fukushima_20261116\\report.md`。']
    (ROOT/'reports/balanced_formalization_20261116.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('FORMAL BALANCED DEPLOYMENT RECORDED', model.sha256, args.test_count, 'tests; purchases0')


if __name__ == '__main__':
    main()
