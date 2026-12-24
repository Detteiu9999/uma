"""Offline selector replay and integrity checks for the profit-priority switch."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import diverse_books as books
from diverse_pacing import decide_in_state, initial_state
from diverse_rank import DiverseRank, MODEL_DIR
from production_policy import profit_policy, validate_profit_policy
import winner_rank_core as core


def main():
    source = MODEL_DIR/'deployment_check/profit_policy_reference.json.gz'
    with gzip.open(source, 'rt', encoding='utf-8') as stream:
        reference = json.load(stream)
    policy = profit_policy()
    state = initial_state(policy, reference['test_year'])
    purchases = []
    with patch.object(books, 'better_equivalent_quote', side_effect=lambda bet, *args: dict(bet)):
        for meta in reference['cases']:
            bets, record = decide_in_state(state, policy, reference['seed'], meta, [], [], {})
            if len(bets) > 2 or sum(b['stake_yen'] for b in bets) > 1000:
                raise ValueError('Approved race budget exceeded')
            if not all(not d or d < meta['race_date'] for d in record['history_max_dates'].values()):
                raise ValueError('Same/future-day policy history')
            purchases.extend([meta['race_code'], b['式別'], b['買い目']] for b in bets)
    if sorted(purchases) != reference['expected_purchase_keys']:
        raise ValueError('Production profit selector differs from the researched selector')
    model = DiverseRank()
    validate_profit_policy(model.policy)
    change = core.read_json(MODEL_DIR/'profit_policy_change.json')
    old_meta = core.read_json(Path(change['backup_directory'])/'model_meta.json')
    policy_only_bundle = model.meta.get('weights_retrained_for_policy_change') is False
    if policy_only_bundle and change['new_model_pointer']['bundle_sha256'] != model.sha256:
        raise ValueError('The requested profit policy is not the active model')
    unchanged = model.meta['artifact_sha256'] == old_meta['artifact_sha256']
    if policy_only_bundle and not unchanged:
        raise ValueError('Policy switch changed trained artifacts')
    core.dump(MODEL_DIR/'profit_policy_validation.json', {'active_policy': model.policy['name'],
        'model_sha256': model.sha256, 'replayed_races': len(reference['cases']),
        'matched_research_purchase_units': len(purchases), 'research_selector_matches': True,
        'quote_routing_is_validated_separately': True, 'maximum_units_per_race': 2,
        'stake_per_unit_yen': 500, 'max_stake_per_race_yen': 1000,
        'trained_artifacts_unchanged': unchanged, 'policy_only_switch_bundle': policy_only_bundle,
        'training_cutoff_date': model.meta['training_cutoff_date'],
        'network_requests': 0, 'authenticated_ipat_requests': 0, 'actual_purchases': 0})
    print('PROFIT POLICY VERIFIED:', len(reference['cases']), 'race replays;', len(purchases),
          'matching purchase units; maximum 500x2; learned artifacts unchanged:', unchanged)


if __name__ == '__main__':
    main()
