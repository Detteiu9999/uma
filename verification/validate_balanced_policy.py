"""Offline whole-period production selector parity; no authentication or votes."""
import argparse
from collections import Counter
import copy
import gzip
from pathlib import Path

import pandas as pd

import winner_rank_core as core
from diverse_pacing import decide_in_state, initial_state, ensure_state_policy
from production_policy import balanced_policy, purchase_excluded

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'models/diverse_rank'


def replay():
    with gzip.open(MODEL/'deployment_check/balanced_reference.json.gz', 'rt', encoding='utf-8') as stream:
        import json
        reference = json.load(stream)
    policy, seed, units, excluded, races = balanced_policy(), {}, 0, 0, 0
    for block in reference['years']:
        state = initial_state(policy, block['year'])
        for case in sorted(block['races'], key=lambda c: (c['date'], c['code'])):
            quotes = {'umaren': pd.DataFrame(case['pair_prices'], columns=['馬番1', '馬番2', '馬連オッズ']),
                'wakuren': pd.DataFrame(case['frame_prices'], columns=['枠番1', '枠番2', '枠連オッズ'])}
            metadata = {'race_code': case['code'], 'race_date': case['date'], 'model_sha256': 'offline-research-replay',
                'best_candidates': case['candidates'], 'balanced': {'snapshot_month': case['date'][:6],
                    'choices': {}, 'gates': case['gates'], 'wide_candidate': case['wide']}}
            bets, record = decide_in_state(state, policy, seed, metadata, case['numbers'], case['frames'], quotes)
            actual = Counter((b['allocation_type'], b['式別'], b['買い目']) for b in bets)
            expected = Counter(tuple(row) for row in case['expected_keys'])
            if actual != expected:
                raise ValueError('Balanced selection differs from research: '+case['code']+' '+str(actual)+' '+str(expected))
            if len(bets) > 2 or sum(b['stake_yen'] for b in bets) > 1000:
                raise ValueError('Purchase cap exceeded')
            if purchase_excluded(case['code']):
                excluded += 1
                if bets:
                    raise ValueError('Excluded venue produced a purchase')
            if any(day and day >= case['date'] for day in record['history_max_dates'].values()):
                raise ValueError('Pacing history includes evaluation day')
            units += len(bets)
            races += 1
        seed = block['next_seed']
        print('PRODUCTION REPLAY MATCH', block['year'], 'cumulative units', units, flush=True)
    migration = []
    for path in (ROOT/'suggestions/diverse_state').glob('pacing_*.json'):
        old = core.read_json(path)
        state = copy.deepcopy(old)
        ensure_state_policy(state, policy)
        if state['races'] != old['races']:
            raise ValueError('State migration changed historical race decisions')
        migration.append({'path': str(path), 'preserved_race_decisions': len(state['races'])})
    value = {'evaluated_races': races, 'matching_units': units, 'excluded_fukushima_races': excluded,
        'research_and_production_match': True, 'stake_yen': 500, 'maximum_per_race_yen': 1000,
        'migration_checks': migration, 'actual_purchases': 0}
    core.dump(MODEL/'balanced_validation.json', value)
    print('BALANCED VERIFIED', value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    replay()
