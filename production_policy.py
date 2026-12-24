"""Validated production purchase strategy; shared by publishing and retraining."""
import hashlib
import json

EXCLUDED_PURCHASE_VENUES = ('03',)


def purchase_excluded(code):
    code = str(code)
    if len(code) == 12 and code.isdigit():
        return code[4:6] in EXCLUDED_PURCHASE_VENUES
    if len(code) == 10 and code.isdigit():
        return code[2:4] in EXCLUDED_PURCHASE_VENUES
    raise ValueError('Invalid race identifier for purchase exclusion')


def previous_five_pool_signature():
    values = {'rates': {'枠連': .3, '馬連': .05, 'ワイド': .05, '3連複': .05, '馬単': .05},
              'family_by_type': {'枠連': 'speed_projected', '馬連': 'speed', 'ワイド': 'speed', '3連複': 'cross', '馬単': 'speed'},
              'buffer': 2, 'window': 512, 'race_cap': 1}
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def profit_policy():
    return {'name': 'profit_priority_anchor_add', 'mode': 'profit_priority',
            'research_recipe': 'add_pair_trio_r0.05_broad_expert_b0',
            'anchor_type': '枠連', 'rates': {'枠連': .5, '馬連': .05, '3連複': .05},
            'family_by_type': {'枠連': 'speed_projected', '馬連': 'speed', '3連複': 'cross'},
            'buffer': 8, 'buffer_by_type': {'枠連': 8, '馬連': 0, '3連複': 0},
            'window': 512, 'race_cap': 2, 'stake_yen': 500,
            'min_probability': .015, 'min_ev': 1.05, 'max_ev': 1.5, 'max_odds': 100., 'frame_min_odds': 10.,
            'family_selection_through_year': 2025,
            'migrate_from_signatures': [previous_five_pool_signature()]}


def validate_profit_policy(policy):
    expected = profit_policy()
    for key in ('mode', 'name', 'anchor_type', 'rates', 'family_by_type', 'buffer', 'buffer_by_type',
                'window', 'race_cap', 'stake_yen', 'min_probability', 'min_ev', 'max_ev', 'max_odds', 'frame_min_odds'):
        if policy.get(key) != expected[key]:
            raise ValueError('Profit-priority production policy differs: '+key)


def profit_priority_signature():
    p = profit_policy()
    keys = ('rates', 'family_by_type', 'buffer', 'window', 'race_cap', 'mode', 'anchor_type', 'buffer_by_type')
    return hashlib.sha256(json.dumps({k: p[k] for k in keys}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def balanced_policy():
    policy = profit_policy()
    policy.update(name='balanced_no_fukushima', selection='adaptive_monthly_balanced',
        research_recipe='adaptive_monthly_plus_raw_wide_ev105_150_odds60_exclude03',
        excluded_venues=list(EXCLUDED_PURCHASE_VENUES),
        wide={'rate': .05, 'min_probability': .015, 'min_ev': 1.05, 'max_ev': 1.5, 'max_odds': 60.,
              'family': 'speed_cross_joint_mean', 'priority': 'after_filtered_base', 'initial_credit': 0.},
        migrate_from_signatures=[previous_five_pool_signature(), profit_priority_signature()])
    return policy


def validate_balanced_policy(policy):
    expected = balanced_policy()
    for key, value in expected.items():
        if key == 'migrate_from_signatures':
            continue
        if policy.get(key) != value:
            raise ValueError('Balanced production policy differs: '+key)
