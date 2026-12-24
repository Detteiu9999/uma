import copy
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import balanced_selection as selector
import diverse_books as books
from diverse_pacing import decide_in_state, ensure_state_policy, initial_state, venue_state
from production_policy import balanced_policy, profit_policy, purchase_excluded, validate_balanced_policy
from tests.test_diverse_rank import metadata, quotes
import ipat_auto_bet as ipat
import schedule_bets as scheduler


class BalancedPacingTests(unittest.TestCase):
    def inputs(self, code='2605050101'):
        p = balanced_policy()
        q = books.normalize_quotes(quotes(), [1, 2, 3], [1, 2, 3])
        m = metadata(code, '20261107')
        gates = {}
        for kind in p['rates']:
            raw = m['best_candidates'][kind]
            routed = books.better_equivalent_quote(raw, [1, 2, 3], [1, 2, 3], q)
            gates[kind] = {'keep': kind != '枠連', 'row': {'式別': routed['式別'], '買い目': routed['買い目'],
                'オッズ': routed['オッズ'], 'allocation_type': kind, 'date': '20261107'}}
        m['balanced'] = {'snapshot_month': '202611', 'choices': {k: 'fixture' for k in p['rates']}, 'gates': gates,
            'wide_candidate': {'式別': 'ワイド', '買い目': '1-2', '的中確率(推定)': .3, 'オッズ': 4.,
                '期待値': 1.2, 'score': .05, 'allocation_type': 'ワイド', 'stake_yen': 500, 'source_family': 'speed_cross_joint_mean'}}
        state = initial_state(p, 2026)
        v = venue_state(state, p, {}, code, '20261107')
        v['kinds']['枠連']['credit'] = .5
        v['kinds']['馬連']['credit'] = .95
        v['kinds']['3連複']['credit'] = .95
        v['balanced_wide_credit'] = .95
        return p, q, m, state, v

    def test_filtered_base_credit_is_spent_in_shadow_and_wide_fills_empty_slot(self):
        p, q, m, state, v = self.inputs()
        bets, record = decide_in_state(state, p, {}, m, [1, 2, 3], [1, 2, 3], q)
        self.assertEqual(len(bets), 2)
        self.assertEqual([r['allocation_type'] for r in bets], ['馬連', 'ワイド'])
        self.assertEqual(len(record['shadow_base_bets']), 2)
        self.assertAlmostEqual(v['kinds']['枠連']['credit'], 0.)
        self.assertAlmostEqual(v['balanced_wide_credit'], 0.)
        again, same = decide_in_state(state, p, {}, m, [], [], {})
        self.assertEqual(again, bets)
        self.assertEqual(same, record)

    def test_fukushima_outputs_no_bets_but_preserves_pre_race_shadow_history(self):
        p, q, m, state, _ = self.inputs('2603010101')
        bets, record = decide_in_state(state, p, {}, m, [1, 2, 3], [1, 2, 3], q)
        self.assertEqual(bets, [])
        self.assertTrue(record['excluded_venue'])
        self.assertTrue(record['shadow_base_bets'])
        again, _ = decide_in_state(state, p, {}, m, [], [], {})
        self.assertEqual(again, [])

    def test_old_fukushima_cached_bets_are_not_returned(self):
        p, _, m, state, _ = self.inputs('2603010101')
        previous = {'bets': [{'式別': '枠連', '買い目': '枠1-枠2'}]}
        state['races']['20'+m['race_code']] = copy.deepcopy(previous)
        bets, _ = decide_in_state(state, p, {}, m, [], [], {})
        self.assertEqual(bets, [])
        self.assertEqual(state['races']['20'+m['race_code']], previous)

    def test_migration_keeps_old_balances_and_decisions_and_starts_wide_at_zero(self):
        old = profit_policy()
        state = initial_state(old, 2026)
        v = venue_state(state, old, {}, '2605050101', '20261107')
        v['kinds']['枠連']['credit'] = 2.5
        state['races']['202605050101'] = {'bets': []}
        before = copy.deepcopy(state)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'pacing_2026.json'
            ensure_state_policy(state, balanced_policy(), path, persist=True)
            archived = list((path.parent/'archive').glob('*.json'))
            self.assertEqual(json.loads(archived[0].read_text(encoding='utf-8')), before)
        self.assertEqual(state['races'], before['races'])
        self.assertEqual(v['kinds']['枠連']['credit'], 2.5)
        self.assertEqual(v['balanced_wide_credit'], 0.)

    def test_policy_has_exact_approved_limits_and_exclusion(self):
        p = balanced_policy()
        validate_balanced_policy(p)
        self.assertTrue(purchase_excluded('202603010101'))
        self.assertTrue(purchase_excluded('2603010101'))
        self.assertFalse(purchase_excluded('202605050101'))
        p['wide']['max_odds'] = 100.
        with self.assertRaises(ValueError):
            validate_balanced_policy(p)


class ExcludedVoteTests(unittest.TestCase):
    def test_purchase_wrapper_blocks_before_session_or_login(self):
        with patch.object(ipat, 'IpatSession') as session:
            with self.assertRaisesRegex(ipat.IpatError, '福島'):
                ipat.buy_race_bets('202603010101', [{'式別': '馬連', '買い目': '1-2'}])
        session.assert_not_called()

    def test_low_level_meeting_submission_blocks_before_http(self):
        session = ipat.IpatSession.__new__(ipat.IpatSession)
        session.race_state = Mock()
        with self.assertRaisesRegex(ipat.IpatError, '福島'):
            session.place_bets({'jyo_char': '3'}, 1, [('ワイド', (1, 2))])
        session.race_state.assert_not_called()

    def test_scheduler_blocks_even_a_cached_old_buy_intent(self):
        race = scheduler.Race('202603010101', 'fixture', datetime.now(scheduler.JST)+timedelta(hours=1))
        state = {'bets': [{'式別': 'ワイド', '買い目': '1-2'}], 'auto_bet_started_at': 'prior-unknown'}
        with tempfile.TemporaryDirectory() as tmp, patch.object(scheduler, 'buy_race_bets') as buy:
            scheduler.auto_bet_race(race, state, Path(tmp)/'state.json')
        buy.assert_not_called()
        self.assertTrue(state['purchase_excluded'])
        self.assertEqual(state['auto_bet_started_at'], 'prior-unknown')

    def test_only_fukushima_day_does_not_create_an_authenticated_session(self):
        race = scheduler.Race('202603010101', 'excluded-fixture', datetime.now(scheduler.JST)+timedelta(hours=1))
        http = Mock()
        http.headers = {}
        with patch('sys.argv', ['schedule_bets.py', '--model', 'legacy', '--auto-bet']), \
             patch.object(scheduler, 'discover_race_ids', return_value=[race.race_id]), \
             patch.object(scheduler, 'fetch_schedule', return_value=race), \
             patch.object(scheduler, 'validate_webhook', return_value='fixture'), \
             patch.object(scheduler, 'post_schedule'), patch.object(scheduler, 'summarize_day'), \
             patch.object(scheduler, 'process_race'), patch.object(scheduler, 'due', return_value=True), \
             patch.object(scheduler.time, 'sleep'), patch.object(scheduler, 'IpatSession') as auth, \
             patch.object(scheduler.requests, 'Session') as network:
            network.return_value.__enter__.return_value = http
            scheduler.main()
        auth.assert_not_called()


class PortableSnapshotTests(unittest.TestCase):
    def data(self):
        return selector.normalize(pd.DataFrame({'date': ['20261001'], 'venue': ['05'], 'allocation_type': ['枠連'],
            selector.P: [.1], 'オッズ': [12.], 'speed_p': [.1], 'cross_p': [.1], 'public_p': [.1],
            'field_size': [16], 'favorite_p': [.3], 'entropy': [.8], 'distance': [1600.], 'going': [1.],
            'turf': [1.], 'race_no': [10], 'hit': [False], 'return_yen': [0], 'stake_yen': [500],
            'mask_bits': [1], 'unit_id': ['fixture'], 'race_code': ['2605050110']}))

    def test_snapshot_does_not_use_current_month_labels(self):
        data = self.data()
        expected = selector.build_snapshot(data, '202611')
        changed = data.copy()
        changed['date'] = '20261102'
        changed['day'] = pd.Timestamp('2026-11-02')
        changed['hit'], changed['return_yen'] = True, 1000000
        actual = selector.build_snapshot(pd.concat([data, changed], ignore_index=True), '202611')
        self.assertEqual(actual, expected)

    def test_snapshot_month_mismatch_is_rejected(self):
        data = self.data()
        snapshot = selector.Snapshot(selector.build_snapshot(data.iloc[:0], '202611'))
        with self.assertRaises(ValueError):
            snapshot.decide(data)

    def test_shared_monthly_predictor_is_serialized_across_race_threads(self):
        data = self.data()
        snapshot = selector.Snapshot(selector.build_snapshot(data.iloc[:0], '202610'))
        active, overlap = [0], [False]
        guard = threading.Lock()
        def masks(frame):
            with guard:
                active[0] += 1
                overlap[0] |= active[0] > 1
            time.sleep(.02)
            with guard:
                active[0] -= 1
            return {'baseline': np.ones(len(frame), bool)}
        with patch.object(snapshot, 'masks', side_effect=masks), ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda _: snapshot.decide(data), range(2)))
        self.assertFalse(overlap[0])

    def test_results_include_filtered_shadow_units_and_are_idempotent(self):
        row = self.data().iloc[0].to_dict()
        row.pop('day')
        row.update(式別='枠連', 買い目='枠1-枠2', model_training_cutoff='20260930')
        with tempfile.TemporaryDirectory() as tmp:
            selector.record_outcomes(tmp, row['race_code'], row['date'], [row], {'枠連': [((1, 2), 1300)]})
            selector.record_outcomes(tmp, row['race_code'], row['date'], [row], {'枠連': [((1, 2), 9999)]})
            saved = json.loads((Path(tmp)/'settled'/f"{row['race_code']}.json").read_text(encoding='utf-8'))
        self.assertTrue(saved['rows'][0]['hit'])
        self.assertEqual(saved['rows'][0]['return_yen'], 6500)

    def test_same_training_day_shadow_is_not_accepted_as_oos(self):
        row = self.data().iloc[0].to_dict()
        row.pop('day')
        row.update(式別='枠連', 買い目='枠1-枠2', model_training_cutoff=row['date'])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                selector.record_outcomes(tmp, row['race_code'], row['date'], [row], {'枠連': [((1, 2), 1300)]})

    def test_day_summary_labels_filtered_proposals_without_counting_them_as_purchases(self):
        row = self.data().iloc[0].to_dict()
        row.pop('day')
        row.update(式別='枠連', 買い目='枠1-枠2', model_training_cutoff='20260930')
        race = scheduler.Race('20'+row['race_code'], 'shadow-fixture', datetime(2026, 10, 1, 10, tzinfo=scheduler.JST))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root/'suggestions/discord_state'/f'{race.race_id}.json'
            state.parent.mkdir(parents=True)
            state.write_text(json.dumps({'bets': [], 'auto_bet_requested': True, 'auto_bet_status': 'skipped',
                'pacing': {'shadow_base_bets': [row]}}), encoding='utf-8')
            with patch.object(scheduler, 'fetch_race_result', return_value={'枠連': [((1, 2), 1300)]}), \
                 patch.object(scheduler, 'send_discord') as notify:
                scheduler.summarize_day([race], 'fixture', base_dir=root, sleep=lambda _: None)
            saved = json.loads((root/'models/diverse_rank/balanced_runtime/settled'/f"{row['race_code']}.json").read_text(encoding='utf-8'))
        self.assertEqual(saved['rows'][0]['return_yen'], 6500)
        self.assertIn('買い目はありません', notify.call_args.args[1])


if __name__ == '__main__':
    unittest.main()
