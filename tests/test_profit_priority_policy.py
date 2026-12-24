import copy
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import diverse_books as books
from diverse_pacing import (decide_in_state, ensure_state_policy, initial_state,
                            policy_signature, venue_state)
from production_policy import profit_policy, validate_profit_policy
import ipat_auto_bet as ipat
import schedule_bets as scheduler
from tests.test_diverse_rank import metadata, prediction, policy as old_policy, quotes
import winner_rank_core as core


class ProfitPriorityTests(unittest.TestCase):
    def state_and_inputs(self):
        policy = profit_policy()
        state = initial_state(policy, 2026)
        q = books.normalize_quotes(quotes(), [1, 2, 3], [1, 2, 3])
        v = venue_state(state, policy, {'venues': {}}, '2605050101', '20261107')
        return policy, state, v, q

    def test_anchor_is_preserved_and_only_one_extra_fills_the_second_slot(self):
        p, state, v, q = self.state_and_inputs()
        v['kinds']['枠連']['credit'] = .5
        v['kinds']['馬連']['credit'] = .95
        v['kinds']['3連複']['credit'] = .95
        bets, record = decide_in_state(state, p, {'venues': {}}, metadata('2605050101', '20261107'), [1, 2, 3], [1, 2, 3], q)
        self.assertEqual(len(bets), 2)
        self.assertEqual(record['allocation_types'], ['枠連', '馬連'])
        self.assertEqual(record['credit_after']['枠連'], 0.)
        self.assertAlmostEqual(record['credit_after']['3連複'], 1.)
        before = copy.deepcopy(state)
        again, _ = decide_in_state(state, p, {}, metadata('2605050101', '20261107'), [], [], {})
        self.assertEqual(bets, again)
        self.assertEqual(state, before)

    def test_frame_quality_buffer_does_not_block_additional_opportunities(self):
        p, state, v, q = self.state_and_inputs()
        v['kinds']['枠連']['credit'] = 1.
        v['kinds']['枠連']['history'] = [{'date': '20261106', 'score': .9}]
        v['kinds']['馬連']['credit'] = .95
        bets, record = decide_in_state(state, p, {}, metadata('2605050101', '20261107'), [1, 2, 3], [1, 2, 3], q)
        self.assertEqual(record['allocation_types'], ['馬連'])
        self.assertEqual(len(bets), 1)
        self.assertAlmostEqual(record['credit_after']['枠連'], 1.5)

    def test_no_candidate_is_not_replaced_by_a_retired_type(self):
        p, state, v, q = self.state_and_inputs()
        m = metadata('2605050101', '20261107')
        for kind in p['rates']:
            m['best_candidates'][kind] = None
            v['kinds'][kind]['credit'] = 10.
        bets, _ = decide_in_state(state, p, {}, m, [1, 2, 3], [1, 2, 3], q)
        self.assertEqual(bets, [])

    def test_migration_preserves_decisions_balances_and_audits_retired_types(self):
        old = old_policy()
        state = initial_state(old, 2026)
        v = venue_state(state, old, {'venues': {}}, '2605050101', '20261107')
        v['kinds']['枠連']['credit'] = .37
        v['kinds']['馬連']['credit'] = .8
        state['races']['202605050101'] = {'bets': [{'式別': 'ワイド', '買い目': '1-2'}]}
        original = copy.deepcopy(state)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'pacing_2026.json'
            ensure_state_policy(state, profit_policy(), path, persist=True)
            archives = list((path.parent/'archive').glob('*.json'))
            self.assertEqual(len(archives), 1)
            self.assertEqual(core.read_json(archives[0]), original)
        self.assertEqual(state['races'], original['races'])
        self.assertEqual(state['venues']['05']['kinds']['枠連']['credit'], .37)
        self.assertEqual(state['venues']['05']['kinds']['馬連']['credit'], .8)
        self.assertNotIn('ワイド', state['venues']['05']['kinds'])
        self.assertEqual(state['policy_signature'], policy_signature(profit_policy()))

    def test_unknown_migration_is_rejected_without_mutating_state(self):
        state = initial_state(old_policy(), 2026)
        state['policy_signature'] = 'unknown-custom-policy'
        original = copy.deepcopy(state)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            ensure_state_policy(state, profit_policy())
        self.assertEqual(state, original)

    def test_production_limits_are_exactly_the_approved_limits(self):
        validate_profit_policy(profit_policy())
        altered = profit_policy()
        altered['race_cap'] = 3
        with self.assertRaisesRegex(ValueError, 'race_cap'):
            validate_profit_policy(altered)


class ProfitVoteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/'state.json'
        self.race = scheduler.Race('202605050101', 'fixture', datetime(2026, 11, 7, 10, tzinfo=scheduler.JST))

    def tearDown(self):
        self.tmp.cleanup()

    def test_scheduler_sends_at_most_two_five_hundred_yen_units_once(self):
        state = {'model': 'diverse_rank', 'purchase_mode': 'profit_priority', 'max_tickets_per_race': 2,
                 'bets': [{'式別': '枠連', '買い目': '枠1-枠2'}, {'式別': '3連複', '買い目': '1-2-3'}]}
        with patch.object(scheduler, 'buy_race_bets', return_value=2) as buy:
            scheduler.auto_bet_race(self.race, state, self.path)
            scheduler.auto_bet_race(self.race, state, self.path)
        self.assertEqual(buy.call_count, 1)
        self.assertEqual(buy.call_args.kwargs['yen'], 500)
        self.assertIn('2点 1,000円', state['auto_bet_result'])

    def test_three_units_are_rejected_before_submission(self):
        state = {'model': 'diverse_rank', 'purchase_mode': 'profit_priority', 'max_tickets_per_race': 2,
                 'bets': [{'式別': '馬連', '買い目': '1-2'}]*3}
        with patch.object(scheduler, 'buy_race_bets') as buy:
            with self.assertRaises(ValueError):
                scheduler.auto_bet_race(self.race, state, self.path)
        buy.assert_not_called()

    def test_duplicate_routed_units_are_one_order_with_the_same_total_exposure(self):
        session = Mock()
        session.lock = threading.RLock()
        session.stale.return_value = False
        meeting = {'jyo_char': '5', 'week_char': '0'}
        session.find_meeting.return_value = meeting
        session.place_bets.return_value = 2
        points = ipat.buy_race_bets(self.race.race_id, [{'式別': '馬連', '買い目': '1-2'}]*2, 500, session)
        self.assertEqual(points, 2)
        session.place_bets.assert_called_once_with(meeting, 1, [('馬連', (1, 2), 2)], 500)

    def test_aggregated_nb_contains_one_thousand_yen_not_five_hundred(self):
        session = ipat.IpatSession.__new__(ipat.IpatSession)
        session._s_fields = {}
        session.race_state = Mock(return_value='00000100')
        nb = ipat.build_nb('5', '0', 1, '馬連', (1, 2), 1000)
        session._post_text = Mock(side_effect=[f'Nb[1] = "{nb}";', 'Nb[0] = "1accepted";'])
        with patch.object(ipat, '_form_fields', return_value={}):
            points = session.place_bets({'jyo_char': '5', 'week_char': '0'}, 1, [('馬連', (1, 2), 2)], 500)
        self.assertEqual(points, 2)
        self.assertEqual(session._post_text.call_args.kwargs['data']['l'], '1000')
        self.assertEqual(int(session._post_text.call_args.kwargs['data']['001'][-4:], 16), 10)

    def test_scheduler_reaches_the_approved_two_unit_path_with_real_pacing(self):
        model = SimpleNamespace(meta={'method': 'diverse_rank'}, sha256='fixture', policy=profit_policy(),
            seed_history={'venues': {}}, validate_prediction_date=lambda code, date: None)
        model.predict_live = Mock(side_effect=lambda code, odds, base_dir, race_date=None: prediction(code[-10:], race_date))
        replay = None
        with patch.object(scheduler, 'fetch_live_race_odds', side_effect=lambda *a: quotes()), \
                patch.object(scheduler, 'send_discord'), \
                patch.object(scheduler, 'buy_race_bets', side_effect=lambda race_id, bets, **kwargs: len(bets)) as buy:
            for day in (1, 2):
                for number in range(1, 13):
                    start = datetime(2026, 11, 6+day, 10, tzinfo=scheduler.JST)+timedelta(minutes=30*(number-1))
                    race = scheduler.Race(f'20260505{day:02d}{number:02d}', 'fixture', start)
                    now = lambda s=start: s-timedelta(seconds=85)
                    scheduler.process_race(race, 'fixture', Path(self.tmp.name), now, auto_bet=True, winner_model=model)
                    if day == 2 and number == 8:
                        replay = race
            calls = buy.call_count
            scheduler.process_race(replay, 'fixture', Path(self.tmp.name),
                lambda: replay.start-timedelta(seconds=85), auto_bet=True, winner_model=model)
        self.assertEqual(buy.call_count, calls)
        self.assertTrue(any(len(call.args[1]) == 2 for call in buy.call_args_list))
        state = core.read_json(Path(self.tmp.name)/'suggestions/discord_state'/f'{replay.race_id}.json')
        self.assertEqual(state['purchase_mode'], 'profit_priority')
        self.assertEqual(state['max_tickets_per_race'], 2)
        self.assertEqual(state['auto_bet_points'], 2)
        self.assertEqual(state['auto_bet_status'], 'confirmed')


if __name__ == '__main__':
    unittest.main()
