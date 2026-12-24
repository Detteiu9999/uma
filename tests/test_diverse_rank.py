import copy
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests

import diverse_books as books
from diverse_pacing import PacingBook, decide_in_state, initial_state
from diverse_rank import DiverseRank
import ipat_auto_bet as ipat
import schedule_bets as scheduler
import winner_rank as wr
import winner_rank_core as core
from winner_rank import _atomic_json


def policy():
    return {'rates': {'枠連': .3, '馬連': .05, 'ワイド': .05, '3連複': .05, '馬単': .05},
            'family_by_type': {'枠連': 'speed_projected', '馬連': 'speed', 'ワイド': 'speed', '3連複': 'cross', '馬単': 'speed'},
            'buffer': 2, 'window': 512, 'race_cap': 1, 'stake_yen': 500}


def quotes(frame_book=True):
    numbers = [1, 2, 3]
    pairs = [(1, 2), (1, 3), (2, 3)]
    ordered = [(a, b) for a in numbers for b in numbers if a != b]
    out = {'tanpuku': pd.DataFrame({'馬番': numbers, '単勝オッズ': [3., 4., 5.],
                                   '複勝オッズ下限': [1.2]*3, '複勝オッズ上限': [1.5]*3}),
           'umaren': pd.DataFrame({'馬番1': [a for a, _ in pairs], '馬番2': [b for _, b in pairs], '馬連オッズ': [6.]*3}),
           'wide': pd.DataFrame({'馬番1': [a for a, _ in pairs], '馬番2': [b for _, b in pairs], 'ワイドオッズ': ['4.0-4.5']*3}),
           'umatan': pd.DataFrame({'馬番1': [a for a, _ in ordered], '馬番2': [b for _, b in ordered], '馬単オッズ': [10.]*6}),
           'fuku3': pd.DataFrame({'馬番1': [1], '馬番2': [2], '馬番3': [3], '3連複オッズ': [8.]})}
    if frame_book:
        out['wakuren'] = pd.DataFrame({'枠番1': [a for a, _ in pairs], '枠番2': [b for _, b in pairs], '枠連オッズ': [10.]*3})
    return out


def metadata(code, date, no_frame=False):
    p = policy()
    values = {'枠連': ('枠1-枠2', .12, 10.), '馬連': ('1-2', .2, 6.), 'ワイド': ('1-2', .3, 4.),
              '3連複': ('1-2-3', .15, 8.), '馬単': ('1→2', .12, 10.)}
    best = {}
    for kind, (combo, probability, price) in values.items():
        ev = probability*price
        best[kind] = {'式別': kind, '買い目': combo, '的中確率(推定)': probability, 'オッズ': price,
                      '期待値': ev, 'score': (.95*ev-1)/(.95*price-1), 'family': p['family_by_type'][kind]}
    if no_frame:
        best['枠連'] = None
    return {'method': 'diverse_rank', 'model_sha256': 'fixture', 'race_code': code, 'race_date': date,
            'best_candidates': best}


def prediction(code, date, no_frame=False):
    t = pd.DataFrame({'馬番': [1, 2, 3], '枠番': [1, 2, 3]})
    t.attrs['winner_rank'] = metadata(code, date, no_frame)
    return t


class PacingTests(unittest.TestCase):
    def test_balances_persist_across_restarts_and_races_are_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = SimpleNamespace(sha256='fixture', policy=policy(), seed_history={'venues': {}},
                                    validate_prediction_date=lambda code, date: None)
            counts = {k: 0 for k in model.policy['rates']}
            for day in range(1, 9):
                date = f'202611{day:02d}'
                for number in range(1, 13):
                    code = f'260505{day:02d}{number:02d}'
                    book = PacingBook(tmp, model)
                    t = prediction(code, date)
                    bets, record = book.decide(t, quotes(), date)
                    self.assertLessEqual(len(bets), 1)
                    if record['allocation_type']:
                        counts[record['allocation_type']] += 1
                        self.assertEqual(bets[0]['stake_yen'], 500)
                    again, restored = PacingBook(tmp, model).decide(t, quotes(), date)
                    self.assertEqual(record, restored)
                    self.assertEqual(bets, again)
            self.assertTrue(all(v > 0 for v in counts.values()))
            state = json.loads((Path(tmp)/'suggestions/diverse_state/pacing_2026.json').read_text(encoding='utf-8'))
            self.assertEqual(len(state['races']), 96)
            for kind, k in state['venues']['05']['kinds'].items():
                self.assertAlmostEqual(k['credit'], 96*model.policy['rates'][kind]-counts[kind])

    def test_missing_frame_market_does_not_create_frame_bets(self):
        p = policy()
        state = initial_state(p, 2026)
        normalized = books.normalize_quotes(quotes(False), [1, 2, 3], [1, 2, 3])
        allocations = []
        for day in (1, 2):
            for number in range(1, 13):
                code = f'260505{day:02d}{number:02d}'
                bets, r = decide_in_state(state, p, {'venues': {}}, metadata(code, f'202611{day:02d}', True),
                                          [1, 2, 3], [1, 2, 3], normalized)
                self.assertTrue(all(b['式別'] != '枠連' for b in bets))
                if r['allocation_type']:
                    allocations.append(r['allocation_type'])
        self.assertTrue(allocations)
        self.assertNotIn('枠連', allocations)

    def test_preview_does_not_spend_persistent_balances(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = SimpleNamespace(sha256='fixture', policy=policy(), seed_history={'venues': {}},
                                    validate_prediction_date=lambda code, date: None)
            PacingBook(tmp, model).decide(prediction('2605050101', '20261101'), quotes(), '20261101', persist=False)
            self.assertFalse((Path(tmp)/'suggestions/diverse_state/pacing_2026.json').exists())

    def test_current_candidates_do_not_use_same_day_history(self):
        p = policy()
        state = initial_state(p, 2026)
        q = books.normalize_quotes(quotes(), [1, 2, 3], [1, 2, 3])
        for n in range(1, 5):
            _, r = decide_in_state(state, p, {'venues': {}}, metadata(f'26050501{n:02d}', '20261101'), [1, 2, 3], [1, 2, 3], q)
            self.assertTrue(all(not day for day in r['history_max_dates'].values()))
        _, r = decide_in_state(state, p, {'venues': {}}, metadata('2605050201', '20261102'), [1, 2, 3], [1, 2, 3], q)
        self.assertTrue(all(day == '20261101' for day in r['history_max_dates'].values()))

    def test_training_date_and_codes_are_rejected(self):
        model = DiverseRank.__new__(DiverseRank)
        model.meta = {'training_cutoff_date': '20261025'}
        model.trained_codes = {'2605040801'}
        with self.assertRaisesRegex(ValueError, 'retrospective'):
            model.validate_prediction_date('2605040801', '20261101')
        with self.assertRaisesRegex(ValueError, 'retrospective'):
            model.validate_prediction_date('2605050101', '20261025')
        model.validate_prediction_date('2605050101', '20261107')

    def test_incomplete_market_is_rejected(self):
        q = quotes()
        q['umaren'] = q['umaren'].iloc[:1]
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            books.normalize_quotes(q, [1, 2, 3], [1, 2, 3])

    def test_closed_same_frame_quote_is_removed_after_withdrawal(self):
        q = quotes()
        q['wakuren'] = pd.concat([q['wakuren'], pd.DataFrame({'枠番1': [1], '枠番2': [1], '枠連オッズ': ['---']})], ignore_index=True)
        normalized = books.normalize_quotes(q, [1, 2, 3], [1, 2, 3])
        self.assertEqual(len(normalized['wakuren']), 3)

    def test_public_result_repairs_only_unparsed_finish_status(self):
        import update_training_data as updater
        table = pd.DataFrame({'馬番': ['1', '2'], '着順': ['1着', '着'], 'スピード指数': ['80', '0']})
        response = SimpleNamespace(text='<table><tr class="HorseList"><td>取消</td><td>1</td><td>2</td></tr></table>',
                                   apparent_encoding='utf-8', raise_for_status=lambda: None)
        session = Mock()
        session.get.return_value = response
        with tempfile.TemporaryDirectory() as tmp, patch.object(updater, 'OUT', Path(tmp)), \
                patch.object(updater.time, 'sleep'):
            fixed = updater.repair_finish_status(table.copy(), '2605050101', session)
        self.assertEqual(fixed['着順'].tolist(), ['1着', '取消'])
        self.assertEqual(fixed['スピード指数'].tolist(), table['スピード指数'].tolist())

    def test_default_cli_uses_profit_bundle_and_existing_csv_contract(self):
        root = Path(__file__).resolve().parents[1]
        model = DiverseRank()
        fixture = root/'models/diverse_rank/deployment_check'
        case = core.read_json(fixture/'expected.json')['checks'][1]
        day = (datetime.strptime(model.meta['training_cutoff_date'], '%Y%m%d')+timedelta(days=7)).strftime('%Y%m%d')
        code = f"{day[2:4]}{case['code'][2:4]}060101"
        info = core.base.decode_url_code(code)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            inputs, saved, output = base/'CSV_predict', base/'odds', base/'predictions'
            inputs.mkdir()
            saved.mkdir()
            entries = pd.read_csv(fixture/case['code']/'entries.csv', dtype=str)
            entries['URLコード'], entries['開催年月日'] = code, day
            entries['年'], entries['競馬場'], entries['回'], entries['日'], entries['レース'] = day[:4], str(int(code[2:4])), '6', '1', '1'
            entries.to_csv(inputs/f'horse_racing_data_{code}.csv', index=False, encoding='utf-8-sig')
            for path in (fixture/case['code']).glob('*.csv'):
                if path.name == 'entries.csv':
                    continue
                pd.read_csv(path).to_csv(saved/f"odds_{day}_{info['競馬場名']}6回1日_1R_{path.name}", index=False, encoding='utf-8-sig')
            subprocess.run([sys.executable, '-X', 'utf8', str(root/'predict_model.py'), '--predict-only',
                            '--input-dir', str(inputs), '--odds-dir', str(saved), '--output-dir', str(output),
                            '--date', day, '--no-fetch-odds'], cwd=root, check=True, capture_output=True)
            path = output/wr.prediction_name(code)
            actual = pd.read_csv(path)
            self.assertEqual(actual.columns.tolist(), wr.BASE_COLUMNS+wr.RANK_COLUMNS)
            meta = wr.prediction_metadata(actual, output)
            self.assertEqual(meta['method'], 'diverse_rank')
            self.assertEqual(meta['model_sha256'], model.sha256)
            self.assertEqual(meta['policy']['stake_yen'], 500)
            self.assertEqual(meta['policy']['mode'], 'profit_priority')
            self.assertEqual(meta['policy']['race_cap'], 2)


class DailyPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.model = DiverseRank()
        cls.fixture = cls.root/'models/diverse_rank/deployment_check'
        cls.case = core.read_json(cls.fixture/'expected.json')['checks'][1]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.inputs, self.saved, self.output = base/'inputs', base/'odds', base/'predictions'
        self.inputs.mkdir()
        self.saved.mkdir()
        self.day = (datetime.strptime(self.model.meta['training_cutoff_date'], '%Y%m%d')
                    + timedelta(days=7)).strftime('%Y%m%d')

    def add_race(self, number, no_votes=False, save_odds=True):
        code = f"{self.day[2:4]}{self.case['code'][2:4]}0601{number:02d}"
        info = core.base.decode_url_code(code)
        entries = pd.read_csv(self.fixture/self.case['code']/'entries.csv', dtype=str)
        entries['URLコード'], entries['開催年月日'] = code, self.day
        entries['年'], entries['競馬場'] = self.day[:4], str(info['競馬場番号'])
        entries['回'], entries['日'], entries['レース'] = '6', '1', str(number)
        entries.to_csv(self.inputs/f'horse_racing_data_{code}.csv', index=False, encoding='utf-8-sig')
        if save_odds:
            for path in (self.fixture/self.case['code']).glob('*.csv'):
                if path.name == 'entries.csv':
                    continue
                quotes = pd.read_csv(path)
                if no_votes and path.name == 'umatan.csv':
                    quotes['馬単オッズ'] = quotes['馬単オッズ'].astype(str)
                    quotes.loc[0, '馬単オッズ'] = '票数なし'
                quotes.to_csv(self.saved/f"odds_{self.day}_{info['競馬場名']}6回1日_{number}R_{path.name}",
                              index=False, encoding='utf-8-sig')
        return code

    def run_prediction(self, *flags):
        return subprocess.run(
            [sys.executable, '-X', 'utf8', str(self.root/'predict_model.py'), '--predict-only',
             '--input-dir', str(self.inputs), '--odds-dir', str(self.saved),
             '--output-dir', str(self.output), '--date', self.day, '--no-fetch-odds', *flags],
            cwd=self.root, capture_output=True, text=True, encoding='utf-8')

    def test_unavailable_race_does_not_block_other_predictions(self):
        unavailable = self.add_race(1, no_votes=True)
        available = self.add_race(2)
        strict = self.run_prediction()
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn('票数なし', strict.stderr)
        daily = self.run_prediction('--skip-unavailable-odds')
        self.assertEqual(daily.returncode, 0, daily.stderr)
        self.assertIn(f'[SKIP] {unavailable}', daily.stdout)
        self.assertFalse((self.output/wr.prediction_name(unavailable)).exists())
        self.assertTrue((self.output/wr.prediction_name(available)).exists())
        aggregate = pd.read_csv(self.output/'_all_predictions.csv', dtype={'URLコード': str})
        self.assertEqual(set(aggregate['URLコード']), {available})

    def test_all_unavailable_races_allow_scheduler_start(self):
        self.add_race(1, no_votes=True)
        self.add_race(2, save_odds=False)
        daily = self.run_prediction('--skip-unavailable-odds')
        self.assertEqual(daily.returncode, 0, daily.stderr)
        self.assertEqual(daily.stdout.count('[SKIP]'), 2)
        self.assertIn('Continue to the live scheduler', daily.stdout)
        self.assertFalse(list(self.output.glob('*.csv')))

    def test_training_date_error_still_stops_daily_prediction(self):
        self.day = self.model.meta['training_cutoff_date']
        self.add_race(1)
        daily = self.run_prediction('--skip-unavailable-odds')
        self.assertNotEqual(daily.returncode, 0)
        self.assertIn('retrospective', daily.stderr)
        self.assertNotIn('[SKIP]', daily.stdout)

    def test_unpublished_live_odds_are_classified_as_unavailable(self):
        from diverse_rank import resolve_all_quotes
        frame = pd.DataFrame({'URLコード': ['2605060101']})
        for error in (requests.Timeout('timeout'), RuntimeError('not published')):
            with self.subTest(error=type(error).__name__), \
                    patch('fetch_odds.fetch_live_race_odds', side_effect=error):
                with self.assertRaises(books.OddsUnavailableError):
                    resolve_all_quotes(frame, self.saved, date=self.day)


class AutomatedVoteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/'state.json'
        self.race = scheduler.Race('202605050101', 'fixture', datetime(2026, 11, 7, 10, 0, tzinfo=scheduler.JST))
        self.state = {'bets': [{'式別': '枠連', '買い目': '枠1-枠1'}], 'model': 'diverse_rank'}

    def tearDown(self):
        self.tmp.cleanup()

    def test_same_frame_pair_is_valid_ipat_input(self):
        self.assertEqual(ipat.parse_bet_combo('枠連', '枠1-枠1'), (1, 1))
        self.assertIsNone(ipat.parse_bet_combo('馬連', '1-1'))
        self.assertEqual(len(ipat.build_nb('5', '0', 1, '枠連', (1, 1), yen=500)), 27)

    def test_confirmed_vote_is_five_hundred_yen_and_not_repeated(self):
        with patch.object(scheduler, 'buy_race_bets', return_value=1) as buy:
            scheduler.auto_bet_race(self.race, self.state, self.path)
            scheduler.auto_bet_race(self.race, self.state, self.path)
        self.assertEqual(buy.call_count, 1)
        self.assertEqual(buy.call_args.kwargs['yen'], 500)
        self.assertEqual(self.state['auto_bet_status'], 'confirmed')

    def test_ambiguous_submission_is_not_automatically_repeated(self):
        with patch.object(scheduler, 'buy_race_bets', side_effect=ipat.IpatSubmissionUnknown('unconfirmed')) as buy:
            scheduler.auto_bet_race(self.race, self.state, self.path)
            scheduler.auto_bet_race(self.race, self.state, self.path)
        self.assertEqual(buy.call_count, 1)
        self.assertEqual(self.state['auto_bet_status'], 'unknown')

    def test_restart_with_durable_intent_does_not_resend(self):
        self.state['auto_bet_started_at'] = '2026-11-07T09:58:35+09:00'
        _atomic_json(self.path, self.state)
        with patch.object(scheduler, 'buy_race_bets') as buy:
            scheduler.auto_bet_race(self.race, {}, self.path)
        buy.assert_not_called()

    def test_final_http_timeout_is_marked_ambiguous(self):
        session = ipat.IpatSession.__new__(ipat.IpatSession)
        session._s_fields = {}
        session.race_state = Mock(return_value='00000100')
        nb = ipat.build_nb('5', '0', 1, '枠連', (1, 1), 500)
        session._post_text = Mock(side_effect=[f'Nb[1] = "{nb}";', requests.ReadTimeout()])
        with patch.object(ipat, '_form_fields', return_value={}):
            with self.assertRaises(ipat.IpatSubmissionUnknown):
                session.place_bets({'jyo_char': '5', 'week_char': '0'}, 1, [('枠連', (1, 1))], 500)
        self.assertEqual(session._post_text.call_count, 2)

    def test_actual_day_summary_uses_confirmed_five_hundred_yen(self):
        state_dir = Path(self.tmp.name)/'suggestions/discord_state'
        state = {'bets': [{'式別': '馬連', '買い目': '1-2'}], 'auto_bet_requested': True,
                 'auto_bet_status': 'confirmed', 'stake_per_ticket_yen': 500}
        scheduler.save_state(state_dir/f'{self.race.race_id}.json', state)
        with patch.object(scheduler, 'fetch_race_result', return_value={'馬連': [((1, 2), 1000)]}), \
                patch.object(scheduler, 'send_discord') as send:
            scheduler.summarize_day([self.race], 'fixture', self.tmp.name,
                                    now=lambda: self.race.start+timedelta(hours=2), sleep=lambda _: None)
        message = '\n'.join(call.args[1] for call in send.call_args_list)
        self.assertIn('1点 500円', message)
        self.assertIn('5,000円', message)

    def test_actual_summary_does_not_mix_notification_only_bets(self):
        state_dir = Path(self.tmp.name)/'suggestions/discord_state'
        other = scheduler.Race('202605050102', 'notification only', self.race.start+timedelta(minutes=30))
        scheduler.save_state(state_dir/f'{self.race.race_id}.json', {
            'bets': [{'式別': '馬連', '買い目': '1-2'}], 'auto_bet_requested': True,
            'auto_bet_status': 'confirmed', 'stake_per_ticket_yen': 500})
        scheduler.save_state(state_dir/f'{other.race_id}.json', {'bets': [{'式別': '馬連', '買い目': '1-2'}]})
        with patch.object(scheduler, 'fetch_race_result', return_value={'馬連': [((1, 2), 1000)]}), \
                patch.object(scheduler, 'send_discord') as send:
            scheduler.summarize_day([self.race, other], 'fixture', self.tmp.name,
                now=lambda: other.start+timedelta(hours=2), sleep=lambda _: None)
        message = '\n'.join(call.args[1] for call in send.call_args_list)
        self.assertIn('購入: 1点 500円', message)
        self.assertNotIn('600円', message)

    def test_scheduler_integrates_live_inference_pacing_and_one_vote(self):
        model = SimpleNamespace(meta={'method': 'diverse_rank'}, sha256='fixture', policy=policy(),
                                seed_history={'venues': {}}, validate_prediction_date=lambda code, date: None)
        model.predict_live = Mock(side_effect=lambda code, odds, base_dir, race_date=None:
                                  prediction(code[-10:], race_date))
        with patch.object(scheduler, 'fetch_live_race_odds', side_effect=lambda *a: quotes()) as fetch, \
                patch.object(scheduler, 'send_discord'), \
                patch.object(scheduler, 'buy_race_bets', return_value=1) as buy:
            for number in range(1, 5):
                race = scheduler.Race(f'2026050501{number:02d}', 'fixture', self.race.start+timedelta(minutes=30*(number-1)))
                now = lambda s=race.start: s-timedelta(seconds=85)
                scheduler.process_race(race, 'fixture', Path(self.tmp.name), now, auto_bet=True,
                                       winner_model=model)
            scheduler.process_race(race, 'fixture', Path(self.tmp.name), now, auto_bet=True, winner_model=model)
        self.assertEqual(fetch.call_count, 4)
        self.assertEqual(buy.call_count, 1)
        self.assertEqual(buy.call_args.kwargs['yen'], 500)
        state = core.read_json(Path(self.tmp.name)/'suggestions/discord_state'/f'{race.race_id}.json')
        self.assertEqual(state['model'], 'diverse_rank')
        self.assertEqual(state['auto_bet_status'], 'confirmed')
        self.assertEqual(state['pacing']['allocation_type'], '枠連')

    def test_concurrent_workers_cannot_overwrite_a_race_vote_intent(self):
        active = 0
        maximum = 0
        guard = threading.Lock()

        def work(*args):
            nonlocal active, maximum
            with guard:
                active += 1
                maximum = max(maximum, active)
            time.sleep(.05)
            with guard:
                active -= 1

        with patch.object(scheduler, '_process_race_locked', side_effect=work):
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [pool.submit(scheduler.process_race, self.race, 'fixture', Path(self.tmp.name)) for _ in range(2)]
                for task in tasks:
                    task.result()
        self.assertEqual(maximum, 1)

    def test_unrelated_races_keep_parallel_processing(self):
        barrier = threading.Barrier(2)
        other = scheduler.Race('202606050101', 'other venue', self.race.start)
        with patch.object(scheduler, '_process_race_locked', side_effect=lambda *a: barrier.wait(timeout=5)):
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [pool.submit(scheduler.process_race, race, 'fixture', Path(self.tmp.name)) for race in (self.race, other)]
                for task in tasks:
                    task.result()


if __name__ == '__main__':
    unittest.main()
