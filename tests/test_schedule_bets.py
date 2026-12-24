import json
import math
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests
from bs4 import BeautifulSoup

import fetch_odds
import ipat_auto_bet
import schedule_bets as scheduler
from suggest_bets import DISCORD_BET_RULES, Horse, meets_discord_rules, suggest_for_race


class DiscordFilterTests(unittest.TestCase):
    def test_filter_before_rounding(self):
        horses = [Horse({"馬番": 1, "馬名": "テスト", "1着確率": 1.0,
                         "2着以内確率": 0.5, "3着以内確率": 0.5})]
        for odds, accepted in [(2.3992, False), (2.4, True), (2.4008, True)]:
            with self.subTest(odds=odds):
                frames = {"tanpuku": pd.DataFrame([{"馬番": 1, "単勝オッズ": 1000001,
                                                  "複勝オッズ下限": odds}])}
                bets = suggest_for_race(horses, frames, 1.0, discord_only=True)
                self.assertEqual(bool(bets), accepted)
                self.assertTrue(all(b["式別"] == "複勝" for b in bets))


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.race = scheduler.Race("202606040601", "テストレース", datetime(2026, 9, 20, 10, tzinfo=scheduler.JST))
        self.now = lambda: self.race.start - timedelta(seconds=scheduler.NOTIFY_BEFORE_SECONDS)
        self.state_path = self.base / "suggestions" / "discord_state" / f"{self.race.race_id}.json"
        self.webhook = "https://discord.com/api/webhooks/123/secret"

    def predictions(self):
        folder = self.base / "predictions"
        folder.mkdir()
        pd.DataFrame([{"開催日": "2026年 第4回6日目", "競馬場": "中山", "レース番号": "1R",
                       "馬番": n, "馬名": f"馬{n}", "1着確率": p,
                       "2着以内確率": 0.7, "3着以内確率": 0.8}
                      for n, p in [(1, 0.5), (2, 0.3), (3, 0.2)]]).to_csv(
            folder / "pred_2026_第4回中山6日目_1R.csv", index=False, encoding="utf-8-sig")

    def test_all_rule_boundaries(self):
        for name, (prob, low, high) in DISCORD_BET_RULES.items():
            with self.subTest(name=name):
                self.assertTrue(meets_discord_rules(name, prob, low))
                self.assertFalse(meets_discord_rules(name, prob - 0.00001, low))
                self.assertFalse(meets_discord_rules(name, prob, low - 0.00001))
                if math.isfinite(high):
                    self.assertTrue(meets_discord_rules(name, prob, high))
                    self.assertFalse(meets_discord_rules(name, prob, high + 0.00001))
        for name in ["単勝", "3連単"]:
            self.assertFalse(meets_discord_rules(name, 1, 2))
        self.assertFalse(meets_discord_rules("複勝", float("nan"), 2))

    def test_ids_and_dates(self):
        for value in ["2606040601", "202606040601"]:
            self.assertEqual(fetch_odds.normalize_race_id(value), self.race.race_id)
        html = '<div id="RaceList_DateList"><li class="Active"><a href="?kaisai_date=20260920">9月20日</a></li></div><div class="RaceData01">10:00発走</div><div class="RaceName">テストレース</div>'
        self.assertEqual(scheduler.parse_race_page("2606040601", html), self.race)
        with self.assertRaises(ValueError):
            scheduler.parse_race_page(self.race.race_id, '<div class="RaceData01">10:00発走</div>')
        for value in ["202611040601", "202606040613", "invalid"]:
            with self.assertRaises(ValueError):
                fetch_odds.normalize_race_id(value)

    def test_obstacle_detection(self):
        base = '<div id="RaceList_DateList"><li class="Active"><a href="?kaisai_date=20260920">9月20日</a></li></div><div class="RaceName">テストレース</div>'
        for course, expected in [("障3000m", True), ("障害3000m", True), ("芝1600m", False),
                                  ("ダ1200m", False), ("芝・ダ1400m", False)]:
            html = f'<div class="RaceData01">{course} 10:00発走</div>' + base
            race = scheduler.parse_race_page("202606040601", html)
            self.assertEqual(race.is_obstacle, expected, course)
        self.assertFalse(scheduler.is_obstacle_race("<html></html>"))

    def test_due_boundaries(self):
        self.assertFalse(scheduler.due(self.race, self.race.start - timedelta(seconds=76)))
        self.assertTrue(scheduler.due(self.race, self.race.start - timedelta(seconds=75)))
        self.assertTrue(scheduler.due(self.race, self.race.start - timedelta(seconds=1)))
        self.assertFalse(scheduler.due(self.race, self.race.start))

    def test_pipeline_and_restart(self):
        self.predictions()
        odds = {"tanpuku": pd.DataFrame([{"馬番": 1, "単勝オッズ": 50, "複勝オッズ下限": 2}]),
                "umaren": pd.DataFrame([{"馬番1": 1, "馬番2": 2, "馬連オッズ": 3}])}
        with patch.object(scheduler, "fetch_live_race_odds", return_value=odds) as fetch, patch.object(scheduler, "send_discord") as send:
            scheduler.process_race(self.race, self.webhook, self.base, self.now)
            fetch.assert_called_once_with(self.race.race_id, "20260920", self.base)
            message = send.call_args.args[1]
            self.assertIn("中山 1R", message)
            self.assertIn("複勝", message)
            self.assertIn("馬連", message)
            self.assertNotIn("単勝", message)
            scheduler.process_race(self.race, self.webhook, self.base, self.now)
            send.assert_called_once()
        self.assertTrue(json.loads(self.state_path.read_text(encoding="utf-8"))["done"])

    def test_no_bets(self):
        self.predictions()
        with patch.object(scheduler, "fetch_live_race_odds", return_value={}), patch.object(scheduler, "send_discord") as send:
            scheduler.process_race(self.race, self.webhook, self.base, self.now)
            self.assertIn("指定条件に合う買い目はありません", send.call_args.args[1])

    def test_failure_is_not_no_bets(self):
        with patch.object(scheduler, "send_discord") as send:
            scheduler.process_race(self.race, self.webhook, self.base, self.now)
            self.assertIn("取得できませんでした", send.call_args.args[1])
            self.assertNotIn("指定条件に合う買い目はありません", send.call_args.args[1])

    def test_resume_partial_messages(self):
        scheduler.save_state(self.state_path, {"messages": ["first", "second", "third"], "sent": 0, "done": False})
        with patch.object(scheduler, "send_discord", side_effect=[None, RuntimeError("failed")]):
            with self.assertRaises(RuntimeError):
                scheduler.process_race(self.race, self.webhook, self.base, self.now)
        with patch.object(scheduler, "send_discord") as send, patch.object(scheduler, "fetch_live_race_odds") as fetch:
            scheduler.process_race(self.race, self.webhook, self.base, self.now)
            self.assertEqual([call.args[1] for call in send.call_args_list], ["second", "third"])
            fetch.assert_not_called()

    def test_no_send_after_start(self):
        with patch.object(scheduler, "send_discord") as send, patch.object(scheduler, "fetch_live_race_odds") as fetch:
            scheduler.process_race(self.race, self.webhook, self.base, lambda: self.race.start)
            send.assert_not_called()
            fetch.assert_not_called()

    def test_obstacle_race_skips_notification_and_purchase(self):
        race = scheduler.Race(self.race.race_id, "障害レース", self.race.start, is_obstacle=True)
        for auto_bet in (False, True):
            for resume in (False, True):
                with self.subTest(auto_bet=auto_bet, resume=resume):
                    if self.state_path.exists():
                        self.state_path.unlink()
                    if resume:
                        scheduler.save_state(self.state_path, {
                            "messages": ["first", "second"], "sent": 1, "done": False,
                            "bets": [{"式別": "馬連", "買い目": "1-2"}],
                        })
                    with patch.object(scheduler, "load_race_horses") as load, \
                            patch.object(scheduler, "fetch_live_race_odds") as fetch, \
                            patch.object(scheduler, "buy_race_bets") as buy, \
                            patch.object(scheduler, "send_discord") as send:
                        scheduler.process_race(race, self.webhook, self.base, self.now,
                                               auto_bet=auto_bet)
                        load.assert_not_called()
                        fetch.assert_not_called()
                        buy.assert_not_called()
                        send.assert_not_called()

    def test_split_messages(self):
        bets = [{"式別": "馬連", "買い目": f"1-{i}", "的中確率(推定)": 0.2, "オッズ": 10, "期待値": 2} for i in range(100)]
        messages = scheduler.build_messages(self.race, bets)
        self.assertGreater(len(messages), 1)
        self.assertTrue(all(len(message) <= 1900 and message.startswith(
            ("_ _\n"+self.race.label, "\n"+self.race.label)) for message in messages))
        self.assertEqual(sum(message.count("| 確率") for message in messages), 100)

    def test_webhook_error_redacted(self):
        session = Mock()
        session.post.side_effect = requests.ConnectionError(self.webhook)
        with self.assertRaises(RuntimeError) as caught:
            scheduler.send_discord(self.webhook, "test", session)
        self.assertNotIn("secret", str(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)
        session.post.side_effect = None
        session.post.return_value.status_code = 200
        scheduler.send_discord(self.webhook, "test", session)
        self.assertEqual(session.post.call_args.kwargs["json"]["allowed_mentions"], {"parse": []})

    def test_live_fetch_only_target_and_missing_odds(self):
        def link(cname):
            return f'<a onclick="doAction(\'/JRADB/accessO.html\', \'{cname}\')">odds</a>'
        meeting = "pw15orl00062026040620260920/00"
        cnames = {key: f"pw{code}ouS306202604060120260920Z/00" for code, key in [("151", "tanpuku"), ("154", "umaren"), ("155", "wide"), ("156", "umatan"), ("157", "fuku3")]}
        top = BeautifulSoup(link(meeting), "html.parser")
        meeting_page = BeautifulSoup("".join(link(c) for c in cnames.values()) + link("pw151ouS306202604060220260920Z/00"), "html.parser")
        empty = BeautifulSoup("", "html.parser")
        client = Mock()
        client.fetch.side_effect = [top, meeting_page, empty, empty, empty, empty, empty]
        with patch.object(fetch_odds, "JraOddsClient", return_value=client), patch.object(fetch_odds, "parse_tanpuku", return_value={1: {"馬番": 1, "馬名": "馬1"}}), patch.object(fetch_odds, "parse_pair_tables", return_value=[(1, 2, "3.0")]), patch.object(fetch_odds, "parse_fuku3", return_value=[(1, 2, 3, "4.0")]):
            result = fetch_odds.fetch_live_race_odds(self.race.race_id, "20260920", self.base)
        self.assertEqual(set(result), set(cnames))
        self.assertEqual([c.args[0] for c in client.fetch.call_args_list], [fetch_odds.TOP_PAGE_CNAME, meeting, *cnames.values()])
        client.session.close.assert_called_once()
        client.reset_mock()
        client.fetch.side_effect = [top, BeautifulSoup(link(cnames["tanpuku"]), "html.parser"), empty]
        with patch.object(fetch_odds, "JraOddsClient", return_value=client), patch.object(fetch_odds, "save_odds_csvs") as save:
            with self.assertRaises(RuntimeError):
                fetch_odds.fetch_live_race_odds(self.race.race_id, "20260920", self.base)
            save.assert_not_called()
        client.session.close.assert_called_once()


class ResultSummaryTests(unittest.TestCase):
    PAYOUT_HTML = """
    <table class="Payout_Detail_Table"><tbody>
    <tr class="Tansho"><th>単勝</th><td class="Result"><div><span>2</span></div><div><span></span></div><div><span></span></div></td><td class="Payout"><span>530円</span></td></tr>
    <tr class="Fukusho"><th>複勝</th><td class="Result"><div><span>2</span></div><div><span></span></div><div><span></span></div><div><span>1</span></div><div><span></span></div><div><span></span></div><div><span>14</span></div><div><span></span></div><div><span></span></div></td><td class="Payout"><span>160円<br />520円<br />140円</span></td></tr>
    <tr class="Wakuren"><th>枠連</th><td class="Result"><ul><li><span>1</span></li><li><span>2</span></li><li></li></ul></td><td class="Payout"><span>7,440円</span></td></tr>
    <tr class="Umaren"><th>馬連</th><td class="Result"><ul><li><span>1</span></li><li><span>2</span></li><li></li></ul></td><td class="Payout"><span>7,210円</span></td></tr>
    <tr class="Wide"><th>ワイド</th><td class="Result"><ul><li><span>1</span></li><li><span>2</span></li><li></li></ul><ul><li><span>2</span></li><li><span>14</span></li><li></li></ul><ul><li><span>1</span></li><li><span>14</span></li><li></li></ul></td><td class="Payout"><span>1,680円<br />400円<br />1,500円</span></td></tr>
    <tr class="Umatan"><th>馬単</th><td class="Result"><ul><li><span>2</span></li><li><span>1</span></li><li></li></ul></td><td class="Payout"><span>14,150円</span></td></tr>
    <tr class="Fuku3"><th>3連複</th><td class="Result"><ul><li><span>1</span></li><li><span>2</span></li><li><span>14</span></li></ul></td><td class="Payout"><span>5,840円</span></td></tr>
    <tr class="Tan3"><th>3連単</th><td class="Result"><ul><li><span>2</span></li><li><span>1</span></li><li><span>14</span></li></ul></td><td class="Payout"><span>59,180円</span></td></tr>
    </tbody></table>
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.race1 = scheduler.Race("202606040601", "レース1", datetime(2026, 9, 20, 10, tzinfo=scheduler.JST))
        self.race2 = scheduler.Race("202606040612", "レース2", datetime(2026, 9, 20, 16, tzinfo=scheduler.JST))
        self.webhook = "https://discord.com/api/webhooks/123/secret"
        self.summary_path = self.base / "suggestions" / "discord_state" / "summary_20260920.json"

    def save_bets(self, race, bets):
        scheduler.save_state(self.base / "suggestions" / "discord_state" / f"{race.race_id}.json",
                             {"messages": ["sent"], "bets": bets, "sent": 1, "done": True})

    def test_parse_race_result(self):
        payouts = scheduler.parse_race_result("202606040601", self.PAYOUT_HTML)
        self.assertEqual(payouts["単勝"], [((2,), 530)])
        self.assertEqual(payouts["複勝"], [((2,), 160), ((1,), 520), ((14,), 140)])
        self.assertEqual(payouts["枠連"], [((1, 2), 7440)])
        self.assertEqual(payouts["馬連"], [((1, 2), 7210)])
        self.assertEqual(payouts["ワイド"], [((1, 2), 1680), ((2, 14), 400), ((1, 14), 1500)])
        self.assertEqual(payouts["馬単"], [((2, 1), 14150)])
        self.assertEqual(payouts["3連複"], [((1, 2, 14), 5840)])
        self.assertEqual(payouts["3連単"], [((2, 1, 14), 59180)])
        with self.assertRaises(ValueError):
            scheduler.parse_race_result("202606040601", "<html></html>")

    def test_parse_suggestion_combo(self):
        self.assertEqual(scheduler.parse_suggestion_combo("単勝", "3 馬名"), (3,))
        self.assertEqual(scheduler.parse_suggestion_combo("複勝", "14 馬名"), (14,))
        self.assertEqual(scheduler.parse_suggestion_combo("枠連", "枠2-枠1"), (1, 2))
        self.assertEqual(scheduler.parse_suggestion_combo("馬連", "10-2"), (2, 10))
        self.assertEqual(scheduler.parse_suggestion_combo("ワイド", "3-5"), (3, 5))
        self.assertEqual(scheduler.parse_suggestion_combo("馬単", "2→1"), (2, 1))
        self.assertEqual(scheduler.parse_suggestion_combo("3連複", "14-2-1"), (1, 2, 14))
        self.assertEqual(scheduler.parse_suggestion_combo("3連単", "2→1→14"), (2, 1, 14))
        for bet_type, combo in [("馬連", "1→2"), ("単勝", "馬名"), ("不明", "1-2"), ("馬単", "1-2")]:
            self.assertIsNone(scheduler.parse_suggestion_combo(bet_type, combo))

    def test_evaluate_bets(self):
        payouts = scheduler.parse_race_result("202606040601", self.PAYOUT_HTML)
        bets = [{"式別": "馬連", "買い目": "2-1"}, {"式別": "単勝", "買い目": "1 馬"},
                {"式別": "3連単", "買い目": "2→1→14"}, {"式別": "馬単", "買い目": "1→2"}]
        result = scheduler.evaluate_bets(bets, payouts)
        self.assertEqual(result["points"], 4)
        self.assertEqual(result["bet"], 400)
        self.assertEqual(result["hit_count"], 2)
        self.assertEqual(result["return"], 7210 + 59180)

    def test_summarize_day(self):
        self.save_bets(self.race1, [{"式別": "馬連", "買い目": "1-2"}, {"式別": "単勝", "買い目": "3 馬"}])
        self.save_bets(self.race2, [{"式別": "複勝", "買い目": "5 馬"}])
        payouts = {self.race1.race_id: {"馬連": [((1, 2), 250)]},
                   self.race2.race_id: {"複勝": [((1,), 130)]}}
        with patch.object(scheduler, "fetch_race_result", side_effect=lambda rid, session: payouts[rid]), \
                patch.object(scheduler, "send_discord") as send:
            scheduler.summarize_day([self.race1, self.race2], self.webhook, self.base, sleep=lambda _: None)
            message = send.call_args.args[1]
            self.assertIn("本日の回収率 (2026/09/20)", message)
            self.assertIn("購入: 3点 300円 / 的中: 1点", message)
            self.assertIn("払戻: 250円 / 収支: -50円", message)
            self.assertIn("回収率: 83.3%", message)
            self.assertIn("中山 1R 馬連 1-2 → 250円", message)
            self.assertNotIn("集計対象外", message)
            scheduler.summarize_day([self.race1, self.race2], self.webhook, self.base, sleep=lambda _: None)
            send.assert_called_once()
        self.assertTrue(json.loads(self.summary_path.read_text(encoding="utf-8"))["done"])

    def test_summarize_day_missing_result(self):
        self.save_bets(self.race1, [{"式別": "馬連", "買い目": "1-2"}])
        self.save_bets(self.race2, [{"式別": "複勝", "買い目": "5 馬"}])

        def fetch(race_id, session):
            if race_id == self.race2.race_id:
                raise ValueError("結果未確定")
            return {"馬連": [((1, 2), 250)]}
        # 期限(最終発走+60分)を過ぎているため1巡で諦める
        with patch.object(scheduler, "fetch_race_result", side_effect=fetch), \
                patch.object(scheduler, "send_discord") as send:
            scheduler.summarize_day([self.race1, self.race2], self.webhook, self.base, sleep=lambda _: None)
            message = send.call_args.args[1]
            self.assertIn("購入: 1点 100円 / 的中: 1点", message)
            self.assertIn("回収率: 250.0%", message)
            self.assertIn("集計対象外: 中山 12R", message)

    def test_summarize_day_no_bets(self):
        self.save_bets(self.race1, [])
        with patch.object(scheduler, "fetch_race_result") as fetch, patch.object(scheduler, "send_discord") as send:
            scheduler.summarize_day([self.race1], self.webhook, self.base, sleep=lambda _: None)
            fetch.assert_not_called()
            self.assertIn("本日の買い目はありませんでした", send.call_args.args[1])

    def test_summarize_day_already_done(self):
        scheduler.save_state(self.summary_path, {"done": True})
        with patch.object(scheduler, "fetch_race_result") as fetch, patch.object(scheduler, "send_discord") as send:
            scheduler.summarize_day([self.race1], self.webhook, self.base, sleep=lambda _: None)
            fetch.assert_not_called()
            send.assert_not_called()

    def test_summarize_day_excludes_saved_obstacle_bets(self):
        obstacle = scheduler.Race(self.race2.race_id, "障害レース", self.race2.start,
                                  is_obstacle=True)
        self.save_bets(self.race1, [{"式別": "馬連", "買い目": "1-2"}])
        self.save_bets(obstacle, [{"式別": "馬連", "買い目": "1-2"}])
        with patch.object(scheduler, "fetch_race_result", return_value={"馬連": [((1, 2), 250)]}) as fetch, \
                patch.object(scheduler, "send_discord") as send:
            scheduler.summarize_day([self.race1, obstacle], self.webhook, self.base, sleep=lambda _: None)
            fetch.assert_called_once()
            self.assertEqual(fetch.call_args.args[0], self.race1.race_id)
            message = send.call_args.args[1]
            self.assertIn("購入: 1点 100円 / 的中: 1点", message)
            self.assertNotIn(obstacle.short_label, message)

    def test_summarize_day_only_obstacle_races(self):
        obstacle = scheduler.Race(self.race1.race_id, "障害レース", self.race1.start,
                                  is_obstacle=True)
        self.save_bets(obstacle, [{"式別": "馬連", "買い目": "1-2"}])
        with patch.object(scheduler, "fetch_race_result") as fetch, \
                patch.object(scheduler, "send_discord") as send:
            scheduler.summarize_day([obstacle], self.webhook, self.base, sleep=lambda _: None)
            fetch.assert_not_called()
            send.assert_not_called()
        self.assertFalse(self.summary_path.exists())

    def test_process_race_stores_bets(self):
        ScheduleTests.predictions(self)
        odds = {"tanpuku": pd.DataFrame([{"馬番": 1, "単勝オッズ": 50, "複勝オッズ下限": 2}])}
        with patch.object(scheduler, "fetch_live_race_odds", return_value=odds), patch.object(scheduler, "send_discord"):
            scheduler.process_race(self.race1, self.webhook, self.base,
                                   lambda: self.race1.start - timedelta(seconds=scheduler.NOTIFY_BEFORE_SECONDS))
        state = json.loads((self.base / "suggestions" / "discord_state" / f"{self.race1.race_id}.json")
                           .read_text(encoding="utf-8"))
        self.assertEqual(state["bets"], [{"式別": "複勝", "買い目": "1 馬1", "的中確率(推定)": 0.7,
                                          "オッズ": 2.0, "期待値": 1.4,
                                          "備考": "複勝オッズは下限値で評価（7頭以下のため2着までが的中）"}])


class AutoBetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.race = scheduler.Race("202606040601", "テストレース",
                                   datetime(2026, 9, 20, 10, tzinfo=scheduler.JST))
        self.obstacle_race = scheduler.Race("202606040601", "障害レース",
                                            datetime(2026, 9, 20, 10, tzinfo=scheduler.JST),
                                            is_obstacle=True)
        self.state_path = self.base / "suggestions" / "discord_state" / f"{self.race.race_id}.json"

    def test_parse_bet_combo(self):
        parse = ipat_auto_bet.parse_bet_combo
        self.assertEqual(parse("単勝", "3 馬名"), (3,))
        self.assertEqual(parse("複勝", "14 馬名"), (14,))
        self.assertEqual(parse("枠連", "枠2-枠1"), (1, 2))
        self.assertEqual(parse("馬連", "10-2"), (2, 10))
        self.assertEqual(parse("ワイド", "3-5"), (3, 5))
        self.assertEqual(parse("馬単", "2→1"), (2, 1))
        self.assertEqual(parse("3連複", "14-2-1"), (1, 2, 14))
        self.assertEqual(parse("3連単", "2→1→14"), (2, 1, 14))
        for bet_type, combo in [("馬連", "1-1"), ("枠連", "枠0-枠2"), ("単勝", "19 馬"),
                                 ("3連複", "1-2"), ("馬単", "1-2"), ("不明", "1-2")]:
            self.assertIsNone(parse(bet_type, combo), (bet_type, combo))

    def test_build_nb(self):
        build = ipat_auto_bet.build_nb
        # 中山(6) 日曜(1) 7R 単勝1番 100円
        # ※金額フィールドは100円単位のhex（100円="0001"。js740: 入力欄が「～00円」表記）
        self.assertEqual(build("6", "1", 7, "単勝", (1,), 100),
                         "100067101800000000000000001")
        # 馬連 1-2（2着目ビットは 0x20000 >> (n-1)）
        self.assertEqual(build("6", "1", 7, "馬連", (1, 2), 100),
                         "100067104800010000000000001")
        # 3連複 1-2-3
        self.assertEqual(build("6", "1", 12, "3連複", (1, 2, 3), 100),
                         "10006C107800010000200000001")
        # 枠連 2-3
        nb = build("6", "1", 7, "枠連", (2, 3), 100)
        self.assertEqual(len(nb), 27)
        self.assertEqual(nb[:9], "100067103")
        # 3連複・3連単・ワイド・複勝・馬単も27文字
        for bet_type, combo in [("複勝", (5,)), ("ワイド", (1, 18)), ("馬単", (3, 4)),
                                 ("3連複", (1, 2, 3)), ("3連単", (18, 17, 16))]:
            self.assertEqual(len(build("9", "1", 12, bet_type, combo, 100)), 27)

    def test_auto_bet_skip_obstacle(self):
        state = {"bets": [{"式別": "単勝", "買い目": "1 馬"}], "messages": []}
        with patch.object(scheduler, "buy_race_bets") as buy:
            result = scheduler.auto_bet_race(self.obstacle_race, state, self.state_path)
            buy.assert_not_called()
        self.assertIsNone(result)
        self.assertTrue(state["auto_bet_done"])
        self.assertIn("障害", state["auto_bet_result"])

    def test_auto_bet_success(self):
        state = {"bets": [{"式別": "馬連", "買い目": "1-2"}], "messages": []}
        receipt = ipat_auto_bet.IpatPurchaseResult(1, 12500)
        with patch.object(scheduler, "buy_race_bets", return_value=receipt) as buy:
            result = scheduler.auto_bet_race(self.race, state, self.state_path)
        self.assertEqual(result, f"IPATで 1点 {scheduler.AUTO_BET_YEN}円を自動購入しました"
                                "\n即PAT残高（購入後・購入限度額）: 12,500円")
        buy.assert_called_once_with(self.race.race_id, state["bets"],
                                    yen=scheduler.AUTO_BET_YEN, session=None)
        self.assertTrue(state["auto_bet_done"])
        saved = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["ipat_balance_yen"], 12500)
        self.assertEqual(saved["auto_bet_result"], result)

    def test_auto_bet_balance_unavailable_still_confirms_purchase(self):
        state = {"bets": [{"式別": "馬連", "買い目": "1-2"}], "messages": []}
        with patch.object(scheduler, "buy_race_bets", return_value=ipat_auto_bet.IpatPurchaseResult(1)) as buy:
            result = scheduler.auto_bet_race(self.race, state, self.state_path)
            self.assertIn("即PAT残高（購入後・購入限度額）: 取得できませんでした", result)
            self.assertEqual(state["auto_bet_status"], "confirmed")
            self.assertIsNone(state["ipat_balance_yen"])
            self.assertIsNone(scheduler.auto_bet_race(self.race, state, self.state_path))
            buy.assert_called_once()

    def test_auto_bet_failure_retries(self):
        state = {"bets": [{"式別": "馬連", "買い目": "1-2"}], "messages": []}
        with patch.object(scheduler, "buy_race_bets",
                          side_effect=ipat_auto_bet.IpatError("通信失敗")):
            with self.assertRaises(RuntimeError):
                scheduler.auto_bet_race(self.race, state, self.state_path)
        self.assertFalse(state.get("auto_bet_done", False))

    def test_process_race_auto_bet(self):
        ScheduleTests.predictions(self)
        odds = {"tanpuku": pd.DataFrame([{"馬番": 1, "単勝オッズ": 50, "複勝オッズ下限": 2}])}
        now = lambda: self.race.start - timedelta(seconds=scheduler.NOTIFY_BEFORE_SECONDS)
        ipat_session = object()  # 共有セッションがそのまま buy_race_bets に渡ることを確認
        with patch.object(scheduler, "fetch_live_race_odds", return_value=odds), \
                patch.object(scheduler, "send_discord") as send, \
                patch.object(scheduler, "buy_race_bets", return_value=ipat_auto_bet.IpatPurchaseResult(1, 0)) as buy:
            scheduler.process_race(self.race, "https://discord.com/api/webhooks/123/secret",
                                   self.base, now, auto_bet=True, ipat_session=ipat_session)
            buy.assert_called_once()
            self.assertIs(buy.call_args.kwargs["session"], ipat_session)
            messages = [call.args[1] for call in send.call_args_list]
            self.assertTrue(any("自動購入" in m for m in messages))
            self.assertTrue(any("即PAT残高（購入後・購入限度額）: 0円" in m for m in messages))
            # 2回目は購入しない
            scheduler.process_race(self.race, "https://discord.com/api/webhooks/123/secret",
                                   self.base, now, auto_bet=True, ipat_session=ipat_session)
            buy.assert_called_once()

    # -- buy_race_bets（セッション共有） -------------------------------------

    def _mock_ipat_session(self):
        session = Mock()
        session.lock = threading.Lock()
        session.stale.return_value = False
        meeting = {"jyo_char": "6", "week_char": "1", "kai": 4, "day": 9,
                   "jyo_index": 0, "letter": "A", "races": []}
        session.find_meeting.return_value = meeting
        return session, meeting

    def test_buy_race_bets_shared_session(self):
        # 共有セッションではログイン・クローズを行わず、そのまま投票する
        session, meeting = self._mock_ipat_session()
        session.place_bets.return_value = 2
        bets = [{"式別": "馬連", "買い目": "10-2"}, {"式別": "単勝", "買い目": "3 馬名"}]
        points = ipat_auto_bet.buy_race_bets("202606040907", bets, session=session)
        self.assertEqual(points, 2)
        session.login.assert_not_called()
        session.close.assert_not_called()
        session.find_meeting.assert_called_once_with(6, 4, 9)
        session.place_bets.assert_called_once_with(
            meeting, 7, [("馬連", (2, 10)), ("単勝", (3,))], ipat_auto_bet.UNIT_YEN)

    def test_buy_race_bets_relogin_on_session_expired(self):
        # 共有セッション切れ時は再ログインして1回だけ再試行する
        session, _ = self._mock_ipat_session()
        session.place_bets.side_effect = [ipat_auto_bet.IpatSessionExpired("切れ"), 1]
        points = ipat_auto_bet.buy_race_bets("202606040907",
                                             [{"式別": "馬連", "買い目": "1-2"}], session=session)
        self.assertEqual(points, 1)
        session.login.assert_called_once_with()
        self.assertEqual(session.place_bets.call_count, 2)

    def test_buy_race_bets_relogin_only_once(self):
        # 再試行でもセッション切れなら諦めて例外を投げる（無限リトライしない）
        session, _ = self._mock_ipat_session()
        session.place_bets.side_effect = ipat_auto_bet.IpatSessionExpired("切れ")
        with self.assertRaises(ipat_auto_bet.IpatSessionExpired):
            ipat_auto_bet.buy_race_bets("202606040907",
                                        [{"式別": "馬連", "買い目": "1-2"}], session=session)
        session.login.assert_called_once_with()

    def test_buy_race_bets_no_relogin_on_other_errors(self):
        # セッション切れ以外のエラー（発売締切など）では再ログインしない
        session, _ = self._mock_ipat_session()
        session.place_bets.side_effect = ipat_auto_bet.IpatError("発売中ではありません")
        with self.assertRaises(ipat_auto_bet.IpatError):
            ipat_auto_bet.buy_race_bets("202606040907",
                                        [{"式別": "馬連", "買い目": "1-2"}], session=session)
        session.login.assert_not_called()
        session.place_bets.assert_called_once()

    def test_buy_race_bets_own_session(self):
        # セッション未指定時は自分でログインし、終了時にクローズする
        with patch.object(ipat_auto_bet, "IpatSession") as cls:
            session = cls.return_value
            session.find_meeting.return_value = {"jyo_char": "6", "week_char": "1"}
            session.place_bets.return_value = 1
            points = ipat_auto_bet.buy_race_bets("202606040907", [{"式別": "馬連", "買い目": "1-2"}])
        self.assertEqual(points, 1)
        session.login.assert_called_once_with()
        session.close.assert_called_once_with()

    def test_buy_race_bets_relogin_when_stale(self):
        # 共有セッションが長時間アイドル（stale）なら、投票前にログインし直す
        session, _ = self._mock_ipat_session()
        session.stale.return_value = True
        session.place_bets.return_value = 1
        points = ipat_auto_bet.buy_race_bets("202606040907",
                                             [{"式別": "馬連", "買い目": "1-2"}], session=session)
        self.assertEqual(points, 1)
        session.login.assert_called_once_with()
        session.place_bets.assert_called_once()  # 事前再ログインのみ（リトライではない）

    def _place_bets_session(self, response_html):
        """place_bets 本体をテストするため、実セッションの通信層だけをモック化する"""
        session = ipat_auto_bet.IpatSession(sleep=lambda s: None)
        meeting = {"jyo_char": "6", "week_char": "1", "kai": 4, "day": 9,
                   "jyo_index": 0, "letter": "A",
                   "races": ["0950120" + "0" * 19] * 12}  # [4:6]!=00, [6]="0"(発売中)
        session.meetings = [meeting]
        session._s_fields = {}
        session._post_text = Mock(return_value=response_html)
        return session, meeting

    def test_purchase_result_balance_comes_from_confirmation_response(self):
        nb = ipat_auto_bet.build_nb("6", "1", 7, "馬連", (1, 2), 500)
        confirmation = (f'<SCRIPT>Nb[0] = "{nb}";</SCRIPT>'
                        '<FORM NAME="FORM0"><INPUT NAME="g" VALUE="741">'
                        '<INPUT NAME="zj" VALUE="002550000013000"></FORM>')
        for field, expected in [
            ('<INPUT TYPE=HIDDEN NAME=zj VALUE="002540000012500">', 12500),
            ("<input value='002540000000000' name='zj' type='hidden'>", 0),
            ('<INPUT NAME="zj" VALUE="invalid">', None),
            ('<INPUT NAME="zj" VALUE="12500">', None),
            ("", None),
        ]:
            with self.subTest(field=field):
                session, _ = self._place_bets_session(confirmation)
                self.addCleanup(session.close)
                # 実際のbuy_race_betsを通し、購入前残高を使わず完了応答を返すことを確認。
                session.logged_in_at = ipat_auto_bet.time.monotonic()
                session._post_text.side_effect = [confirmation, f'<SCRIPT>Nb[0] = "{nb}";</SCRIPT>{field}']
                receipt = ipat_auto_bet.buy_race_bets("202606040907", [
                    {"式別": "馬連", "買い目": "1-2"}], session=session)
                self.assertEqual(receipt, 1)
                self.assertEqual(receipt * 500, 500)
                self.assertEqual(receipt.balance_yen, expected)
                self.assertEqual(session._post_text.call_count, 2)

    def test_place_bets_session_expired_on_pw741(self):
        # pw_741 がトップページ(g=730)を返した → セッション切れ（再ログイン可能）
        html = '<FORM NAME="FORM0"><INPUT TYPE=HIDDEN NAME=uh VALUE="x">' \
               '<INPUT TYPE=HIDDEN NAME=g VALUE="730"></FORM>'
        session, meeting = self._place_bets_session(html)
        with self.assertRaises(ipat_auto_bet.IpatSessionExpired):
            session.place_bets(meeting, 7, [("馬連", (1, 2))], 100)

    def test_place_bets_genuine_rejection_is_not_session_expired(self):
        # pw_741 が確認ページ(g=741)を返したが受理0件 → 締切等の通常拒否。
        # セッション切れではないので再ログイン対象にしない（無駄なリトライを防ぐ）
        html = '<SCRIPT>Nb[0] = "0";</SCRIPT>' \
               '<FORM NAME="FORM0"><INPUT TYPE=HIDDEN NAME=uh VALUE="x">' \
               '<INPUT TYPE=HIDDEN NAME=inetid VALUE="i"><INPUT TYPE=HIDDEN NAME=g VALUE="741">' \
               '<INPUT TYPE=HIDDEN NAME=t VALUE="123"></FORM>'
        session, meeting = self._place_bets_session(html)
        with self.assertRaises(ipat_auto_bet.IpatError) as cm:
            session.place_bets(meeting, 7, [("馬連", (1, 2))], 100)
        self.assertNotIsInstance(cm.exception, ipat_auto_bet.IpatSessionExpired)


class SchedulePostTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.webhook = "https://discord.com/api/webhooks/123/secret"
        self.state_path = self.base / "suggestions" / "discord_state" / "schedule_20260920.json"

    def race(self, race_id, name, start):
        return scheduler.Race(race_id, name, start)

    def races(self):
        return [
            self.race("202607040703", "レースC", datetime(2026, 9, 20, 12, 30, tzinfo=scheduler.JST)),
            self.race("202606040601", "レースA", datetime(2026, 9, 20, 10, 0, tzinfo=scheduler.JST)),
            self.race("202606040612", "レースB", datetime(2026, 9, 20, 16, 0, tzinfo=scheduler.JST)),
        ]

    def test_build_schedule_messages_order_and_format(self):
        messages = scheduler.build_schedule_messages(self.races())
        self.assertEqual(len(messages), 1)
        message = messages[0]
        self.assertTrue(message.startswith("_ _\n本日のスケジュール (2026/09/20)\n```"))
        self.assertTrue(message.endswith("\n```"))
        self.assertEqual(message.count("```"), 2)
        lines = message.splitlines()
        body = [line for line in lines if "レース" in line]
        self.assertEqual(body, ["10:00 中山  1R レースA",
                                "12:30 中京  3R レースC",
                                "16:00 中山 12R レースB"])

    def test_build_schedule_messages_split(self):
        races = [self.race(f"20260604{1 + i // 12:02d}{1 + i % 12:02d}", f"テストレース{i}" + "あ" * 30,
                           datetime(2026, 9, 20, 10, 0, tzinfo=scheduler.JST) + timedelta(minutes=5 * i))
                 for i in range(100)]
        messages = scheduler.build_schedule_messages(races)
        self.assertGreater(len(messages), 1)
        for message in messages:
            self.assertLessEqual(len(message), 1900)
            self.assertEqual(message.count("```"), 2)
            self.assertIn("本日のスケジュール (2026/09/20)", message)
        self.assertEqual(sum(message.count("テストレース") for message in messages), 100)

    def test_post_schedule_and_skip_when_done(self):
        with patch.object(scheduler, "send_discord") as send:
            scheduler.post_schedule(self.races(), self.webhook, self.base)
            self.assertEqual(send.call_count, 1)
            scheduler.post_schedule(self.races(), self.webhook, self.base)
            send.assert_called_once()
        self.assertTrue(json.loads(self.state_path.read_text(encoding="utf-8"))["done"])

    def test_post_schedule_no_races(self):
        with patch.object(scheduler, "send_discord") as send:
            scheduler.post_schedule([], self.webhook, self.base)
            send.assert_not_called()
        self.assertFalse(self.state_path.exists())

    def test_post_schedule_excludes_obstacle_races(self):
        races = self.races()
        obstacle = scheduler.Race("202606040604", "障害レース", races[0].start,
                                  is_obstacle=True)
        with patch.object(scheduler, "send_discord") as send:
            scheduler.post_schedule([*races, obstacle], self.webhook, self.base)
            send.assert_called_once()
            message = send.call_args.args[1]
            self.assertNotIn(obstacle.name, message)
            for race in races:
                self.assertIn(race.name, message)

    def test_post_schedule_only_obstacle_races(self):
        obstacle = scheduler.Race("202606040604", "障害レース", self.races()[0].start,
                                  is_obstacle=True)
        with patch.object(scheduler, "send_discord") as send:
            scheduler.post_schedule([obstacle], self.webhook, self.base)
            send.assert_not_called()
        self.assertFalse(self.state_path.exists())


if __name__ == "__main__":
    unittest.main()
