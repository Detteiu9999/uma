import json
import tempfile
import threading
import unittest
from datetime import datetime
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import urlopen

import requests

from bet_dashboard import Dashboard, Handler, JST, fetch_payouts, read_races


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.app = Dashboard(self.base, auto_fetch=False)
        self.app.state_dir.mkdir(parents=True)

    def record(self, race_id="202605040301", bets=None, amount=300, date="2026/10/10",
               legacy=False, sent=None):
        if bets is None:
            bets = [{"式別": "馬連", "買い目": "2-1"}, {"式別": "馬単", "買い目": "2→1"}]
        message = f"_ _\n東京 {int(race_id[-2:])}R テスト 発走 {date} 10:05 JST\n"
        message += "\n".join(f"{b['式別']} {b['買い目']} | 確率 20.00% | オッズ 5 | 期待値 1.000" for b in bets)
        state = {"messages": [message], "sent": 1, "done": True}
        if not legacy:
            state["bets"] = bets
        if amount:
            receipt = f"IPATで {len(bets)}点 {len(bets) * amount:,}円を自動購入しました"
            state.update(auto_bet_done=True, auto_bet_result=receipt)
            state["messages"].append(receipt)
            state["sent"] = 2
        if sent is not None:
            state["sent"] = sent
        self.write(race_id, state)
        return state

    def write(self, name, state):
        (self.app.state_dir / f"{name}.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

    def test_actual_amount_order_and_pending_denominator(self):
        self.record()
        self.record("202605040302", amount=100)
        self.app.save_payouts("202605040301", {"馬連": [((1, 2), 250)], "馬単": [((1, 2), 500)]})
        data = self.app.snapshot({})
        s = data["summary"]
        self.assertEqual((s["purchased"], s["bet"], s["pending_bet"]), (800, 600, 200))
        self.assertEqual((s["return"], s["profit"], s["roi"], s["hits"]), (750, 150, 125, 1))
        self.assertEqual(data["daily"][0]["cumulative_profit"], 150)
        self.assertEqual(sum(d["return"] for d in data["by_type"]), 750)

    def test_legacy_notifications_are_not_actual_purchases(self):
        self.record(amount=None, legacy=True)
        self.write("schedule_20261010", {"done": True})
        self.write("summary_20261010", {"done": True})
        self.app.save_payouts("202605040301", {"馬連": [((1, 2), 250)], "馬単": [((2, 1), 500)]})
        self.assertEqual(self.app.snapshot({})["summary"]["purchased"], 0)
        data = self.app.snapshot({"mode": "simulation", "stake": "200"})
        self.assertEqual(data["source"]["races"], 1)
        self.assertEqual(data["summary"]["purchased"], 400)
        self.assertEqual(data["summary"]["return"], 1500)

    def test_live_addition_update_and_missing_bet_type(self):
        self.record(amount=100)
        self.assertIsNone(self.app.snapshot({})["summary"]["roi"])
        self.app.save_payouts("202605040301", {"馬連": [((1, 2), 250)]})
        data = self.app.snapshot({})
        self.assertEqual(data["summary"]["roi"], 250)
        self.assertEqual(data["summary"]["pending_bet"], 100)
        self.record("202605040302", amount=200)
        self.assertEqual(self.app.snapshot({})["summary"]["purchased"], 600)
        self.app.save_payouts("202605040301", {"馬連": [((1, 2), 300)], "馬単": [((2, 1), 400)]})
        self.assertEqual(self.app.snapshot({})["summary"]["return"], 700)
        (self.app.state_dir / "202605040302.json").unlink()
        self.assertEqual(self.app.snapshot({})["summary"]["purchased"], 200)

    def test_filters_and_weighted_roi(self):
        self.record(amount=100)
        self.record("202605040401", amount=300, date="2026/10/11")
        self.app.save_payouts("202605040301", {"馬連": [((1, 2), 250)], "馬単": [((2, 1), 500)]})
        self.app.save_payouts("202605040401", {"馬連": [((3, 4), 250)], "馬単": [((3, 4), 500)]})
        self.assertEqual(self.app.snapshot({})["summary"]["roi"], 93.75)
        data = self.app.snapshot({"from": "2026-10-10", "to": "2026-10-10", "type": "馬連", "place": "東京"})
        self.assertEqual(data["summary"]["purchased"], 100)
        self.assertEqual(data["summary"]["roi"], 250)
        self.assertEqual(len(data["races"]), 1)
        self.assertEqual(self.app.snapshot({"place": "京都"})["summary"]["points"], 0)
        for query in ({"stake": "0"}, {"stake": "150"}, {"from": "bad"},
                      {"from": "2026-10-11", "to": "2026-10-10"}):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.app.snapshot(query)

    def test_partial_notifications_do_not_change_purchased_bets(self):
        state = self.record(sent=0)
        self.assertEqual(self.app.snapshot({})["summary"]["points"], 2)
        self.assertEqual(self.app.snapshot({"mode": "simulation"})["summary"]["points"], 0)
        state["messages"].insert(1, "東京 1R テスト 発走 2026/10/10 10:05 JST\n複勝 3 馬名 | 確率 50% | オッズ 2 | 期待値 1")
        state["sent"] = 1
        self.write("202605040301", state)
        self.assertEqual(self.app.snapshot({"mode": "simulation"})["summary"]["points"], 2)

    def test_bad_records_do_not_break_good_records(self):
        self.record()
        state = self.record("202605040302")
        state["auto_bet_result"] = "IPATで 1点 300円を自動購入しました"
        self.write("202605040302", state)
        self.write("202605040303", [])
        (self.app.state_dir / "202605040304.json").write_text("{", encoding="utf-8")
        data = self.app.snapshot({})
        self.assertEqual(data["summary"]["purchased"], 600)
        self.assertEqual(len(data["warnings"]), 3)

    def test_corrupt_cache_is_pending(self):
        self.record()
        self.app.save_payouts("202605040301", {"馬連": [((1, 2), 250)]})
        (self.app.cache_dir / "202605040301.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.app.snapshot({})["summary"]["pending_bet"], 600)

    def test_sync_caches_success_retries_errors_and_skips_future(self):
        self.record()
        self.record("202605040302")
        self.record("202605040401", date="2026/10/11")
        now = datetime(2026, 10, 10, 12, tzinfo=JST)
        with patch("bet_dashboard.fetch_payouts", side_effect=[requests.Timeout(), {"馬連": [((1, 2), 250)]}]) as fetch, \
                patch.object(self.app.stop, "wait", return_value=False):
            self.app.sync_once(Mock(), now)
            self.assertEqual(fetch.call_count, 2)
            self.app.sync_once(Mock(), now)
            self.assertEqual(fetch.call_count, 2)
        self.assertEqual(len(self.app.errors), 1)
        self.assertEqual(self.app.snapshot({})["summary"]["return"], 750)
        self.assertEqual(len(list(self.app.cache_dir.glob("*.json"))), 1)

    def test_refunds_are_not_counted_as_losses(self):
        session = Mock()
        session.get.return_value.text = "<html>返還 3番</html>"
        jra = Mock()
        with self.assertRaisesRegex(ValueError, "返還"):
            fetch_payouts("202605040301", session, "2026-10-10", jra)
        jra.fetch_payouts.assert_not_called()

    def test_http_failure_falls_back_to_jra_and_settles_purchases(self):
        self.record("202608050212", date="2026/11/08", bets=[{"式別": "単勝", "買い目": "12"}], amount=500)
        session = Mock()
        session.get.return_value.raise_for_status.side_effect = requests.HTTPError("400 Bad Request")
        with patch("bet_dashboard.JraPayoutClient") as client, patch.object(self.app.stop, "wait", return_value=False):
            client.return_value.fetch_payouts.return_value = {"単勝": [((12,), 5730)]}
            self.app.sync_once(session, datetime(2026, 11, 9, tzinfo=JST))
        client.return_value.fetch_payouts.assert_called_once_with("202608050212", "2026-11-08")
        summary = self.app.snapshot({})["summary"]
        self.assertEqual((summary["pending_bet"], summary["return"], summary["hits"]), (0, 28650, 1))
        self.assertEqual(self.app.errors, {})

    def test_jra_failure_stays_pending_and_worker_retries_later(self):
        self.record()
        session = Mock()
        session.get.side_effect = requests.Timeout()
        with patch("bet_dashboard.JraPayoutClient") as client, patch.object(self.app.stop, "wait", return_value=False):
            client.return_value.fetch_payouts.side_effect = RuntimeError("JRA側でパラメータエラー")
            self.app.sync_once(session, datetime(2026, 11, 9, tzinfo=JST))
            self.app.sync_once(session, datetime(2026, 11, 9, tzinfo=JST))
        self.assertEqual(session.get.call_count, 1)
        self.assertEqual(self.app.snapshot({})["summary"]["pending_bet"], 600)
        self.assertIn("JRA", self.app.errors["202605040301"])

    def test_http_serves_dynamic_stats_and_only_dashboard_assets(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, dashboard=self.app))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        with urlopen(url + "/") as response:
            self.assertIn("馬券購入成績", response.read().decode("utf-8"))
        with urlopen(url + "/api/stats") as response:
            self.assertEqual(json.load(response)["summary"]["purchased"], 0)
        self.record()
        with urlopen(url + "/api/stats") as response:
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(json.load(response)["summary"]["purchased"], 600)
        for path, status in (("/api/stats?stake=150", 400), ("/ipat_login_info.py", 404),
                             ("/../discord_webhook_url.py", 404)):
            with self.subTest(path=path), self.assertRaises(HTTPError) as error:
                urlopen(url + path)
            self.assertEqual(error.exception.code, status)


if __name__ == "__main__":
    unittest.main()
