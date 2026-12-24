import csv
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

from prediction_dashboard import (
    Handler, JST, METRICS, PredictionDashboard, evaluate_race, finish_row,
    load_predictions, parse_result_page, summarize, validate_finishes,
)


class PredictionDashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / "predictions").mkdir()
        (self.base / "CSV_kekka").mkdir()
        self.app = PredictionDashboard(self.base, auto_fetch=False)
        self.race_id = "202605040401"

    def write_csv(self, path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def prediction(self, race_id=None, file=None):
        race_id = race_id or self.race_id
        rows = []
        for number, probabilities in enumerate(((.4, .45, .6), (.3, .7, .75), (.2, .4, .9), (.1, .3, .55)), 1):
            rows.append({"開催日": f"{race_id[:4]}年 第4回4日目", "競馬場": "東京", "レース番号": f"{int(race_id[-2:])}R",
                         "URLコード": race_id[2:], "馬番": number, "馬名": f"テスト馬{number}", **dict(zip(METRICS, probabilities))})
        self.write_csv(self.base / "predictions" / (file or f"pred_{race_id}.csv"), rows)
        return rows

    def result(self, finishes=(4, 1, 2, 3), race_id=None, date="2026-10-11"):
        race_id = race_id or self.race_id
        result = {"race_id": race_id, "date": date, "name": "テストレース", "start": f"{date}T10:00:00+09:00",
                  "horses": validate_finishes([finish_row(i, value) for i, value in enumerate(finishes, 1)]), "reason": None}
        self.app.save_result(race_id, result)
        return result

    def test_each_probability_selects_its_own_top_horse(self):
        self.prediction()
        self.result()
        data = self.app.snapshot({})
        self.assertEqual([m["hits"] for m in data["summary"]["metrics"]], [0, 1, 1])
        self.assertEqual([m["rate"] for m in data["summary"]["metrics"]], [0, 100, 100])
        horses = data["races"][0]["horses"]
        self.assertEqual(horses[0]["selected"], [True, False, False])
        self.assertEqual(horses[1]["selected"], [False, True, False])
        self.assertEqual(horses[2]["selected"], [False, False, True])

    def test_top_n_is_per_horse_precision_and_pending_is_excluded(self):
        self.prediction()
        self.result()
        self.prediction("202605040402")
        data = self.app.snapshot({"top": "2"})
        self.assertEqual([m["rate"] for m in data["summary"]["metrics"]], [50, 50, 100])
        self.assertTrue(all(m["evaluated"] == 2 and m["pending"] == 2 for m in data["summary"]["metrics"]))
        self.assertEqual((data["summary"]["races"], data["summary"]["settled"]), (2, 1))

    def test_scratched_no_promotion_dnf_and_dead_heat(self):
        self.prediction()
        self.result(("取消", 1, 2, "中止"))
        metrics = self.app.snapshot({})["summary"]["metrics"]
        self.assertEqual((metrics[0]["evaluated"], metrics[0]["excluded"], metrics[0]["rate"]), (0, 1, None))
        self.result(("中止", 1, 2, "失格"))
        metrics = self.app.snapshot({})["summary"]["metrics"]
        self.assertEqual((metrics[0]["evaluated"], metrics[0]["rate"]), (1, 0))
        self.result(("1着(同着)", "1着", 3, 4))
        metrics = self.app.snapshot({"top": "2"})["summary"]["metrics"]
        self.assertEqual([m["rate"] for m in metrics], [100, 100, 100])

    def test_equal_probabilities_choose_lowest_number_not_csv_order(self):
        rows = self.prediction()
        for row in rows:
            row.update(dict(zip(METRICS, (.25, .5, .75))))
        self.write_csv(self.base / "predictions" / f"pred_{self.race_id}.csv", list(reversed(rows)))
        self.result((1, 2, 3, 4))
        horse = self.app.snapshot({})["races"][0]["horses"][0]
        self.assertEqual(horse["number"], 1)
        self.assertEqual(horse["selected"], [True, True, True])

    def test_duplicate_predictions_and_combined_file_not_double_counted(self):
        rows = self.prediction()
        self.write_csv(self.base / "predictions" / "_all_predictions.csv", rows)
        self.assertEqual(self.app.snapshot({})["loaded"], 1)
        self.prediction(file="pred_duplicate.csv")
        data = self.app.snapshot({})
        self.assertEqual(data["loaded"], 0)
        self.assertIn("重複", data["warnings"][0])

    def test_bad_probability_or_identity_is_not_evaluated(self):
        for invalid in ({"1着確率": "nan"}, {"URLコード": "202605040402"}, {"馬番": 19}, {"3着以内確率": ".1"}):
            with self.subTest(invalid=invalid):
                rows = self.prediction()
                rows[0].update(invalid)
                self.write_csv(self.base / "predictions" / f"pred_{self.race_id}.csv", rows)
                data = self.app.snapshot({})
                self.assertEqual(data["loaded"], 0)
                self.assertTrue(data["warnings"])

    def test_missing_horse_or_incomplete_result_does_not_count_as_loss(self):
        self.prediction()
        result = self.result((1, 2, 3, 4))
        result["horses"].pop()
        self.app.save_result(self.race_id, result)
        data = self.app.snapshot({})
        self.assertFalse(data["races"][0]["settled"])
        self.assertEqual(data["summary"]["metrics"][0]["pending"], 1)
        self.assertIn("馬番", data["races"][0]["reason"])
        with self.assertRaises(ValueError):
            validate_finishes([finish_row(1, 1), finish_row(2, 3)])

    def test_local_result_precedence_and_race_identity(self):
        self.prediction()
        self.result()
        rows = [{"年": 2026, "競馬場": 5, "回": 4, "日": 4, "レース": 1,
                 "URLコード": self.race_id[2:], "馬番": i, "着順": f"{i}着"} for i in range(1, 5)]
        path = self.base / "CSV_kekka" / f"horse_racing_data_{self.race_id[2:]}.csv"
        self.write_csv(path, rows)
        data = self.app.snapshot({})
        self.assertEqual(data["summary"]["metrics"][0]["hits"], 1)
        self.assertEqual(data["races"][0]["source"], "CSV_kekka")
        rows[0]["年"] = 2025
        self.write_csv(path, rows)
        data = self.app.snapshot({})
        self.assertEqual(data["races"][0]["source"], "netkeiba")
        self.assertIn("一致", data["warnings"][0])

    def test_dynamic_updates_filters_and_unknown_dates(self):
        self.prediction()
        self.assertEqual(self.app.snapshot({"year": "2026", "month": "10"})["summary"]["races"], 0)
        self.result()
        self.assertEqual(self.app.snapshot({"year": "2026", "month": "10"})["summary"]["races"], 1)
        self.assertEqual(self.app.snapshot({"year": "2026", "month": "9"})["summary"]["races"], 0)
        self.assertEqual(self.app.snapshot({"place": "京都"})["summary"]["races"], 0)
        self.prediction("202505040401")
        self.result(race_id="202505040401", date="2025-10-11")
        self.assertEqual(self.app.snapshot({})["years"], [2026, 2025])
        (self.base / "predictions" / "pred_202505040401.csv").unlink()
        self.assertEqual(self.app.snapshot({})["loaded"], 1)
        for query in ({"top": "0"}, {"year": "2026", "month": "13"}, {"month": "10"}):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.app.snapshot(query)

    def test_parse_result_page_confirmation_and_metadata(self):
        base = '<link rel="canonical" href="https://race.netkeiba.com/race/result.html?race_id=202605040401"><div id="RaceList_DateList"><dd class="Active"><a href="?kaisai_date=20261011">10/11</a></dd></div><div class="RaceName">テスト</div><div class="RaceData01">10:00発走</div>'
        table = '<table id="All_Result_Table">' + ''.join(f'<tr class="HorseList"><td class="Num Txt_C">{i}</td><td class="Rank">{rank}</td></tr>' for i, rank in [(1, 1), (2, 2), (3, "取消")]) + '</table>'
        payout = '<table class="Payout_Detail_Table"><tr><td class="Payout">100円</td></tr></table>'
        pending = parse_result_page(self.race_id, base + table)
        self.assertIsNone(pending["horses"])
        complete = parse_result_page(self.race_id, base + table + payout)
        self.assertEqual(complete["date"], "2026-10-11")
        self.assertEqual(complete["horses"][-1]["status"], "scratched")
        with self.assertRaises(ValueError):
            parse_result_page("202605040402", base + table + payout)

    def test_sync_retries_failed_results_and_skips_cached_and_future(self):
        self.prediction()
        self.prediction("202605040402")
        self.prediction("202605040403")
        complete = self.result()
        self.app.save_result("202605040403", {"race_id": "202605040403", "date": "2026-10-12", "start": "2026-10-12T10:00:00+09:00", "horses": None})
        now = datetime(2026, 10, 11, 12, tzinfo=JST)
        with patch("prediction_dashboard.fetch_result", side_effect=requests.Timeout()) as fetch, patch.object(self.app.stop, "wait", return_value=False):
            self.app.sync_once(Mock(), now)
            self.app.sync_once(Mock(), now)
            self.assertEqual(fetch.call_count, 1)
        self.assertIn("202605040402", self.app.errors)
        self.app.retry_after.clear()
        with patch("prediction_dashboard.fetch_result", return_value={**complete, "race_id": "202605040402"}), patch.object(self.app.stop, "wait", return_value=False):
            self.app.sync_once(Mock(), now)
        self.assertNotIn("202605040402", self.app.errors)
        self.assertEqual(self.app.snapshot({})["summary"]["settled"], 2)

    def test_aggregate_is_weighted_by_evaluated_horses(self):
        self.prediction()
        prediction = load_predictions(self.base / "predictions")[0][0]
        race1 = evaluate_race(prediction, self.result((1, 2, 3, 4)), 2)
        race2 = evaluate_race(prediction, self.result(("取消", 2, 1, 3)), 2)
        summary = summarize([race1, race2])
        self.assertAlmostEqual(summary["metrics"][0]["rate"], 100 / 3)

    def test_http_api_and_static_asset_allowlist(self):
        self.prediction()
        self.result()
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, dashboard=self.app))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        with urlopen(url + "/") as response:
            self.assertIn("予想的中率", response.read().decode("utf-8"))
        with urlopen(url + "/api/predictions?top=2") as response:
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(json.load(response)["summary"]["metrics"][0]["rate"], 50)
        for path, code in (("/api/predictions?top=0", 400), ("/ipat_login_info.py", 404)):
            with self.assertRaises(HTTPError) as error:
                urlopen(url + path)
            self.assertEqual(error.exception.code, code)


if __name__ == "__main__":
    unittest.main()
