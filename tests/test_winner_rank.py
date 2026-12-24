import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

import fetch_odds
import predict_model
import schedule_bets
import suggest_bets
import ipat_auto_bet
from verification import benchmark_prediction_latency as latency
import winner_rank as wr
import winner_rank_core as core


class WinnerRankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = wr.MODEL_DIR/"deployment_check"
        cls.expected = core.read_json(cls.fixture/"expected.json")
        # Immutable imported research artifact, independent of later retrains.
        cls.model = wr.WinnerRank(resolve_current=False)

    def inputs(self, code):
        frame = wr.read_entries(self.fixture/"CSV_predict"/f"horse_racing_data_{code}.csv", code)
        info = core.base.decode_url_code(code)
        pattern = f"odds_*_{info['競馬場名']}{info['回']}回{info['日']}日_{info['レース番号']}R_*.csv"
        odds = {p.stem.rsplit("_", 1)[-1]: pd.read_csv(p, encoding="utf-8-sig")
                for p in (self.fixture/"odds").glob(pattern)}
        return frame, odds

    def test_imported_model_probabilities_and_bets_match_research(self):
        for code, expected in self.expected.items():
            with self.subTest(code=code):
                frame, odds = self.inputs(code)
                result = self.model.predict_frame(frame, odds["tanpuku"])
                self.assertEqual(result["馬番"].tolist(), expected["numbers"])
                for col, key in (("1着確率", "p1"), ("2着以内確率", "p2"), ("3着以内確率", "p3")):
                    np.testing.assert_allclose(result[col], expected[key], rtol=0, atol=1e-12)
                horses = [suggest_bets.Horse(r) for r in result.to_dict("records")]
                reference_rules = {k: tuple(float("inf") if v is None else v for v in values)
                                   for k, values in self.model.policy["rules"].items()}
                # Production betting thresholds are user-editable. Reproduce
                # the archived experiment with its own recorded thresholds.
                with patch.dict(suggest_bets.DISCORD_BET_RULES, reference_rules, clear=True):
                    actual = suggest_bets.suggest_for_race(horses, odds, 1., discord_only=True,
                                                          stage_exponents=self.model.exponents)
                self.assertEqual(actual, expected["bets"])

    def test_result_fields_do_not_change_features(self):
        frame, odds = self.inputs(next(iter(self.expected)))
        q = odds["tanpuku"].set_index("馬番")["単勝オッズ"].reindex(frame["馬番"].astype(int)).to_numpy(float)
        before, _ = core.features(frame, q)
        altered = frame.copy()
        for col in ("着順", "タイム", "スピード指数", "馬体重", "脚質:逃先差追", "通算_全"):
            altered[col] = "future information"
        after, _ = core.features(altered, q)
        pd.testing.assert_frame_equal(before, after)

    def test_csv_schema_metadata_and_existing_odds_appends(self):
        code = next(iter(self.expected))
        frame, odds = self.inputs(code)
        result = self.model.predict_frame(frame, odds["tanpuku"])
        with tempfile.TemporaryDirectory() as tmp:
            path = wr.write_prediction(result, tmp)
            written = pd.read_csv(path, encoding="utf-8-sig")
            self.assertEqual(written.columns.tolist(), wr.BASE_COLUMNS+wr.RANK_COLUMNS)
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
            aggregate = pd.read_csv(Path(tmp)/"_all_predictions.csv", encoding="utf-8-sig")
            self.assertEqual(aggregate.columns.tolist(), wr.BASE_COLUMNS)
            self.assertEqual(len(aggregate), len(frame))
            info = core.base.decode_url_code(code)
            key = {(f"{info['年']}年 第{info['回']}回{info['日']}日目", info["競馬場名"], f"{info['レース番号']}R")}
            by_num = odds["tanpuku"].set_index("馬番").to_dict("index")
            fetch_odds.update_prediction_csvs(tmp, key, by_num, "2026-10-24 09:00:00")
            appended = pd.read_csv(path, encoding="utf-8-sig")
            self.assertTrue(set(wr.QUOTE_COLUMNS) <= set(appended))
            self.assertEqual(wr.prediction_metadata(appended, tmp)["model_sha256"], self.model.sha256)
            loaded = suggest_bets.load_predictions(tmp)
            self.assertEqual(next(iter(loaded.values())).attrs["winner_rank"]["stage_exponents"], self.model.exponents)
            tampered = appended.copy()
            tampered.loc[0, "1着確率"] *= .9
            with self.assertRaises(ValueError):
                wr.prediction_metadata(tampered, tmp)

    def test_changed_odds_recompute_prediction_and_preserve_csv_columns(self):
        code = next(iter(self.expected))
        frame, odds = self.inputs(code)
        original = self.model.predict_frame(frame, odds["tanpuku"])
        changed = {key: value.copy() for key, value in odds.items()}
        changed["tanpuku"]["単勝オッズ"] = pd.to_numeric(changed["tanpuku"]["単勝オッズ"])
        changed["tanpuku"].loc[0, "単勝オッズ"] *= 5
        with tempfile.TemporaryDirectory() as tmp:
            path = wr.write_prediction(original, tmp)
            saved = pd.read_csv(path, encoding="utf-8-sig")
            refreshed, exponents = wr.refresh_for_suggestions(saved, changed, tmp, self.fixture)
            self.assertFalse(np.allclose(original["1着確率"], refreshed["1着確率"]))
            self.assertEqual(len(exponents), 2)
            self.assertEqual(pd.read_csv(path, nrows=0).columns.tolist(), wr.BASE_COLUMNS+wr.RANK_COLUMNS)

    def test_only_explicit_withdrawals_can_be_removed(self):
        frame = pd.DataFrame({"馬番": [1, 2, 3, 4], "馬名": ["a", "b", "c", "d"]})
        quotes = pd.DataFrame({"馬番": [1, 2, 3, 4], "単勝オッズ": [2., 3., 4., np.nan]})
        with self.assertRaises(ValueError):
            wr.align_quotes(frame, quotes)
        quotes["単勝オッズ"] = quotes["単勝オッズ"].astype(object)
        quotes.loc[3, "単勝オッズ"] = "取消"
        active, odds = wr.align_quotes(frame, quotes)
        self.assertEqual(active["馬番"].tolist(), [1, 2, 3])
        np.testing.assert_array_equal(odds, [2., 3., 4.])

    def test_predict_cli_uses_existing_filename_and_column_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, "-X", "utf8", str(wr.ROOT/"predict_model.py"), "--predict-only",
                   "--model", "winner_rank",
                   "--input-dir", str(self.fixture/"CSV_predict"), "--odds-dir", str(self.fixture/"odds"),
                   "--output-dir", tmp, "--no-fetch-odds"]
            subprocess.run(cmd, cwd=wr.ROOT, check=True, capture_output=True)
            for code in self.expected:
                actual = pd.read_csv(Path(tmp)/wr.prediction_name(code), encoding="utf-8-sig")
                self.assertEqual(actual.columns.tolist(), wr.BASE_COLUMNS+wr.RANK_COLUMNS)
                self.assertAlmostEqual(actual["1着確率"].sum(), 1)
                self.assertAlmostEqual(actual["2着以内確率"].sum(), 2)
                self.assertAlmostEqual(actual["3着以内確率"].sum(), 3)
                self.assertTrue((actual["1着確率"] <= actual["2着以内確率"]+1e-12).all())
                self.assertTrue((actual["2着以内確率"] <= actual["3着以内確率"]+1e-12).all())

    def test_cli_defaults_to_diverse_rank(self):
        import diverse_rank
        with patch("sys.argv", ["predict_model.py", "--predict-only"]), patch.object(diverse_rank, "run_cli") as run:
            predict_model.main()
        self.assertEqual(run.call_args.args[0].model, "diverse_rank")
        self.assertEqual(run.call_args.args[0].train_through, 2026)

    def test_invalid_version_pointer_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            core.dump(Path(tmp)/"current.json", {"directory": "../outside"})
            with self.assertRaises(ValueError):
                wr.WinnerRank(tmp)

    def test_excluded_predictions_are_preserved_outside_active_csvs(self):
        code = next(iter(self.expected))
        frame, odds = self.inputs(code)
        with tempfile.TemporaryDirectory() as tmp:
            path = wr.write_prediction(self.model.predict_frame(frame, odds["tanpuku"]), tmp)
            original = path.read_bytes()
            archive = wr.archive_excluded_prediction(code, tmp)
            self.assertFalse(path.exists())
            self.assertEqual((archive/path.name).read_bytes(), original)
            self.assertFalse(wr.metadata_path(code, tmp).exists())

    def test_scheduler_repredicts_with_live_quotes_and_keeps_idempotency(self):
        with tempfile.TemporaryDirectory() as tmp:
            race = schedule_bets.Race("202606040601", "test", datetime(2026, 9, 20, 10, tzinfo=schedule_bets.JST))
            model = Mock()
            model.sha256, model.exponents = "checked-model", [.84, .70]
            model.predict_live.return_value = pd.DataFrame([
                {"馬番": i, "馬名": str(i), "枠番": i, "1着確率": p, "2着以内確率": .7, "3着以内確率": .9}
                for i, p in ((1, .5), (2, .3), (3, .2))])
            odds = {"tanpuku": pd.DataFrame({"馬番": [1, 2, 3], "単勝オッズ": [2., 3., 6.]})}
            now = lambda: race.start-timedelta(seconds=85)
            with patch.object(schedule_bets, "fetch_live_race_odds", return_value=odds) as fetch, \
                    patch.object(schedule_bets, "load_race_horses") as legacy, \
                    patch.object(schedule_bets, "send_discord"), \
                    patch.object(schedule_bets, "suggest_for_race", return_value=[]) as suggest:
                schedule_bets.process_race(race, "unused", Path(tmp), now, winner_model=model)
                schedule_bets.process_race(race, "unused", Path(tmp), now, winner_model=model)
            legacy.assert_not_called()
            fetch.assert_called_once()
            model.predict_live.assert_called_once_with(race.race_id, odds, Path(tmp))
            self.assertEqual(suggest.call_args.kwargs["stage_exponents"], model.exponents)
            state = core.read_json(Path(tmp)/"suggestions"/"discord_state"/(race.race_id+".json"))
            self.assertEqual(state["model_sha256"], "checked-model")
            self.assertTrue(state["done"])
            for key in ("odds_seconds", "prediction_seconds", "suggestion_seconds", "pre_vote_seconds"):
                self.assertGreaterEqual(state["timings"][key], 0)

    def test_benchmark_is_isolated_and_cannot_purchase(self):
        code = next(iter(self.expected))
        info = core.base.decode_url_code(code)
        path = next((self.fixture/"odds").glob(
            f"odds_*_{info['競馬場名']}{info['回']}回{info['日']}日_{info['レース番号']}R_tanpuku.csv"))
        date = path.name.split("_")[1]
        with tempfile.TemporaryDirectory() as tmp, patch.object(wr, "ROOT", self.fixture):
            report = latency.benchmark([code], date, 1, 1, Path(tmp), saved_only=True)
            self.assertEqual(report["successful_trials"], 1)
            self.assertEqual(report["purchases"], 0)
            self.assertFalse(report["ipat_vote_measured"])
            self.assertEqual(report["authenticated_ipat_requests"], 0)

    def test_ipat_http_timing_never_records_payloads(self):
        session = ipat_auto_bet.IpatSession()
        session.http = Mock()
        session.http.post.return_value.text = "test response"
        text = session._post_text(ipat_auto_bet.IPAT_BASE+"pw_741_i.cgi", {"p": "do-not-log"})
        self.assertEqual(text, "test response")
        self.assertEqual(set(session.request_timings[0]), {"method", "endpoint", "seconds"})
        self.assertNotIn("do-not-log", json.dumps(session.request_timings))

    def test_vote_timing_records_only_requests_from_this_purchase(self):
        with tempfile.TemporaryDirectory() as tmp:
            race = schedule_bets.Race("202606040601", "test", datetime(2026, 9, 20, 10, tzinfo=schedule_bets.JST))
            session = Mock()
            session.request_timings = [{"endpoint": "index.cgi", "seconds": .3}]
            def fake_buy(*args, **kwargs):
                session.request_timings.extend([{"endpoint": "pw_741_i.cgi", "seconds": .1},
                                                {"endpoint": "pw_742_i.cgi", "seconds": .2}])
                return 1
            state = {"bets": [{"式別": "馬連", "買い目": "1-2"}]}
            with patch.object(schedule_bets, "buy_race_bets", side_effect=fake_buy):
                schedule_bets.auto_bet_race(race, state, Path(tmp)/"state.json", session=session)
            self.assertEqual([r["endpoint"] for r in state["timings"]["ipat_requests"]],
                             ["pw_741_i.cgi", "pw_742_i.cgi"])
            self.assertAlmostEqual(state["timings"]["ipat_http_seconds"], .3)
            self.assertGreaterEqual(state["timings"]["vote_seconds"], 0)

    def test_live_fetch_includes_published_frame_odds(self):
        def link(cname):
            return f'<a onclick="doAction(\'/JRADB/accessO.html\', \'{cname}\')">odds</a>'
        meeting = "pw15orl00062026040620260920/00"
        cnames = {key: f"pw{code}ouS306202604060120260920Z/00" for code, key in
                  (("151", "tanpuku"), ("153", "wakuren"), ("154", "umaren"),
                   ("155", "wide"), ("156", "umatan"), ("157", "fuku3"))}
        client = Mock()
        client.fetch.side_effect = [BeautifulSoup(link(meeting), "html.parser"),
                                    BeautifulSoup("".join(link(c) for c in cnames.values()), "html.parser")]+[
                                        BeautifulSoup("", "html.parser") for _ in range(6)]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(fetch_odds, "JraOddsClient", return_value=client), \
                patch.object(fetch_odds, "parse_tanpuku", return_value={1: {"馬番": 1, "馬名": "a"}}), \
                patch.object(fetch_odds, "parse_pair_tables", return_value=[(1, 2, "3.0")]) as pairs, \
                patch.object(fetch_odds, "parse_fuku3", return_value=[(1, 2, 3, "4.0")]):
            result = fetch_odds.fetch_live_race_odds("202606040601", "20260920", tmp)
        self.assertIn("wakuren", result)
        self.assertIn("waku", [call.args[1] for call in pairs.call_args_list])


if __name__ == "__main__":
    unittest.main()
