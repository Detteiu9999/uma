"""Measure the real pre-vote pipeline with public odds; never log in or buy.

Model loading is measured separately: schedule_bets loads it before race time.
Each replay uses isolated copies of today's CSVs, including the complete
prediction directory so aggregate-CSV rewrite costs are represented.
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path
import shutil
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

import fetch_odds
import schedule_bets as scheduler
import winner_rank as wr
import winner_rank_core as core


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"samples": len(a), "min_seconds": float(a.min()), "median_seconds": float(np.median(a)),
            "p95_seconds": float(np.quantile(a, .95)), "max_seconds": float(a.max())} if len(a) else {}


def merge_reports(directories, output_dir):
    reports = [core.read_json(path/"report.json") for path in directories]
    if len({r["model_sha256"] for r in reports}) != 1 or any(r["saved_only"] for r in reports):
        raise ValueError("同じモデルで公開オッズを取得した計測だけを統合できます")
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = pd.concat([pd.read_csv(path/"pipeline_trials.csv", dtype={"race_code": str})
                        for path in directories], ignore_index=True)
    pure = pd.concat([pd.read_csv(path/"pure_prediction.csv", dtype={"race_code": str})
                      for path in directories], ignore_index=True)
    trials.to_csv(output_dir/"pipeline_trials.csv", index=False, encoding="utf-8-sig")
    pure.to_csv(output_dir/"pure_prediction.csv", index=False, encoding="utf-8-sig")
    good = trials[trials.success]
    report = {**reports[0], "source_reports": [str(p) for p in directories],
              "race_codes": list(dict.fromkeys(trials.race_code)), "successful_trials": len(good),
              "failed_trials": len(trials)-len(good), "combined_at_jst": datetime.now(wr.JST).isoformat(),
              "pure_prediction": stats(pure.seconds),
              "pipeline_stages": {key: stats(good[key]) for key in
                                  ("odds_seconds", "prediction_seconds", "suggestion_seconds", "pre_vote_seconds", "full_seconds")},
              "minimum_ipat_budget_after_1s_polling": float(good.ipat_budget_from_25_seconds.min()),
              "trials_with_bet_candidates": int((good.bet_points > 0).sum())}
    core.dump(output_dir/"report.json", report)
    print(report)
    return report


def choose_codes():
    options = []
    for path in (wr.ROOT/"CSV_predict").glob("horse_racing_data_*.csv"):
        code = wr.race_code(path.stem.rsplit("_", 1)[-1])
        frame = wr.read_entries(path, code)
        if int(code[-2:]) >= 10 and core.base.norm_track(frame["芝orダート"].iloc[0]) != "障害":
            options.append((len(frame), code))
    options.sort()
    if not options:
        raise ValueError("計測対象の平地出馬表がありません")
    return list(dict.fromkeys(options[i][1] for i in (0, len(options)//2, -1)))


def benchmark(codes, date, repeats, pure_repeats, output_dir, saved_only=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = wr.WinnerRank()
    load_seconds = time.perf_counter()-started
    pure, records, requests = [], [], []
    for code in codes:
        frame = wr.read_entries(wr.entry_path(code, wr.ROOT/"CSV_predict"), code)
        quote = wr.resolve_quotes(frame, wr.ROOT/"odds", date=date, no_fetch=True)
        for trial in range(pure_repeats):
            started = time.perf_counter()
            result = model.predict_frame(frame, quote)
            pure.append({"race_code": code, "trial": trial+1, "horses": len(result),
                         "seconds": time.perf_counter()-started})
        for trial in range(repeats):
            with tempfile.TemporaryDirectory(prefix="latency_", dir=output_dir) as temp:
                base_dir = Path(temp)
                for folder in ("CSV_predict", "predictions"):
                    (base_dir/folder).mkdir()
                shutil.copy2(wr.entry_path(code, wr.ROOT/"CSV_predict"), base_dir/"CSV_predict"/f"horse_racing_data_{code}.csv")
                for path in (wr.ROOT/"predictions").glob("*.csv"):
                    shutil.copy2(path, base_dir/"predictions"/path.name)
                actual_fetch = fetch_odds.JraOddsClient.fetch
                call_records = []
                def traced_fetch(client, cname, url=fetch_odds.JRA_ACCESS_URL):
                    start = time.perf_counter()
                    try:
                        return actual_fetch(client, cname, url)
                    finally:
                        call_records.append({"race_code": code, "trial": trial+1,
                                             "page": (fetch_odds.parse_cname_body(cname) or {}).get("bet_code", "navigation"),
                                             "seconds_including_wait_and_parse": time.perf_counter()-start})
                if saved_only:
                    info = core.base.decode_url_code(code)
                    pattern = f"odds_{date}_{info['競馬場名']}{info['回']}回{info['日']}日_{info['レース番号']}R_*.csv"
                    saved = {p.stem.rsplit("_", 1)[-1]: pd.read_csv(p) for p in (wr.ROOT/"odds").glob(pattern)}
                # A synthetic start controls only the scheduler's due checks.
                # All durations use the real monotonic performance clock.
                start_time = datetime.strptime(date, "%Y%m%d").replace(tzinfo=wr.JST, hour=12)
                race = scheduler.Race("20"+code, "latency benchmark", start_time)
                now = lambda: race.start-timedelta(seconds=scheduler.NOTIFY_BEFORE_SECONDS)
                with patch.object(fetch_odds.JraOddsClient, "fetch", traced_fetch), \
                        patch.object(scheduler, "send_discord", return_value=None), \
                        patch.object(scheduler, "buy_race_bets", side_effect=AssertionError("Benchmark cannot purchase")), \
                        patch.object(scheduler, "IpatSession", side_effect=AssertionError("Benchmark cannot authenticate")):
                    start = time.perf_counter()
                    if saved_only:
                        with patch.object(scheduler, "fetch_live_race_odds", return_value=saved):
                            scheduler.process_race(race, "unused", base_dir, now, auto_bet=False, winner_model=model)
                    else:
                        scheduler.process_race(race, "unused", base_dir, now, auto_bet=False, winner_model=model)
                    elapsed = time.perf_counter()-start
                state = core.read_json(base_dir/"suggestions"/"discord_state"/(race.race_id+".json"))
                timings = state.get("timings", {})
                success = "prediction_seconds" in timings and "suggestion_seconds" in timings
                record = {"race_code": code, "trial": trial+1, "success": success,
                          "entry_horses": len(frame), "bet_points": len(state.get("bets", [])),
                          "full_seconds": elapsed, "http_requests": len(call_records), **timings}
                if success:
                    # One second is reserved for the scheduler's polling jitter.
                    record["ipat_budget_from_25_seconds"] = 25.-1.-timings["pre_vote_seconds"]
                else:
                    record["failure_message"] = " ".join(state.get("messages", []))
                records.append(record)
                requests.extend(call_records)
    pd.DataFrame(pure).to_csv(output_dir/"pure_prediction.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(records).to_csv(output_dir/"pipeline_trials.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(requests).to_csv(output_dir/"public_http_requests.csv", index=False, encoding="utf-8-sig")
    successful = [r for r in records if r["success"]]
    report = {"measured_at_jst": datetime.now(wr.JST).isoformat(), "date": date,
              "model_directory": str(model.directory), "model_sha256": model.sha256,
              "training_max_year": model.meta["training_max_year"],
              "coefficients": model.meta["coefficients"], "model_load_seconds": load_seconds,
              "race_codes": codes, "repeats_per_race": repeats, "saved_only": saved_only,
              "successful_trials": len(successful), "failed_trials": len(records)-len(successful),
              "pure_prediction": stats([r["seconds"] for r in pure]),
              "pipeline_stages": {key: stats([r[key] for r in successful]) for key in
                                  ("odds_seconds", "prediction_seconds", "suggestion_seconds", "pre_vote_seconds", "full_seconds")},
              "minimum_ipat_budget_after_1s_polling": min((r["ipat_budget_from_25_seconds"] for r in successful), default=None),
              "deadline_assumption": "IPAT closes 60 seconds before scheduled start; process begins 85 seconds before start",
              "ipat_vote_measured": False, "authenticated_ipat_requests": 0, "purchases": 0,
              "ipat_request_count_when_logged_in": 2, "ipat_request_count_when_stale": 5,
              "jra_request_timeout_seconds": fetch_odds.REQUEST_TIMEOUT_SECONDS,
              "ipat_request_timeout_seconds": 30,
              "limitations": ["IPAT confirmation/commit network latency is not measured",
                              "relogin, shared-session lock waits and network tails can consume the remaining budget",
                              "small sample timing outside the exact closing-time peak is not a deadline guarantee",
                              "Discord is excluded: production purchases before sending Discord messages"]}
    core.dump(output_dir/"report.json", report)
    print(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--race-code", action="append", help="10桁コード。複数指定可能")
    parser.add_argument("--date", default=datetime.now(wr.JST).strftime("%Y%m%d"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pure-repeats", type=int, default=10)
    parser.add_argument("--saved-only", action="store_true", help="公開オッズ通信を省くオフライン確認")
    parser.add_argument("--combine", nargs="+", type=Path, help="同一モデルの計測結果フォルダを統合する")
    parser.add_argument("--output-dir", type=Path, default=wr.ROOT/"reports"/("prediction_latency_"+datetime.now(wr.JST).strftime("%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    if args.combine:
        merge_reports(args.combine, args.output_dir)
        return
    if args.repeats < 1 or args.pure_repeats < 1:
        parser.error("計測回数は1以上を指定してください")
    datetime.strptime(args.date, "%Y%m%d")
    benchmark([wr.race_code(c) for c in args.race_code] if args.race_code else choose_codes(),
              args.date, args.repeats, args.pure_repeats, args.output_dir, args.saved_only)


if __name__ == "__main__":
    main()
