"""Offline CSV/model parity check; optional public-odds prediction for today."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

import suggest_bets
import winner_rank as wr
import winner_rank_core as core


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predict-today", action="store_true", help="既存CSVを退避して今日の公開オッズで予想する。通知・購入はしない")
    args = ap.parse_args()
    model = wr.WinnerRank()
    reference = wr.WinnerRank(resolve_current=False)
    fixture = wr.MODEL_DIR/"deployment_check"
    expected = core.read_json(fixture/"expected.json")
    reference_dir = fixture/"reference_2025_model"
    reference_dir.mkdir(exist_ok=True)
    for name in ("winner.ubj", "meta.json", "combination_policy.json"):
        shutil.copy2(reference.directory/name, reference_dir/name)
    output = fixture/"actual_predictions"
    command = [sys.executable, "-X", "utf8", str(wr.ROOT/"predict_model.py"), "--predict-only",
               "--model-dir", str(reference_dir),
               "--input-dir", str(fixture/"CSV_predict"), "--odds-dir", str(fixture/"odds"),
               "--output-dir", str(output), "--no-fetch-odds"]
    subprocess.run(command, cwd=wr.ROOT, check=True)
    differences = []
    for code, saved in expected.items():
        actual = pd.read_csv(output/wr.prediction_name(code), encoding="utf-8-sig", float_precision="round_trip")
        assert actual.columns.tolist() == wr.BASE_COLUMNS+wr.RANK_COLUMNS
        ordered = actual.set_index("馬番").loc[saved["numbers"]]
        for col, key in (("1着確率", "p1"), ("2着以内確率", "p2"), ("3着以内確率", "p3")):
            delta = float(np.max(np.abs(ordered[col].to_numpy()-np.asarray(saved[key]))))
            differences.append(delta)
            assert delta < 1e-9, (code, col, delta)
        info = core.base.decode_url_code(code)
        pattern = f"odds_*_{info['競馬場名']}{info['回']}回{info['日']}日_{info['レース番号']}R_*.csv"
        odds = {p.stem.rsplit("_", 1)[-1]: pd.read_csv(p) for p in (fixture/"odds").glob(pattern)}
        rules = {k: tuple(float("inf") if v is None else v for v in values)
                 for k, values in reference.policy["rules"].items()}
        with patch.dict(suggest_bets.DISCORD_BET_RULES, rules, clear=True):
            bets = suggest_bets.suggest_for_race([suggest_bets.Horse(r) for r in ordered.to_dict("records")]
                                                if "馬番" in ordered else
                                                [suggest_bets.Horse(r) for r in ordered.reset_index().to_dict("records")],
                                                odds, 1., discord_only=True, stage_exponents=reference.exponents)
        # Order is irrelevant; CSV output is probability-sorted, source entries
        # were horse-number-sorted. All ticket values must still be identical.
        key = lambda b: (b["式別"], b["買い目"])
        assert sorted(bets, key=key) == sorted(saved["bets"], key=key), code
    aggregate = pd.read_csv(output/"_all_predictions.csv", encoding="utf-8-sig")
    assert aggregate.columns.tolist() == wr.BASE_COLUMNS
    assert len(aggregate) == sum(len(v["numbers"]) for v in expected.values())
    report = {"schema_version": 2, "model_directory": str(model.directory), "model_sha256": model.sha256,
              "matches_research_booster": model.sha256 == reference.sha256,
              "coefficient_difference": float(np.max(np.abs(np.array(model.meta["coefficients"])-reference.meta["coefficients"]))),
              "maximum_probability_difference": max(differences), "prediction_csv_columns": wr.BASE_COLUMNS+wr.RANK_COLUMNS,
              "aggregate_csv_columns": wr.BASE_COLUMNS, "checked_races": list(expected),
              "reference_2025_archive_check": True, "archived_bets_match": True,
              "archive_check_scope": "immutable 2025 research reference, not the newly refitted active model",
              "training_max_year": model.meta["training_max_year"]}
    if args.predict_today:
        deploy = core.read_json(wr.MODEL_DIR/"deployment_manifest.json")
        backup = Path(deploy["backup_directory"])/"data_before_first_winner_prediction"
        if not backup.exists():
            backup.mkdir()
            for directory in ("CSV_predict", "predictions", "odds"):
                (backup/directory).mkdir()
                for path in (wr.ROOT/directory).glob("*.csv"):
                    shutil.copy2(path, backup/directory/path.name)
        today = datetime.now(wr.JST).strftime("%Y%m%d")
        result = subprocess.run([sys.executable, "-X", "utf8", "predict_model.py", "--predict-only",
                                 "--refresh-odds", "--date", today], cwd=wr.ROOT)
        report["today_prediction_exit_code"] = result.returncode
        report["data_backup"] = str(backup)
        if result.returncode == 0:
            report["today_updated_races"] = len(list((wr.ROOT/"predictions"/".model_metadata").glob("*.json")))
    files = sorted((wr.ROOT/"predictions").glob("pred_*.csv"))
    if files and (wr.ROOT/"predictions"/".model_metadata").exists():
        total = 0
        for path in files:
            frame = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
            expected_columns = wr.BASE_COLUMNS+wr.RANK_COLUMNS+[c for c in wr.QUOTE_COLUMNS if c in frame]
            assert frame.columns.tolist() == expected_columns, path
            metadata = wr.prediction_metadata(frame, wr.ROOT/"predictions")
            assert metadata is not None and metadata["model_sha256"] == model.sha256, path
            for col, mass in (("1着確率", 1), ("2着以内確率", 2), ("3着以内確率", 3)):
                assert np.isclose(frame[col].sum(), mass), (path, col)
            total += len(frame)
        all_predictions = pd.read_csv(wr.ROOT/"predictions"/"_all_predictions.csv", encoding="utf-8-sig")
        assert all_predictions.columns.tolist() == wr.BASE_COLUMNS
        assert len(all_predictions) == total
        report["production_prediction_files"] = len(files)
        report["production_predicted_horses"] = total
        report["production_csv_compatibility_verified"] = True
    previous_path = wr.MODEL_DIR/"deployment_validation.json"
    if previous_path.exists():
        previous = core.read_json(previous_path)
        if previous.get("model_sha256") == model.sha256:
            report = {**previous, **report}
    core.dump(wr.MODEL_DIR/"deployment_validation.json", report)
    print(core.read_json(wr.MODEL_DIR/"deployment_validation.json"))


if __name__ == "__main__":
    main()
