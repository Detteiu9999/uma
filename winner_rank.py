"""Production winner_rank training, compatible prediction CSVs and live inference."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import re
import threading
import uuid

import numpy as np
import pandas as pd
import xgboost as xgb

import winner_rank_core as core
from race_distribution import RaceDistribution

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT/"models"/"winner_rank"
JST = timezone(timedelta(hours=9))
BASE_COLUMNS = ["開催日", "競馬場", "レース番号", "URLコード", "枠番", "馬番", "馬名", "騎手",
                "スコア", "1着確率", "2着以内確率", "3着以内確率"]
RANK_COLUMNS = ["1着_順位", "2着以内_順位", "3着以内_順位"]
QUOTE_COLUMNS = ["単勝オッズ", "複勝オッズ下限", "複勝オッズ上限", "オッズ取得時刻"]
_WRITE_LOCK = threading.RLock()


def race_code(value):
    from fetch_odds import normalize_race_id
    return normalize_race_id(str(value))[-10:]


def read_entries(path, expected=None):
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    if frame.empty or "URLコード" not in frame:
        raise ValueError(f"出馬表のURLコードがありません: {path}")
    codes = frame["URLコード"].map(race_code)
    if codes.nunique() != 1 or (expected is not None and not codes.eq(expected).all()):
        raise ValueError(f"出馬表のレース識別情報が一致しません: {path}")
    frame["URLコード"] = codes
    return frame.reset_index(drop=True)


def entry_path(code, directory):
    paths = [Path(directory)/f"horse_racing_data_{c}.csv" for c in (code, "20"+code)]
    found = [p for p in paths if p.exists()]
    if len(found) != 1:
        raise ValueError(f"出馬表CSVがないか重複しています: {code} ({directory})")
    return found[0]


def align_quotes(frame, quotes):
    if quotes is None or not {"馬番", "単勝オッズ"} <= set(quotes):
        raise ValueError("単勝オッズがありません（未公開の場合は公開後に再実行してください）")
    frame = frame.copy().reset_index(drop=True)
    q = quotes.copy()
    nums = pd.to_numeric(frame["馬番"], errors="raise")
    qnums = pd.to_numeric(q["馬番"], errors="raise")
    if (nums.duplicated().any() or qnums.duplicated().any() or not nums.between(1, 18).all()
            or not (nums == np.floor(nums)).all() or not (qnums == np.floor(qnums)).all()):
        raise ValueError("馬番が不正または重複しています")
    frame["馬番"], q["馬番"] = nums.astype(int), qnums.astype(int)
    if set(q["馬番"])-set(frame["馬番"]):
        raise ValueError("出馬表とオッズの馬番が一致しません。出馬表を更新してください")
    explicit = pd.Series(False, index=frame.index)
    for c in ("着順", "出走状態", "状態", "馬名", "騎手"):
        if c in frame:
            explicit |= frame[c].fillna("").astype(str).str.contains("取消|除外")
    q = q.set_index("馬番").reindex(frame["馬番"])
    texts = q["単勝オッズ"].fillna("").astype(str)
    withdrawn = texts.str.contains("取消|除外").to_numpy() | explicit.to_numpy()
    active = ~withdrawn
    values = pd.to_numeric(texts.str.extract(r"^\s*(\d+(?:\.\d+)?)", expand=False), errors="coerce").to_numpy()
    if (not np.isfinite(values[active]).all() or (values[active] < 1).any()):
        raise ValueError("全出走馬の有効な単勝オッズが必要です。取消の明示がない欠落は除外できません")
    if active.sum() < 3:
        raise ValueError("winner_rankは出走3頭以上のレースが対象です")
    return frame.loc[active].reset_index(drop=True), values[active]


def prediction_name(code):
    info = core.base.decode_url_code(code)
    return f"pred_{info['年']}_第{info['回']}回{info['競馬場名']}{info['日']}日目_{info['レース番号']}R.csv"


def metadata_path(code, output_dir):
    return Path(output_dir)/".model_metadata"/f"{code}.json"


def _atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        frame.to_csv(temp, index=False, encoding="utf-8-sig")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        core.dump(temp, value)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def prediction_metadata(frame, output_dir):
    if "URLコード" not in frame or frame.empty:
        return None
    codes = frame["URLコード"].map(race_code)
    if codes.nunique() != 1:
        raise ValueError("予想CSVに複数のレースがあります")
    path = metadata_path(codes.iloc[0], output_dir)
    if not path.exists():
        return None
    meta = core.read_json(path)
    actual = frame.set_index(pd.to_numeric(frame["馬番"]).astype(int))
    expected = meta["probabilities"]
    if set(map(int, expected)) != set(actual.index):
        raise ValueError("予想CSVとwinner_rank補助情報の馬番が一致しません。予想を再実行してください")
    for num, probabilities in expected.items():
        values = actual.loc[int(num), ["1着確率", "2着以内確率", "3着以内確率"]].to_numpy(float)
        if not np.allclose(values, probabilities, rtol=1e-10, atol=1e-12):
            raise ValueError("予想CSVとwinner_rank補助情報が一致しません。予想を再実行してください")
    return meta


def remove_prediction_metadata(code, output_dir):
    path = metadata_path(code, output_dir)
    if path.exists():
        path.unlink()


def archive_excluded_prediction(code, output_dir):
    """Keep unsupported-race files as archives, outside the active CSV glob."""
    output_dir = Path(output_dir)
    path = output_dir/prediction_name(code)
    if not path.exists():
        return None
    folder = output_dir/".excluded"/(datetime.now(JST).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    with _WRITE_LOCK:
        os.replace(path, folder/path.name)
        sidecar = metadata_path(code, output_dir)
        if sidecar.exists():
            os.replace(sidecar, folder/sidecar.name)
    return folder


class WinnerRank:
    def __init__(self, model_dir=MODEL_DIR, resolve_current=True):
        self.root_directory = Path(model_dir).resolve()
        pointer = self.root_directory/"current.json"
        self.directory = self.root_directory
        if resolve_current and pointer.exists():
            self.directory = (self.root_directory/core.read_json(pointer)["directory"]).resolve()
            if self.root_directory not in self.directory.parents:
                raise ValueError("モデルのcurrent.jsonがモデルフォルダ外を指しています")
        self.meta = core.read_json(self.directory/"meta.json")
        self.policy = core.read_json(self.directory/"combination_policy.json")
        self.sha256 = hashlib.sha256((self.directory/"winner.ubj").read_bytes()).hexdigest()
        if (self.meta.get("method") != "winner_rank" or self.meta["model_sha256"] != self.sha256
                or self.policy["model_sha256"] != self.sha256):
            raise ValueError("winner_rankのモデル・特徴量・較正情報の組み合わせが不正です")
        self.exponents = self.policy["exponents"]
        if (len(self.exponents) != 2 or not np.isfinite(self.exponents).all()
                or min(self.exponents) <= 0):
            raise ValueError("着順分布の較正情報が不正です")
        self.booster = xgb.Booster()
        self.booster.load_model(self.directory/"winner.ubj")
        self.booster.set_param({"device": "cpu", "nthread": 4})

    def predict_frame(self, frame, quotes):
        frame, odds = align_quotes(frame, quotes)
        x, market = core.features(frame, odds)
        x = x.reindex(columns=self.meta["feature_cols"])
        x, _ = core.base.apply_category_maps(x, self.meta["cat_maps"])
        data = xgb.DMatrix(x, base_margin=np.log(market), enable_categorical=True, nthread=4)
        residual = self.booster.predict(data, output_margin=True)-np.log(market)
        a, b = self.meta["coefficients"]
        score = a*np.log(market)+b*residual
        probabilities = core.calibrated(market, residual, frame["URLコード"], [a, b])
        distribution = RaceDistribution(probabilities, self.exponents)
        code = str(frame["URLコード"].iloc[0])
        info = core.base.decode_url_code(code)
        result = pd.DataFrame({
            "開催日": f"{info['年']}年 第{info['回']}回{info['日']}日目", "競馬場": info["競馬場名"],
            "レース番号": f"{info['レース番号']}R", "URLコード": code,
            "枠番": frame.get("枠番", pd.Series(np.nan, index=frame.index)).apply(core.base.parse_num).astype("Int64"),
            "馬番": frame["馬番"].astype("Int64"), "馬名": frame["馬名"].astype(str),
            "騎手": frame.get("騎手", ""), "スコア": score,
            "1着確率": distribution.win, "2着以内確率": distribution.top2, "3着以内確率": distribution.top3})
        result.attrs["winner_rank"] = {
            "method": "winner_rank", "race_code": code, "model_root": str(self.root_directory),
            "model_sha256": self.sha256, "stage_exponents": self.exponents,
            "training_max_year": self.meta["training_max_year"],
            "win_odds": {str(int(n)): float(o) for n, o in zip(frame["馬番"], odds)},
            "probabilities": {str(int(n)): [float(p1), float(p2), float(p3)]
                              for n, p1, p2, p3 in zip(frame["馬番"], distribution.win, distribution.top2, distribution.top3)}}
        return result

    def predict_live(self, code, odds_for_race, base_dir=ROOT, save=True):
        code = race_code(code)
        frame = read_entries(entry_path(code, Path(base_dir)/"CSV_predict"), code)
        if core.base.norm_track(frame["芝orダート"].iloc[0]) == "障害":
            raise ValueError("障害レースはwinner_rankの対象外です")
        result = self.predict_frame(frame, odds_for_race.get("tanpuku"))
        if save:
            write_prediction(result, Path(base_dir)/"predictions", odds_for_race.get("tanpuku"))
        return result


def write_prediction(result, output_dir, quotes=None, aggregate=True):
    code = str(result["URLコード"].iloc[0])
    output_dir = Path(output_dir)
    target = output_dir/prediction_name(code)
    with _WRITE_LOCK:
        out = result[BASE_COLUMNS].copy()
        for p, rank in zip(("1着確率", "2着以内確率", "3着以内確率"), RANK_COLUMNS):
            out[rank] = out[p].rank(ascending=False, method="min").astype(int)
        out = out.sort_values(["1着確率", "馬番"], ascending=[False, True], kind="stable")
        # fetch_odds' existing optional columns retain their established schema.
        if target.exists() and quotes is not None:
            previous_cols = pd.read_csv(target, encoding="utf-8-sig", nrows=0).columns
            q = quotes.copy().set_index(pd.to_numeric(quotes["馬番"]).astype(int))
            for col in QUOTE_COLUMNS:
                if col in previous_cols:
                    if col == "オッズ取得時刻":
                        out[col] = quotes.attrs.get("fetched_at", "")
                    elif col in q:
                        out[col] = out["馬番"].map(q[col])
        _atomic_csv(target, out)
        _atomic_json(metadata_path(code, output_dir), result.attrs["winner_rank"])
        if aggregate:
            refresh_aggregate(output_dir)
    return target


def refresh_aggregate(output_dir):
    frames = [pd.read_csv(p, encoding="utf-8-sig", float_precision="round_trip").reindex(columns=BASE_COLUMNS)
              for p in sorted(Path(output_dir).glob("pred_*.csv"))]
    if frames:
        _atomic_csv(Path(output_dir)/"_all_predictions.csv", pd.concat(frames, ignore_index=True))


def refresh_for_suggestions(frame, odds_for_race, pred_dir, base_dir=ROOT):
    meta = prediction_metadata(frame, pred_dir)
    if meta is None:
        return frame, None
    code = meta["race_code"]
    if meta.get('method') == 'diverse_rank':
        from diverse_rank import DiverseRank
        model = DiverseRank(meta['model_root'])
        path = entry_path(code, Path(base_dir)/'CSV_predict')
        result = model.predict_frame(read_entries(path, code), odds_for_race, meta['race_date'])
        write_prediction(result, pred_dir, odds_for_race.get('tanpuku'))
        return result, model.exponents
    try:
        path = entry_path(code, Path(base_dir)/"CSV_predict")
    except ValueError:
        q = odds_for_race.get("tanpuku")
        if q is None:
            raise ValueError("winner_rankの単勝オッズがありません")
        saved = {int(n): o for n, o in meta["win_odds"].items()}
        current = q.set_index(pd.to_numeric(q["馬番"]).astype(int))["単勝オッズ"]
        if set(saved) != set(current.index) or any(not np.isclose(float(current.loc[n]), o) for n, o in saved.items()):
            raise ValueError("オッズ更新後の再予想にはCSV_predictの出馬表が必要です")
        return frame, meta["stage_exponents"]
    model = WinnerRank(meta["model_root"])
    result = model.predict_frame(read_entries(path, code), odds_for_race.get("tanpuku"))
    write_prediction(result, pred_dir, odds_for_race.get("tanpuku"))
    return result, model.exponents


def resolve_quotes(frame, odds_dir, date=None, no_fetch=False, refresh=False):
    code = str(frame["URLコード"].iloc[0])
    info = core.base.decode_url_code(code)
    pattern = f"odds_*_{info['競馬場名']}{info['回']}回{info['日']}日_{info['レース番号']}R_tanpuku.csv"
    paths = [p for p in Path(odds_dir).glob(pattern)
             if p.name.split("_")[1].startswith(str(info["年"]))
             and (date is None or p.name.split("_")[1] == date)]
    if not refresh:
        if len(paths) > 1:
            raise ValueError(f"オッズの日付が一意ではありません: {code}")
        if paths:
            quotes = pd.read_csv(paths[0], encoding="utf-8-sig")
            quotes.attrs["fetched_at"] = datetime.fromtimestamp(paths[0].stat().st_mtime, JST).strftime("%Y-%m-%d %H:%M:%S")
            return quotes
        if "単勝オッズ" in frame:
            q = frame[[c for c in ("馬番", "単勝オッズ", "複勝オッズ下限", "複勝オッズ上限") if c in frame]].copy()
            try:
                align_quotes(frame, q)
                if "オッズ取得時刻" in frame:
                    q.attrs["fetched_at"] = str(frame["オッズ取得時刻"].iloc[0])
                return q
            except ValueError:
                pass
    if no_fetch:
        raise ValueError(f"有効な保存単勝オッズがありません: {code}。fetch_odds.pyで取得してください")
    when = date
    if when is None and "開催年月日" in frame:
        value = str(frame["開催年月日"].iloc[0])
        when = value if re.fullmatch(r"[0-9]{8}", value) else None
    when = when or datetime.now(JST).strftime("%Y%m%d")
    from fetch_odds import fetch_live_race_odds
    print(f"  単勝市場オッズを取得: {code} ({when})", flush=True)
    return fetch_live_race_odds("20"+code, when, ROOT).get("tanpuku")


def train(model_dir=MODEL_DIR, start_year=2015, through_year=2026, rounds=1200, workers=4, device="auto"):
    if start_year > through_year-2 or not 2010 <= start_year <= through_year <= 2098:
        raise ValueError("モデル選択年と較正年を確保できる学習期間を指定してください")
    model_dir = Path(model_dir).resolve()
    cache = model_dir/"cache"
    jobs = [(str(ROOT/"CSV_past"), y, str(cache)) for y in range(start_year, through_year+1)]
    print(f"winner_rank学習: {start_year}〜{through_year}年（翌年以降は読み込みません）", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            paths = list(pool.map(core.prepare_year_cache, jobs))
        datasets = [pd.read_pickle(p) for p in paths]
    else:
        datasets = [core.load_year(*job) for job in jobs]
    x = pd.concat([d[0] for d in datasets], ignore_index=True)
    info = pd.concat([d[1] for d in datasets], ignore_index=True)
    selection_year = through_year-1
    fit, valid, calibration = info.year < selection_year, info.year == selection_year, info.year == through_year
    maps = core.base.fit_category_maps(x.loc[fit])
    x, _ = core.base.apply_category_maps(x, maps)
    dtr, dva = core.matrix(x.loc[fit], info.loc[fit]), core.matrix(x.loc[valid], info.loc[valid])
    device = core.base.detect_device() if device == "auto" else device
    params = dict(objective="rank:ndcg", disable_default_eval_metric=0, eval_metric="ndcg@1",
                  tree_method="hist", device=device, learning_rate=.035, min_child_weight=25,
                  reg_alpha=1., reg_lambda=20., subsample=.85, colsample_bytree=.75, max_bin=128,
                  max_cat_to_onehot=8, seed=42, nthread=8, base_score=0.,
                  lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=4)
    candidates, chosen = [], None
    for depth in (3, 5):
        trial = dict(params, max_depth=depth)
        model = xgb.train(trial, dtr, num_boost_round=rounds, evals=[(dva, "valid")],
                          early_stopping_rounds=100, verbose_eval=200)
        count = model.best_iteration+1
        residual = model.predict(dva, output_margin=True, iteration_range=(0, count))-np.log(info.loc[valid, "market"].to_numpy())
        coefficients, _ = core.calibration_for_accuracy(info.loc[valid], residual)
        p = core.calibrated(info.loc[valid, "market"].to_numpy(), residual, info.loc[valid, "URLコード"], coefficients)
        metric = core.accuracy(info.loc[valid], p)
        candidate = {"depth": depth, "rounds": count, "coefficients": coefficients, **metric}
        candidates.append(candidate)
        if chosen is None or (-candidate["wins"], candidate["winner_nll"]) < (-chosen["wins"], chosen["winner_nll"]):
            chosen = candidate
    params["max_depth"] = chosen["depth"]
    fit_all_but_cal = info.year < through_year
    precursor = xgb.train(params, core.matrix(x.loc[fit_all_but_cal], info.loc[fit_all_but_cal]),
                          num_boost_round=chosen["rounds"])
    dcal = core.matrix(x.loc[calibration], info.loc[calibration])
    residual = precursor.predict(dcal, output_margin=True)-np.log(info.loc[calibration, "market"].to_numpy())
    coefficients, calibration_trials = core.calibration_for_accuracy(info.loc[calibration], residual)
    p = core.calibrated(info.loc[calibration, "market"].to_numpy(), residual, info.loc[calibration, "URLコード"], coefficients)
    exponents = core.stage_calibration(info.loc[calibration], p)
    final = xgb.train(params, core.matrix(x, info), num_boost_round=chosen["rounds"])
    version = "versions/"+datetime.now(JST).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    folder = model_dir/version
    folder.mkdir(parents=True)
    final.save_model(folder/"winner.ubj")
    precursor.save_model(folder/f"through{through_year-1}.ubj")
    sha = hashlib.sha256((folder/"winner.ubj").read_bytes()).hexdigest()
    meta = {"version": 1, "model_family": "production", "method": "winner_rank",
            "training_min_year": start_year, "training_max_year": through_year,
            "selection_year": selection_year, "calibration_year": through_year,
            "feature_cols": list(x.columns), "cat_maps": maps, "params": params,
            "coefficients": coefficients, "rounds": chosen["rounds"], "model_sha256": sha}
    from suggest_bets import DISCORD_BET_RULES
    policy = {"model_sha256": sha, "exponents": exponents, "training_max_year": through_year,
              "calibration_year": through_year, "rules": {
                  k: [a, b, c if np.isfinite(c) else None] for k, (a, b, c) in DISCORD_BET_RULES.items()}}
    core.dump(folder/"meta.json", meta)
    core.dump(folder/"combination_policy.json", policy)
    report = {"candidates": candidates, "selected": chosen, "calibration_candidates": calibration_trials,
              "development_calibration_year": core.accuracy(info.loc[calibration], p),
              "rows_by_year": {str(y): int(n) for y, n in info.groupby("year").size().items()}, "source": "CSV_past",
              "training_max_year": through_year, "model_sha256": sha}
    core.dump(folder/"training_report.json", report)
    WinnerRank(folder)  # Validate the complete bundle before publishing it.
    _atomic_json(model_dir/"current.json", {"directory": version, "model_sha256": sha})
    print(f"学習完了: {folder} / depth={chosen['depth']} rounds={chosen['rounds']} 較正={coefficients}", flush=True)
    return WinnerRank(model_dir)


def run_cli(args):
    if args.tune or args.lgb or args.win_blend or args.pace:
        raise SystemExit("winner_rankは単独モデルです。旧オプションを使う場合は --model legacy を指定してください")
    model_dir = Path(args.model_dir) if args.model_dir else MODEL_DIR
    model = WinnerRank(model_dir) if args.predict_only else train(
        model_dir, args.min_year, args.train_through, args.rounds, args.workers, args.device)
    if args.train:
        return
    if args.refresh_odds and args.no_fetch_odds:
        raise SystemExit("--refresh-odds と --no-fetch-odds は同時指定できません")
    input_dir = Path(args.input_dir) if args.input_dir else ROOT/"CSV_predict"
    results, seen, excluded = [], set(), []
    for path in sorted(input_dir.glob("horse_racing_data_*.csv")):
        code = race_code(path.stem.rsplit("_", 1)[-1])
        if args.race_code and code != args.race_code:
            continue
        if code in seen:
            raise SystemExit(f"出馬表CSVが重複しています: {code}")
        seen.add(code)
        frame = read_entries(path, code)
        if core.base.norm_track(frame["芝orダート"].iloc[0]) == "障害":
            print(f"障害レースは対象外: {code}", flush=True)
            excluded.append(code)
            continue
        try:
            quotes = resolve_quotes(frame, args.odds_dir or ROOT/"odds", args.date,
                                    args.no_fetch_odds, args.refresh_odds)
            result = model.predict_frame(frame, quotes)
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"予想できません: {code}: {exc}") from exc
        results.append((result, quotes))
    if not results:
        raise SystemExit("予想対象の平地レースがありません")
    # Complete validation precedes writes, so a missing quote cannot leave a
    # half-updated batch of prediction CSVs.
    for result, quotes in results:
        target = write_prediction(result, args.output_dir, quotes, aggregate=False)
        print(f"予想保存: {target.name} ({len(result)}頭)", flush=True)
    for code in excluded:
        archive_excluded_prediction(code, args.output_dir)
    refresh_aggregate(args.output_dir)
    print(f"winner_rank完了: {len(results)}レース / {args.output_dir}", flush=True)


if __name__ == "__main__":
    core.base.main()
