"""Leakage-controlled feature and calibration primitives for winner_rank."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import xgboost as xgb

import predict_model as base

ROOT = Path(__file__).resolve().parent
BASE_INPUTS = {"URLコード", "年", "競馬場", "回", "日", "レース", "芝orダート",
               "距離", "回り", "馬場", "枠番", "馬番", "馬名", "性別", "年齢",
               "斤量", "騎手", "調教師"}


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def race_layout(groups):
    groups = np.asarray(groups).astype(str)
    starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1])+1]
    sizes = np.diff(np.r_[starts, len(groups)])
    if len(np.unique(groups)) != len(starts):
        raise ValueError("Race rows must be contiguous")
    return starts, sizes


def race_softmax(scores, starts, sizes):
    scores = np.asarray(scores, dtype=float)
    z = scores-np.repeat(np.maximum.reduceat(scores, starts), sizes)
    e = np.exp(z)
    return e/np.repeat(np.add.reduceat(e, starts), sizes)


def market_probabilities(odds, groups):
    odds = np.asarray(odds, dtype=float)
    if not np.isfinite(odds).all() or (odds < 1).any():
        raise ValueError("全出走馬の有効な単勝オッズが必要です")
    starts, sizes = race_layout(groups)
    return race_softmax(-np.log(odds), starts, sizes)


BODY_WEIGHT_COLUMNS = ("馬体重", "体重増減")


def normalize_body_weight(frame):
    """学習と予測で同じ規則にそろえる: 前走の馬体重が読めない馬（初出走など）の体重増減は欠損にする。"""
    if "前走の馬体重" not in frame or "体重増減" not in frame:
        return frame
    frame = frame.copy()
    no_previous = frame["前走の馬体重"].map(base.parse_num).isna().to_numpy()
    frame["体重増減"] = frame["体重増減"].where(~no_previous, "")
    return frame


def features(frame, odds, body_weight=False):
    # Current results and career snapshots never enter build_features. This is
    # the exact winner_rank research feature recipe. The current-race body
    # weight (announced about 65-70 minutes before the start, before betting)
    # enters only with body_weight=True; callers must then supply the announced
    # value, never a post-race one.
    if body_weight:
        frame = normalize_body_weight(frame)
    allowed = set(BASE_INPUTS) | (set(BODY_WEIGHT_COLUMNS) if body_weight else set())
    safe_cols = [c for c in frame if c in allowed or c.startswith(
        tuple(p+"の" for p in base.PAST_PREFIXES)) or c in {
            p+"からの日数" for p in base.PAST_PREFIXES}]
    safe = frame[safe_cols].copy()
    x = base.drop_career_features(base.build_features(safe))
    x = base.drop_pace_features(x)
    if not body_weight:
        x = x.drop(columns=list(BODY_WEIGHT_COLUMNS), errors="ignore")
    for c in ("騎手", "調教師", "芝orダート"):
        x[c+base.CAT_SUFFIX] = safe[c].map(base.norm_str)
    groups = safe["URLコード"].astype(str)
    market = market_probabilities(odds, groups)
    x["市場_log確率"] = np.log(market)
    x["市場_人気"] = pd.Series(odds, index=x.index).groupby(groups).rank(method="min")
    x["市場_本命確率"] = pd.Series(market, index=x.index).groupby(groups).transform("max")
    x["市場_過去人気差"] = x["前走_人気"]-x["市場_人気"]
    x["市場_上位差"] = x["市場_本命確率"]-market
    for c in x:
        if not c.endswith(base.CAT_SUFFIX):
            x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
    return x, market


def source_signature(files):
    h = hashlib.sha256(Path(__file__).read_bytes())
    h.update((ROOT/"predict_model.py").read_bytes())
    for p in files:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def load_year(directory, year, cache_dir):
    files = sorted(Path(directory).glob(f"horse_racing_data_{year % 100:02d}*.csv"))
    if not files:
        raise ValueError(f"{year}年の学習CSVがありません: {directory}")
    signature = source_signature(files)
    cache_dir = Path(cache_dir)
    cache = cache_dir/f"data_{year}.pkl"
    key = cache.with_suffix(".sha256")
    if cache.exists() and key.exists() and key.read_text() == signature:
        return pd.read_pickle(cache)
    frames, excluded = [], Counter()
    for path in files:
        r = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        code = path.stem.rsplit("_", 1)[-1]
        if (r.empty or not re.fullmatch(r"[0-9]{10}", code) or int(code[:2])+2000 != year
                or "URLコード" not in r or not r["URLコード"].eq(code).all()):
            raise ValueError(f"学習CSVのレース識別情報が不正です: {path}")
        if base.norm_track(r["芝orダート"].iloc[0]) == "障害":
            excluded["obstacle"] += 1
            continue
        nums = pd.to_numeric(r["馬番"], errors="coerce")
        finishes = r["着順"].str.extract(r"^\s*(\d+)着", expand=False).astype(float)
        odds = r["単勝オッズ"].str.extract(r"^\s*(\d+(?:\.\d+)?)", expand=False).astype(float)
        active = ~r["着順"].fillna("").str.contains("取消|除外")
        r, nums, finishes, odds = [v.loc[active].copy() for v in (r, nums, finishes, odds)]
        known = finishes.notna() | r["着順"].fillna("").str.contains("中止|失格")
        if (len(r) < 3 or not known.all() or nums.isna().any() or nums.duplicated().any()
                or not nums.between(1, 18).all() or not (nums == np.floor(nums)).all()
                or odds.isna().any() or not np.isfinite(odds).all() or (odds < 1).any()
                or (finishes == 1).sum() != 1):
            excluded["incomplete_or_ambiguous"] += 1
            continue
        r["_finish"], r["_odds"] = finishes.fillna(99), odds
        frames.append(r)
    if not frames:
        raise ValueError(f"{year}年の有効な学習レースがありません")
    raw = pd.concat(frames, ignore_index=True).sort_values(
        ["URLコード", "馬番"], kind="stable").reset_index(drop=True)
    x, market = features(raw, raw["_odds"].to_numpy(float))
    info = raw[["URLコード", "馬番", "馬名", "_finish", "_odds"]].copy()
    info["year"], info["market"] = year, market
    info["win"] = (info["_finish"] == 1).astype(float)
    result = (x, info, dict(excluded))
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(result, cache)
    key.write_text(signature)
    print(f"{year}: {info['URLコード'].nunique()} races, {len(info)} runners", flush=True)
    return result


def prepare_year_cache(job):
    directory, year, cache_dir = job
    load_year(directory, year, cache_dir)
    return str(Path(cache_dir)/f"data_{year}.pkl")


def matrix(x, info):
    d = xgb.DMatrix(x, label=info["win"], base_margin=np.log(info["market"]),
                    enable_categorical=True, nthread=8)
    starts, sizes = race_layout(info["URLコード"])
    d.set_group(sizes)
    return d


def calibrated(market, residual, groups, coefficients):
    starts, sizes = race_layout(groups)
    return race_softmax(coefficients[0]*np.log(market)+coefficients[1]*residual, starts, sizes)


def accuracy(info, p):
    starts, sizes = race_layout(info["URLコード"])
    top = np.array([s+np.argmax(p[s:s+n]) for s, n in zip(starts, sizes)])
    return {"races": len(starts), "wins": int(info["win"].to_numpy()[top].sum()),
            "win_hit_pct": float(info["win"].to_numpy()[top].mean()*100),
            "winner_nll": float(-np.log(np.clip(p[info.win.to_numpy() == 1], 1e-15, 1)).mean())}


def calibration_for_accuracy(info, residual):
    candidates = []
    for ratio in (0., .25, .5, 1., 1.5, 2., 3., 4., 6.):
        def loss(scale):
            p = calibrated(info.market.to_numpy(), residual, info["URLコード"], [scale, scale*ratio])
            return float(-np.log(np.clip(p[info.win.to_numpy() == 1], 1e-15, 1)).mean())
        optimum = minimize_scalar(loss, bounds=(.6, 1.6), method="bounded")
        if not optimum.success:
            raise ValueError("確率較正に失敗しました")
        coefficients = [float(optimum.x), float(optimum.x*ratio)]
        p = calibrated(info.market.to_numpy(), residual, info["URLコード"], coefficients)
        candidates.append({"ratio": ratio, "coefficients": coefficients, **accuracy(info, p)})
    chosen = min(candidates, key=lambda c: (-c["wins"], c["winner_nll"]))
    return chosen["coefficients"], candidates


def stage_calibration(info, probabilities):
    records = {2: [], 3: []}
    work = info.copy()
    work["p"] = probabilities
    for _, r in work.groupby("URLコード", sort=False):
        fin, logp = r["_finish"].to_numpy(), np.log(r["p"].to_numpy())
        for stage in (2, 3):
            if all(np.count_nonzero(fin == k) == 1 for k in range(1, stage+1)):
                records[stage].append((logp[fin >= stage], float(logp[fin == stage][0])))
    exponents = []
    for stage in (2, 3):
        def loss(exponent):
            total = 0.
            for logp, winner in records[stage]:
                v = exponent*logp
                total += np.log(np.exp(v-v.max()).sum())+v.max()-exponent*winner
            return total/len(records[stage])
        result = minimize_scalar(loss, bounds=(.3, 1.5), method="bounded")
        if not result.success:
            raise ValueError("着順分布の較正に失敗しました")
        exponents.append(float(result.x))
    return exponents
