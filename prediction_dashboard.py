"""predictions の予想確率と確定着順を照合する、購入成績とは別のビューアー。"""

import argparse
import csv
import json
import math
import re
import threading
import time
import webbrowser
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests
from bs4 import BeautifulSoup

from fetch_odds import PLACE_NAMES, normalize_race_id

BASE_DIR = Path(__file__).resolve().parent
JST = timezone(timedelta(hours=9))
METRICS = ("1着確率", "2着以内確率", "3着以内確率")
RESULT_URL = "https://race.netkeiba.com/race/result.html"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("CSVが空です")
    return rows


def integer(value):
    if not re.fullmatch(r"\d+", str(value).strip()):
        raise ValueError(f"整数ではありません: {value}")
    return int(value)


def prediction_id(row):
    meeting = re.fullmatch(r"(\d{4})年 第(\d+)回(\d+)日目", row.get("開催日", ""))
    race = re.fullmatch(r"(\d+)R", row.get("レース番号", ""))
    places = {name: code for code, name in PLACE_NAMES.items()}
    if not meeting or not race or row.get("競馬場") not in places:
        raise ValueError("開催年・競馬場・開催回・開催日番号・レース番号を取得できません")
    year, meeting_no, day = map(int, meeting.groups())
    race_id = normalize_race_id(f"{year:04d}{places[row['競馬場']]:02d}{meeting_no:02d}{day:02d}{int(race[1]):02d}")
    if "URLコード" in row and normalize_race_id(row["URLコード"]) != race_id:
        raise ValueError("URLコードと開催情報が一致しません")
    return race_id


def load_predictions(folder):
    races, rejected, warnings = {}, set(), []
    if not folder.is_dir():
        return [], [f"予想フォルダがありません: {folder}"]
    for path in sorted(folder.glob("pred_*.csv")):
        try:
            rows = csv_rows(path)
            race_id = prediction_id(rows[0])
            if race_id in races or race_id in rejected:
                races.pop(race_id, None)
                rejected.add(race_id)
                raise ValueError("同一レースの予想CSVが重複しています（該当レースを除外）")
            horses = []
            for row in rows:
                if prediction_id(row) != race_id:
                    raise ValueError("異なるレースの予想が混在しています")
                number = integer(row["馬番"])
                probabilities = [float(row[key]) for key in METRICS]
                if not 1 <= number <= 18 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
                    raise ValueError("馬番または予想確率が不正です")
                if any(a > b + 1e-6 for a, b in zip(probabilities, probabilities[1:])):
                    raise ValueError("1着・2着以内・3着以内の確率の大小関係が不正です")
                horses.append({"number": number, "name": row["馬名"], "probabilities": probabilities})
            if len({h["number"] for h in horses}) != len(horses):
                raise ValueError("馬番が重複しています")
            races[race_id] = {"id": race_id, "year": int(race_id[:4]), "place": rows[0]["競馬場"],
                              "number": int(race_id[-2:]), "file": path.name, "horses": horses}
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            warnings.append(f"{path.name}: {exc}")
    return list(races.values()), warnings


def finish_row(number, text):
    number = integer(number)
    if not 1 <= number <= 18:
        raise ValueError("結果の馬番が不正です")
    text = re.sub(r"\s+", "", str(text))
    match = re.fullmatch(r"(\d+)(?:着)?(?:[（(]?同着[）)]?)?", text)
    if match:
        rank = int(match[1])
        if not 1 <= rank <= 18:
            raise ValueError("着順が不正です")
        return {"number": number, "rank": rank, "status": "finished", "label": f"{rank}着"}
    status = {"取消": "scratched", "除外": "scratched", "中止": "dnf", "失格": "disqualified"}.get(text)
    if status is None:
        raise ValueError("着順が未確定、または未対応の表記です")
    return {"number": number, "rank": None, "status": status, "label": text}


def validate_finishes(horses):
    if not horses or len({h["number"] for h in horses}) != len(horses):
        raise ValueError("結果の馬番が重複、または結果が空です")
    ranks = sorted(h["rank"] for h in horses if h["rank"] is not None)
    if not ranks or ranks[0] != 1:
        raise ValueError("1着が確定していません")
    previous = None
    for index, rank in enumerate(ranks):
        if rank != previous and rank != index + 1:
            raise ValueError("着順が欠けています（不完全な結果）")
        previous = rank
    return horses


def local_result(base_dir, race_id):
    paths = [Path(base_dir) / "CSV_kekka" / f"horse_racing_data_{code}.csv"
             for code in (race_id[2:], race_id)]
    results = []
    for path in paths:
        if not path.exists():
            continue
        rows = csv_rows(path)
        for row in rows:
            expected = (int(race_id[:4]), int(race_id[4:6]), int(race_id[6:8]), int(race_id[8:10]), int(race_id[-2:]))
            actual = tuple(integer(row[key]) for key in ("年", "競馬場", "回", "日", "レース"))
            if actual != expected or ("URLコード" in row and normalize_race_id(row["URLコード"]) != race_id):
                raise ValueError("結果CSVのレース識別情報が一致しません")
        finishes = validate_finishes([finish_row(row["馬番"], row["着順"]) for row in rows])
        results.append(sorted(finishes, key=lambda h: h["number"]))
    if len(results) == 2 and results[0] != results[1]:
        raise ValueError("10桁・12桁の結果CSVの着順が一致しません")
    return results[0] if results else None


def notification_metadata(base_dir, race_id):
    path = Path(base_dir) / "suggestions" / "discord_state" / f"{race_id}.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8-sig"))
        text = "\n".join(state.get("messages", []))
        match = re.search(r"^.+? \d+R (.*?) 発走 (\d{4}/\d{2}/\d{2} \d{2}:\d{2}) JST$", text, re.M)
        if match:
            start = datetime.strptime(match[2], "%Y/%m/%d %H:%M").replace(tzinfo=JST)
            return {"date": start.date().isoformat(), "start": start.isoformat(), "name": match[1]}
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return {}


def parse_result_page(race_id, html):
    soup = BeautifulSoup(html, "html.parser")
    canonical = soup.select_one('link[rel="canonical"]')
    if canonical:
        ids = parse_qs(urlsplit(canonical.get("href", "")).query).get("race_id", [])
        if ids != [race_id]:
            raise ValueError("結果ページのレースIDが一致しません")
    dates = {value for link in soup.select("#RaceList_DateList .Active a[href], .RaceList_DateList .Active a[href]")
             for value in parse_qs(urlsplit(link["href"]).query).get("kaisai_date", [])}
    if len(dates) != 1:
        raise ValueError("開催日を取得できません")
    date = datetime.strptime(dates.pop(), "%Y%m%d").date()
    if date.year != int(race_id[:4]):
        raise ValueError("開催年がレースIDと一致しません")
    title, data = soup.select_one(".RaceName"), soup.select_one(".RaceData01")
    match = re.search(r"(\d{1,2}:\d{2})\s*発走", data.get_text(" ", strip=True) if data else "")
    result = {"race_id": race_id, "date": date.isoformat(), "name": title.get_text(" ", strip=True) if title else "",
              "start": datetime.strptime(f"{date} {match[1]}", "%Y-%m-%d %H:%M").replace(tzinfo=JST).isoformat() if match else None,
              "horses": None, "reason": "結果未確定"}
    try:
        horses = []
        # 払戻公開を確定の目印にする。速報中の着順は確定扱いにしない。
        if not soup.select_one("table.Payout_Detail_Table td.Payout"):
            raise ValueError("結果未確定（払戻未公開）")
        for row in soup.select("#All_Result_Table tr.HorseList"):
            number, rank = row.select_one("td.Num.Txt_C"), row.select_one(".Rank")
            if number is None or rank is None:
                raise ValueError("結果表の馬番・着順が不足しています")
            horses.append(finish_row(number.get_text(strip=True), rank.get_text(strip=True)))
        result["horses"] = validate_finishes(horses)
        result["reason"] = None
    except ValueError as exc:
        result["reason"] = str(exc)
    return result


def fetch_result(race_id, session):
    response = session.get(RESULT_URL, params={"race_id": race_id}, timeout=20)
    response.raise_for_status()
    response.encoding = response.apparent_encoding
    return parse_result_page(race_id, response.text)


def evaluate_race(prediction, result, top_n):
    horses = prediction["horses"]
    finishes = result.get("horses")
    reason = result.get("reason", "結果未取得")
    if finishes and {h["number"] for h in finishes} != {h["number"] for h in horses}:
        finishes = None
        reason = "予想と結果の馬番一覧が一致しません"
    by_number = {h["number"]: h for h in finishes or []}
    selected = [sorted(horses, key=lambda h: (-h["probabilities"][i], h["number"]))[:top_n] for i in range(3)]
    metrics = []
    for index, candidates in enumerate(selected):
        judged = [by_number[h["number"]] for h in candidates
                  if h["number"] in by_number and by_number[h["number"]]["status"] != "scratched"]
        hits = sum(h["rank"] is not None and h["rank"] <= index + 1 for h in judged)
        metrics.append({"hits": hits, "evaluated": len(judged),
                        "excluded": len(candidates) - len(judged) if finishes else 0,
                        "pending": len(candidates) if not finishes else 0,
                        "rate": hits / len(judged) * 100 if judged else None})
    details = []
    for horse in sorted(horses, key=lambda h: (-h["probabilities"][0], h["number"])):
        finish = by_number.get(horse["number"])
        picks = [horse in candidates for candidates in selected]
        details.append({**horse, "selected": picks, "finish": finish["label"] if finish else "未確定",
                        "outcomes": [None if not finish or finish["status"] == "scratched" or not picks[i]
                                     else finish["rank"] is not None and finish["rank"] <= i + 1 for i in range(3)]})
    return {key: prediction[key] for key in ("id", "year", "place", "number", "file")} | {
        "date": result.get("date"), "name": result.get("name", ""), "start": result.get("start"),
        "source": result.get("source"), "settled": bool(finishes), "reason": None if finishes else reason,
        "metrics": metrics, "horses": details}


def summarize(races):
    metrics = []
    for index in range(3):
        item = {key: sum(r["metrics"][index][key] for r in races) for key in ("hits", "evaluated", "excluded", "pending")}
        item["rate"] = item["hits"] / item["evaluated"] * 100 if item["evaluated"] else None
        metrics.append(item)
    return {"races": len(races), "settled": sum(r["settled"] for r in races), "metrics": metrics}


class PredictionDashboard:
    def __init__(self, base_dir=BASE_DIR, auto_fetch=True):
        self.base_dir = Path(base_dir)
        self.cache_dir = self.base_dir / "predictions" / "result_cache"
        self.auto_fetch = auto_fetch
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.progress = {"running": False, "remaining": 0}
        self.errors, self.retry_after = {}, {}

    def cached_result(self, race_id):
        try:
            result = json.loads((self.cache_dir / f"{race_id}.json").read_text(encoding="utf-8"))
            if result["race_id"] != race_id:
                return {}
            date = datetime.strptime(result["date"], "%Y-%m-%d")
            if date.year != int(race_id[:4]):
                return {}
            if result.get("start"):
                start = datetime.fromisoformat(result["start"])
                if start.tzinfo is None or start.date() != date.date():
                    return {}
            if result.get("horses") is not None:
                result["horses"] = validate_finishes([finish_row(h["number"], h["label"]) for h in result["horses"]])
            return result
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def result_for(self, race_id):
        result = {"horses": None, "reason": "結果未取得", **notification_metadata(self.base_dir, race_id),
                  **self.cached_result(race_id)}
        warning = None
        if result.get("horses"):
            result["source"] = "netkeiba"
        try:
            local = local_result(self.base_dir, race_id)
            if local:
                result.update(horses=local, reason=None, source="CSV_kekka")
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            warning = f"{race_id}: 結果CSVを使用できません ({exc})"
        with self.lock:
            if not result.get("horses") and race_id in self.errors:
                result["reason"] = self.errors[race_id]
        return result, warning

    def save_result(self, race_id, result):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{race_id}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({**result, "fetched_at": datetime.now(JST).isoformat()}, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)

    def sync_once(self, session, now=None):
        now = now or datetime.now(JST)
        races, _ = load_predictions(self.base_dir / "predictions")
        pending = []
        for race in races:
            result, _ = self.result_for(race["id"])
            if result.get("horses") and result.get("date"):
                continue
            if result.get("start") and now < datetime.fromisoformat(result["start"]) + timedelta(minutes=20):
                continue
            if time.monotonic() >= self.retry_after.get(race["id"], 0):
                pending.append(race)
        try:
            for index, race in enumerate(pending):
                if self.stop.is_set():
                    break
                race_id = race["id"]
                with self.lock:
                    self.progress = {"running": True, "remaining": len(pending) - index}
                try:
                    result = fetch_result(race_id, session)
                    self.save_result(race_id, result)
                    with self.lock:
                        self.errors.pop(race_id, None)
                except (requests.RequestException, OSError, ValueError) as exc:
                    with self.lock:
                        self.errors[race_id] = str(exc) if isinstance(exc, ValueError) else f"結果取得・保存失敗 ({type(exc).__name__})"
                self.retry_after[race_id] = time.monotonic() + 300
                if self.stop.wait(1):
                    break
        finally:
            with self.lock:
                self.progress = {"running": False, "remaining": 0}

    def worker(self):
        with requests.Session() as session:
            session.headers["User-Agent"] = "Mozilla/5.0"
            while not self.stop.is_set():
                self.sync_once(session)
                self.stop.wait(60)

    def snapshot(self, query):
        top_n = int(query.get("top", "1"))
        if top_n not in (1, 2, 3):
            raise ValueError("評価する予想上位頭数は1〜3頭です")
        year, month = query.get("year", ""), query.get("month", "")
        if year and not re.fullmatch(r"20\d{2}", year):
            raise ValueError("年が不正です")
        if month and (not year or not month.isdigit() or not 1 <= int(month) <= 12):
            raise ValueError("月が不正です")
        predictions, warnings = load_predictions(self.base_dir / "predictions")
        rows, unknown_dates = [], 0
        for prediction in predictions:
            result, warning = self.result_for(prediction["id"])
            if warning:
                warnings.append(warning)
            if year and prediction["year"] != int(year):
                continue
            if query.get("place") and prediction["place"] != query["place"]:
                continue
            if not result.get("date"):
                unknown_dates += 1
            if month and (not result.get("date") or int(result["date"][5:7]) != int(month)):
                continue
            rows.append(evaluate_race(prediction, result, top_n))
        groups = {"dates": defaultdict(list), "places": defaultdict(list)}
        for row in rows:
            groups["dates"][row["date"] or "開催日不明"].append(row)
            groups["places"][row["place"]].append(row)
        with self.lock:
            progress = dict(self.progress)
        return {"updated_at": datetime.now(JST).isoformat(), "top": top_n, "summary": summarize(rows),
                "races": sorted(rows, key=lambda r: (r["date"] or "", r["id"]), reverse=True),
                "by_date": [{"label": label, **summarize(items)} for label, items in sorted(groups["dates"].items(), reverse=True)],
                "by_place": [{"label": label, **summarize(items)} for label, items in sorted(groups["places"].items())],
                "years": sorted({r["year"] for r in predictions}, reverse=True),
                "places": sorted({r["place"] for r in predictions}), "loaded": len(predictions),
                "unknown_dates": unknown_dates, "warnings": warnings,
                "sync": {**progress, "enabled": self.auto_fetch}}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, dashboard, **kwargs):
        self.dashboard = dashboard
        super().__init__(*args, **kwargs)

    def respond(self, status, content, content_type):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)
        except ConnectionError:
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/api/predictions":
            try:
                data = self.dashboard.snapshot({key: values[-1] for key, values in parse_qs(url.query).items()})
                status = 200
            except (ValueError, TypeError) as exc:
                data, status = {"error": str(exc)}, 400
            self.respond(status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8")
            return
        assets = {"/": ("index.html", "text/html"), "/prediction.js": ("prediction.js", "text/javascript"),
                  "/prediction.css": ("prediction.css", "text/css")}
        if url.path in assets:
            name, content_type = assets[url.path]
            self.respond(200, (BASE_DIR / "prediction_dashboard" / name).read_bytes(), f"{content_type}; charset=utf-8")
        else:
            self.respond(404, b"Not found", "text/plain")

    def log_message(self, format, *args):
        if len(args) < 2 or str(args[1]) != "200":
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description="予想CSVと確定着順を比較し、予想的中率をブラウザに表示")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--no-fetch", action="store_true", help="結果CSV・保存済み結果だけで集計")
    parser.add_argument("--open", action="store_true", help="ブラウザを開く")
    args = parser.parse_args()
    app = PredictionDashboard(args.base_dir, auto_fetch=not args.no_fetch)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, dashboard=app))
    if app.auto_fetch:
        threading.Thread(target=app.worker, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"予想的中率: {url}\n終了: Ctrl+C", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
