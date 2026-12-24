"""JRA公式のレース結果から100円あたりの確定払戻を取得する。"""

import re
from datetime import date
from urllib.parse import parse_qs, urlsplit

from fetch_odds import JRA_RESULT_URL, PLACE_NAMES, JraOddsClient, find_kaisai_cname


PAYOUT_TYPES = {
    "win": ("単勝", 1), "place": ("複勝", 1), "wakuren": ("枠連", 2),
    "umaren": ("馬連", 2), "wide": ("ワイド", 2), "umatan": ("馬単", 2),
    "trio": ("3連複", 3), "tierce": ("3連単", 3),
}
UNORDERED_BETS = {"枠連", "馬連", "ワイド", "3連複"}


def parse_jra_payouts(race_id, race_date, soup):
    """開催・レース番号を確認し、払戻の行を組み合わせと金額の対で読む。"""
    day = date.fromisoformat(race_date)
    unit = soup.select_one("#race_result .race_result_unit")
    if unit is None:
        raise ValueError("JRAの結果が未公開です")
    header = unit.select_one(".race_header .date")
    number = unit.select_one(".race_number img")
    expected = (f"{day.year}年{day.month}月{day.day}日", int(race_id[6:8]),
                PLACE_NAMES[int(race_id[4:6])], int(race_id[8:10]))
    match = re.fullmatch(r"(\d+年\d+月\d+日)（.曜）\s*(\d+)回(.+?)(\d+)日",
                         header.get_text(strip=True) if header else "")
    if (not match or (match[1], int(match[2]), match[3], int(match[4])) != expected
            or number is None or number.get("alt") != f"{int(race_id[-2:])}レース"):
        raise ValueError("JRAの結果ページの開催日・レース識別情報が一致しません")

    # 毎レース掲載される特払いの説明文だけを除外する。実際の返還・特払は保留。
    for note in unit.select(".refund_area .caution li"):
        if note.get_text(strip=True).startswith("・勝馬投票に的中された方がいない場合、"):
            note.decompose()
    withdrawn = any(re.search(r"取消|除外", cell.get_text(strip=True))
                    for cell in unit.select("td.place"))
    if withdrawn or re.search(r"返還|特払|特別払戻|出走取消|競走除外", unit.get_text(" ", strip=True)):
        raise ValueError("返還・特払を含むため自動集計できません")

    payouts = {}
    for css_class, (kind, size) in PAYOUT_TYPES.items():
        entries = []
        for line in unit.select(f".refund_unit li.{css_class} .line"):
            nums, yen = line.select_one(".num"), line.select_one(".yen")
            combo_text = nums.get_text(strip=True) if nums else ""
            value_text = yen.get_text(strip=True) if yen else ""
            if (not re.fullmatch(r"[0-9]+(?:-[0-9]+){" + str(size - 1) + r"}", combo_text)
                    or not re.fullmatch(r"[0-9]+(?:,[0-9]{3})*円", value_text)):
                raise ValueError("JRAの払戻額・組み合わせの形式が不正です")
            combo = tuple(int(n) for n in combo_text.split("-"))
            if any(n < 1 or n > (8 if kind == "枠連" else 18) for n in combo):
                raise ValueError("JRAの払戻の馬番・枠番が不正です")
            if kind in UNORDERED_BETS:
                combo = tuple(sorted(combo))
            entries.append((combo, int(value_text[:-1].replace(",", ""))))
        if entries:
            payouts[kind] = entries
    if not payouts:
        raise ValueError("JRAの払戻情報が未公開です")
    return payouts


class JraPayoutClient(JraOddsClient):
    def __init__(self, session):
        self.session = session
        self.last_request_time = 0.0
        self.race_links = {}

    def fetch_payouts(self, race_id, race_date):
        day = date.fromisoformat(race_date)
        if not re.fullmatch(r"\d{12}", race_id) or int(race_id[:4]) != day.year:
            raise ValueError("JRA取得対象のレースID・開催年が不正です")
        key = (race_id[:10], race_date)
        if key not in self.race_links:
            cname = find_kaisai_cname(self, day.year, day.month, int(race_id[4:6]),
                                     int(race_id[6:8]), int(race_id[8:10]))
            if cname is None:
                raise ValueError("JRAの開催情報が見つかりません")
            soup = self.fetch(cname, url=JRA_RESULT_URL)
            prefix = f"pw01sde1{int(race_id[4:6]):03d}{race_id[:4]}{race_id[6:10]}"
            links = {}
            for a in soup.select('#race_list a[href]'):
                url = urlsplit(a["href"])
                if url.path != "/JRADB/accessS.html":
                    continue
                for value in parse_qs(url.query).get("CNAME", []):
                    match = re.fullmatch(re.escape(prefix) + r"(\d{2})"
                                         + day.strftime("%Y%m%d") + r"/[0-9A-F]{2}", value)
                    if match:
                        links[match[1]] = value
            if race_id[-2:] not in links:
                raise ValueError("JRAの対象レースの結果リンクが見つかりません")
            self.race_links[key] = links
        cname = self.race_links[key].get(race_id[-2:])
        if cname is None:
            # 開催途中で後続レースのリンクが追加された場合は次回再探索する。
            self.race_links.pop(key, None)
            raise ValueError("JRAの対象レースの結果リンクが見つかりません")
        return parse_jra_payouts(race_id, race_date, self.fetch(cname, url=JRA_RESULT_URL))
