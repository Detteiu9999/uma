"""Explain 2026 training exclusions without changing any input CSV."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import winner_rank_core as core

ROOT = Path(__file__).resolve().parents[1]


def inspect(path):
    t = pd.read_csv(path, dtype=str, usecols=lambda c: c in ('芝orダート', '着順', '馬番', '単勝オッズ'))
    code = path.stem.rsplit('_', 1)[-1]
    if core.base.norm_track(t['芝orダート'].iloc[0]) == '障害':
        return code, ['obstacle']
    reasons = []
    finish = t['着順'].fillna('')
    unknown = ~finish.str.contains(r'^\s*\d+着|取消|除外|中止|失格')
    if unknown.any():
        reasons.append('unparsed_finish_status')
    active = ~finish.str.contains('取消|除外')
    f = pd.to_numeric(finish[active].str.extract(r'^\s*(\d+)着', expand=False), errors='coerce')
    odds = pd.to_numeric(t.loc[active, '単勝オッズ'].str.replace(',', '', regex=False).str.extract(r'^\s*(\d+(?:\.\d+)?)', expand=False), errors='coerce')
    if (f == 1).sum() != 1:
        reasons.append('nonunique_winner')
    if not np.isfinite(odds).all() or (odds < 1).any():
        reasons.append('missing_active_win_odds')
    return code, reasons


def main():
    files = sorted((ROOT/'CSV_past').glob('horse_racing_data_26*.csv'))
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(inspect, files))
    counts = Counter(reason for _, reasons in records for reason in reasons)
    result = {'files': len(files), 'reason_counts': dict(counts),
              'affected': {code: reasons for code, reasons in records if reasons}}
    core.dump(ROOT/'models/diverse_rank/exclusion_audit.json', result)
    print(result['files'], result['reason_counts'])


if __name__ == '__main__':
    main()
