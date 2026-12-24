"""Recover labelled shadow proposals and prepare this month's balanced snapshot.

Reads public result tables only. Does not authenticate, vote, or send Discord.
"""
from datetime import datetime
import json
from pathlib import Path
import re

import requests

from balanced_selection import record_outcomes
from diverse_rank import DiverseRank, MODEL_DIR
from winner_rank import JST

ROOT = Path(__file__).resolve().parent


def main():
    from schedule_bets import fetch_race_result
    model = DiverseRank()
    if model.policy.get('selection') != 'adaptive_monthly_balanced':
        raise ValueError('The formal balanced model is not active')
    done, waiting = 0, 0
    today = datetime.now(JST).strftime('%Y%m%d')
    with requests.Session() as session:
        session.headers['User-Agent'] = 'Mozilla/5.0'
        for path in sorted((ROOT/'suggestions/discord_state').glob('*.json')):
            if not re.fullmatch(r'\d{12}', path.stem):
                continue
            state = json.loads(path.read_text(encoding='utf-8'))
            shadow = (state.get('pacing') or {}).get('shadow_base_bets')
            if not shadow or shadow[0]['date'] > today:
                continue
            if (model.balanced_selector.runtime_dir/'settled'/f'{path.stem[-10:]}.json').exists():
                continue
            try:
                payouts = fetch_race_result(path.stem, session)
                record_outcomes(model.balanced_selector.runtime_dir, path.stem[-10:], shadow[0]['date'], shadow, payouts)
                done += 1
            except (requests.RequestException, RuntimeError, ValueError, OSError) as exc:
                waiting += 1
                print('Shadow results pending', path.stem, type(exc).__name__, flush=True)
    snapshot = model.balanced_selector.snapshot(today[:6])
    print('Balanced monthly snapshot ready', snapshot.month, snapshot.value['choices'],
          'newly labelled races', done, 'pending', waiting, 'votes0')


if __name__ == '__main__':
    main()
