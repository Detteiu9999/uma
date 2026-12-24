"""Update completed 2026 race CSVs using public calendar and existing parser."""
import argparse
from datetime import datetime, timezone, timedelta
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

from bs4 import BeautifulSoup
import pandas as pd
import requests

import uma
import uma_past
import winner_rank_core as core

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'models/diverse_rank/data_update'
JST = timezone(timedelta(hours=9))


def repair_finish_status(table, code, session):
    finish = table['着順'].fillna('').astype(str)
    unknown = ~finish.str.contains(r'^\s*\d+着|中止|失格|取消|除外')
    if not unknown.any():
        return table
    cache = OUT/'official_results'/f'{code}.html.gz'
    if cache.exists():
        with gzip.open(cache, 'rt', encoding='utf-8') as stream:
            html = stream.read()
    else:
        response = session.get('https://race.netkeiba.com/race/result.html', params={'race_id': '20'+code}, timeout=25)
        response.raise_for_status()
        response.encoding = response.apparent_encoding
        html = response.text
        cache.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache, 'wt', encoding='utf-8') as stream:
            stream.write(html)
        time.sleep(.5)
    statuses = {}
    for row in BeautifulSoup(html, 'html.parser').select('tr.HorseList'):
        cells = row.find_all('td', recursive=False)
        if len(cells) < 3:
            continue
        number = cells[2].get_text(strip=True)
        text = cells[0].get_text(strip=True)
        if number.isdigit():
            status = text+'着' if text.isdigit() else next((v for v in ('取消', '除外', '中止', '失格') if v in text), None)
            if status:
                statuses[int(number)] = status
    for index in table.index[unknown]:
        number = int(table.loc[index, '馬番'])
        if number not in statuses:
            raise ValueError(f'Official result did not resolve horse {number}')
        table.loc[index, '着順'] = statuses[number]
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--through', default=datetime.now(JST).strftime('%Y%m%d'))
    parser.add_argument('--inspect-code')
    parser.add_argument('--repair-existing', action='store_true', help='公開結果で既存CSVの未解釈の取消・中止表記を補正')
    args = parser.parse_args()
    if args.inspect_code:
        with gzip.open(OUT/'html'/(args.inspect_code+'.html.gz'), 'rt', encoding='utf-8') as stream:
            html = stream.read()
            horses = uma_past.parse_race_html(html, args.inspect_code)
        print(pd.DataFrame(horses)[['馬番', '芝orダート', '着順', 'タイム', '単勝オッズ', 'スピード指数']].to_string(index=False))
        for row in BeautifulSoup(html, 'html.parser').select('table.c1 > tr'):
            cells = row.find_all(['td', 'th'], recursive=False)
            if cells and '着順' == cells[-1].get_text(strip=True):
                print('RAW FINISH CELLS', [str(c) for c in cells])
        return
    if not re.fullmatch(r'\d{8}', args.through) or int(args.through[:4]) != args.year:
        raise ValueError('Year and cutoff date differ')
    OUT.mkdir(parents=True, exist_ok=True)
    dates_file = ROOT/'models/diverse_rank/data_dates.json'
    existing = core.read_json(dates_file) if dates_file.exists() else {'dates': {}}
    dates = dict(existing['dates'])
    session = requests.Session()
    session.headers['User-Agent'] = 'Mozilla/5.0'
    days = set()
    errors, added, repaired = {}, [], []
    for month in range(1, int(args.through[4:6])+1):
        path = OUT/f'calendar_{args.year}_{month:02d}.html'
        if path.exists() and month < int(args.through[4:6]):
            html = path.read_text(encoding='utf-8')
        else:
            response = session.get('https://race.netkeiba.com/top/calendar.html',
                                   params={'year': args.year, 'month': month}, timeout=25)
            response.raise_for_status()
            response.encoding = 'utf-8'
            html = response.text
            path.write_text(html, encoding='utf-8')
            time.sleep(.5)
        found = set(re.findall(r'kaisai_date=(\d{8})', html))
        days.update(d for d in found if d.startswith(f'{args.year}{month:02d}') and d <= args.through)
    if not days:
        raise ValueError('No completed calendar dates were returned')
    for day in sorted(days):
        index = OUT/f'races_{day}.json'
        if index.exists():
            codes = core.read_json(index)['codes']
        else:
            codes = uma.fetch_race_codes_for_date(session, day)
            if not codes:
                raise ValueError(f'Calendar/list disagree: {day}')
            core.dump(index, {'date': day, 'codes': codes})
            time.sleep(.5)
        for code in codes:
            if int(code[2:4]) not in range(1, 11):
                continue
            target = ROOT/'CSV_past'/f'horse_racing_data_{code}.csv'
            if target.exists():
                dates[code] = day
                if args.repair_existing:
                    try:
                        t = pd.read_csv(target, dtype=str)
                        known = t['着順'].fillna('').str.contains(r'^\s*\d+着|取消|除外|中止|失格')
                        if not known.all():
                            corrected = repair_finish_status(t.copy(), code, session)
                            backup = OUT/'original_csv'/target.name
                            backup.parent.mkdir(parents=True, exist_ok=True)
                            if not backup.exists():
                                shutil.copy2(target, backup)
                            corrected['開催年月日'] = day
                            corrected.to_csv(target, index=False, encoding='utf-8-sig')
                            repaired.append(code)
                            print('STATUS REPAIRED', day, code, int((~known).sum()), flush=True)
                    except Exception as exc:
                        errors[code] = f'{type(exc).__name__}: {exc}'
                        print('STATUS REPAIR ERROR', code, errors[code], flush=True)
                continue
            cache = OUT/'html'/f'{code}.html.gz'
            try:
                if cache.exists():
                    with gzip.open(cache, 'rt', encoding='utf-8') as stream:
                        html = stream.read()
                else:
                    response = session.get(uma_past.BASE_URL+code, timeout=25)
                    response.raise_for_status()
                    if re.search(r'captcha|access denied', response.text, re.I):
                        raise ValueError('Public source is not available')
                    response.encoding = 'cp932'
                    html = response.text
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    with gzip.open(cache, 'wt', encoding='utf-8') as stream:
                        stream.write(html)
                    time.sleep(.5)
                horses = uma_past.parse_race_html(html, code)
                if not horses:
                    raise ValueError('Result CSV could not be parsed')
                t = repair_finish_status(pd.DataFrame(horses), code, session)
                finish = t['着順'].fillna('').astype(str)
                active = ~finish.str.contains('取消|除外')
                if not ((finish.str.contains(r'^\s*\d+着|中止|失格') | ~active).all()
                        and finish.str.match(r'^\s*1着').sum() >= 1):
                    raise ValueError('Race is not finalized or has ambiguous winner')
                t['開催年月日'] = day
                t.to_csv(target, index=False, encoding='utf-8-sig')
                dates[code] = day
                added.append(code)
                errors.pop(code, None)
                print('RESULT SAVED', day, code, len(t), flush=True)
            except Exception as exc:
                errors[code] = f'{type(exc).__name__}: {exc}'
                print('RESULT ERROR', code, errors[code], flush=True)
        core.dump(dates_file, {'dates': dates, 'through': max(dates.values()),
                               'source': 'public race calendar/list and confirmed CSVs'})
        core.dump(OUT/'progress.json', {'year': args.year, 'through_requested': args.through,
            'dates_checked': sorted(d for d in days if d <= day), 'new_codes': added, 'errors': errors,
            'repaired_existing_codes': repaired,
            'latest_data_date': max(dates.values()), 'dated_races': len(dates)})
        print('DAY CHECKED', day, len(codes), 'new', len(added), 'errors', len(errors), flush=True)
    if errors:
        raise SystemExit(f'Unresolved training CSV acquisition errors: {len(errors)}')
    print('LATEST TRAINING DATA', max(dates.values()), 'races', len(dates), 'added', len(added), flush=True)


if __name__ == '__main__':
    main()
