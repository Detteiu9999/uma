"""当日の馬体重（JRA 発表値）を取得・特徴量化する処理のテスト。"""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

import diverse_rank
import fetch_odds
import winner_rank_core as core

TANPUKU_HTML = """
<table class="tanpuku">
<tr><th>枠</th><th>馬番</th><th>馬名</th><th>単勝</th><th>複勝</th><th>性齢</th><th>馬体重</th></tr>
<tr><td class="waku"><img src="/img/1.png"></td><td class="num">1</td><td class="horse">馬A</td>
<td class="odds_tan">3.5</td><td class="odds_fuku"><span class="min">1.2</span>-<span class="max">1.6</span></td>
<td class="age">牡3</td><td class="h_weight">480<span>(+2)</span></td></tr>
<tr><td class="num">2</td><td class="horse">馬B</td>
<td class="odds_tan">5.1</td><td class="odds_fuku"><span class="min">1.5</span>-<span class="max">2.2</span></td>
<td class="age">牝3</td><td class="h_weight"></td></tr>
</table>
"""


def entries(n=3):
    return pd.DataFrame({
        'URLコード': ['2605040101']*n, '年': ['2026']*n, '競馬場': ['東京']*n, '回': ['5']*n, '日': ['4']*n,
        'レース': ['1']*n, '芝orダート': ['芝']*n, '距離': ['1600']*n, '回り': ['左']*n, '馬場': ['良']*n,
        '枠番': [str(i+1) for i in range(n)], '馬番': [str(i+1) for i in range(n)], '馬名': [f'馬{i}' for i in range(n)],
        '性別': ['牡']*n, '年齢': ['3']*n, '斤量': ['57.0']*n, '騎手': ['騎手']*n, '調教師': ['調教師']*n,
        '馬体重': ['()']*n, '体重増減': ['']*n,
        '前走の馬体重': ['470', '', '500'][:n], '前走の着順': ['3', '', '5'][:n]})


class ParseBodyWeightTest(unittest.TestCase):
    def test_formats(self):
        cases = {'480(+2)': ('480', '+2'), '452kg(0)': ('452', '0'), '510(-12)': ('510', '-12'),
                 '470(＋4)': ('470', '+4'), '466 (−6)': ('466', '-6'), '448(初出走)': ('448', ''),
                 '476/B(-2)': ('476', '-2'), '': ('', ''), '計不': ('', ''), '()': ('', ''), '120(+2)': ('', ''),
                 '4801': ('', '')}
        for text, expected in cases.items():
            self.assertEqual(fetch_odds.parse_body_weight(text), expected, text)

    def test_real_jra_page(self):
        # 2026-12-12 中山1R の JRA 単勝・複勝ページ（馬体重発表後）の表
        html = (Path(__file__).parent/'data/jra_tanpuku_20261212_nakayama1R.html').read_text(encoding='utf-8')
        rows = fetch_odds.parse_tanpuku(BeautifulSoup(html, 'html.parser'))
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(r['馬体重'].isdigit() and len(r['馬体重']) == 3 for r in rows.values()))
        self.assertEqual((rows[1]['馬体重'], rows[1]['体重増減']), ('458', '-6'))
        self.assertEqual((rows[2]['馬体重'], rows[2]['体重増減']), ('456', '0'))
        self.assertEqual((rows[3]['馬体重'], rows[3]['体重増減']), ('422', '+2'))

    def test_parse_tanpuku_reads_weight_column(self):
        rows = fetch_odds.parse_tanpuku(BeautifulSoup(TANPUKU_HTML, 'html.parser'))
        self.assertEqual((rows[1]['馬体重'], rows[1]['体重増減']), ('480', '+2'))
        self.assertEqual((rows[2]['馬体重'], rows[2]['体重増減']), ('', ''))   # 未発表
        self.assertEqual(rows[1]['単勝オッズ'], '3.5')


class ApplyAnnouncedBodyWeightTest(unittest.TestCase):
    def test_replaces_card_values_and_marks_debut(self):
        single = pd.DataFrame({'馬番': [1, 2, 3], '単勝オッズ': ['3.0', '4.0', '5.0'],
                               '馬体重': ['480', '452', ''], '体重増減': ['+2', '0', '']})
        out = diverse_rank.apply_announced_body_weight(entries(), single)
        self.assertEqual(out['馬体重'].tolist(), ['480', '452', ''])
        self.assertEqual(out['体重増減'].tolist(), ['+2', '0', ''])
        # 初出走（前走の馬体重なし）の増減は、学習と共通の規則で欠損にする
        self.assertEqual(core.normalize_body_weight(out)['体重増減'].tolist(), ['+2', '', ''])

    def test_keeps_entry_values_without_weight_column(self):
        frame = entries()
        frame['馬体重'], frame['体重増減'] = ['480', '452', '500'], ['+2', '', '-4']
        single = pd.DataFrame({'馬番': [1, 2, 3], '単勝オッズ': ['3.0', '4.0', '5.0']})
        out = diverse_rank.apply_announced_body_weight(frame, single)
        self.assertEqual(out['馬体重'].tolist(), ['480', '452', '500'])
        self.assertEqual(out['体重増減'].tolist(), ['+2', '', '-4'])

    def test_matches_by_horse_number(self):
        single = pd.DataFrame({'馬番': ['3', '1', '2'], '単勝オッズ': ['5.0', '3.0', '4.0'],
                               '馬体重': ['500', '480', '452'], '体重増減': ['-4', '+2', '0']})
        out = diverse_rank.apply_announced_body_weight(entries(), single)
        self.assertEqual(out['馬体重'].tolist(), ['480', '452', '500'])
        self.assertEqual(out['体重増減'].tolist(), ['+2', '0', '-4'])


class FeatureTest(unittest.TestCase):
    def setUp(self):
        self.frame = entries()
        self.frame['馬体重'], self.frame['体重増減'] = ['480', '452', '500'], ['+2', '', '-4']
        self.odds = np.array([3., 4., 5.])

    def test_default_recipe_excludes_current_weight(self):
        x, _ = core.features(self.frame, self.odds)
        self.assertNotIn('馬体重', x.columns)
        self.assertNotIn('体重増減', x.columns)

    def test_body_weight_recipe_includes_values(self):
        x, _ = core.features(self.frame, self.odds, body_weight=True)
        self.assertEqual(x['馬体重'].tolist(), [480., 452., 500.])
        self.assertTrue(np.isnan(x['体重増減'].iloc[1]))
        self.assertEqual(x['体重増減'].iloc[[0, 2]].tolist(), [2., -4.])

    def test_debut_change_is_missing_in_features(self):
        frame = self.frame.copy()
        frame['体重増減'] = ['+2', '0', '-4']   # 2番は前走なし。JRA が (0) と表記しても学習と同じく欠損
        x, _ = core.features(frame, self.odds, body_weight=True)
        self.assertTrue(np.isnan(x['体重増減'].iloc[1]))

    def test_body_weight_recipe_still_ignores_results(self):
        before, _ = core.features(self.frame, self.odds, body_weight=True)
        altered = self.frame.copy()
        for col in ('着順', 'タイム', 'スピード指数', '脚質:逃先差追', '通算_全'):
            altered[col] = 'future information'
        after, _ = core.features(altered, self.odds, body_weight=True)
        pd.testing.assert_frame_equal(before, after)



class CheckBodyWeightTest(unittest.TestCase):
    def frame(self, weights, changes):
        f = entries(len(weights))
        f['馬体重'], f['体重増減'] = weights, changes
        return f

    def test_complete_passes(self):
        self.assertEqual(diverse_rank.check_body_weight(self.frame(['480', '452', '500'], ['+2', '', '-4'])),
                         {'missing_weight': 0, 'missing_change': 0})

    def test_unannounced_raises(self):
        with self.assertRaises(diverse_rank.BodyWeightUnavailable):
            diverse_rank.check_body_weight(self.frame(['', '', ''], ['', '', '']))

    def test_any_missing_weight_raises(self):
        with self.assertRaises(diverse_rank.BodyWeightUnavailable):
            diverse_rank.check_body_weight(self.frame(['480', '', '500'], ['+2', '', '-4']))

    def test_debut_without_change_passes(self):
        # 2番は初出走なので増減の欠けは数えない
        self.assertEqual(diverse_rank.check_body_weight(self.frame(['480', '452', '500'], ['+2', '0', '-4'])),
                         {'missing_weight': 0, 'missing_change': 0})

    def test_unreadable_changes_raise(self):
        # 前走の馬体重がある1番・3番の増減が両方読めない（表記変更など）
        with self.assertRaises(diverse_rank.BodyWeightUnavailable):
            diverse_rank.check_body_weight(self.frame(['480', '452', '500'], ['+2', '', '']))

    def test_is_value_error(self):
        self.assertTrue(issubclass(diverse_rank.BodyWeightUnavailable, ValueError))


class RunCliDeferTest(unittest.TestCase):
    def test_morning_batch_skips_races_without_weights(self):
        class Stub:
            def __init__(self, *a, **k):
                pass

            def predict_frame(self, frame, odds, day):
                raise diverse_rank.BodyWeightUnavailable('未発表')

        args = argparse.Namespace(tune=False, lgb=False, win_blend=False, pace=False, predict_only=True, train=False,
                                  model_dir=None, refresh_odds=False, no_fetch_odds=True, race_code=None,
                                  odds_dir=None, date='20261212', output_dir=None)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'horse_racing_data_2606050301.csv').write_text('x\n', encoding='utf-8')
            args.input_dir, args.output_dir = tmp, tmp
            with patch.object(diverse_rank, 'DiverseRank', Stub), \
                    patch.object(diverse_rank, 'read_entries', return_value=entries()), \
                    patch.object(diverse_rank, 'resolve_all_quotes', return_value=({}, '20261212')), \
                    patch.object(diverse_rank, 'refresh_aggregate') as aggregate:
                self.assertIsNone(diverse_rank.run_cli(args))   # 例外で止まらない（終了コード0）
                aggregate.assert_not_called()


class TrainFeatureSetTest(unittest.TestCase):
    def test_default_keeps_existing_cache_names(self):
        import train_diverse_rank as t
        self.assertEqual(t.feature_set_name(False), '')
        self.assertEqual(t.cache_name('features', 2024, t.feature_set_name(False)), 'features_2024')
        self.assertEqual(t.cache_name('features', 2024, t.feature_set_name(True)), 'features_bw1_2024')
        self.assertEqual(t.cache_name('market', 2026, 'bw1'), 'market_bw1_2026')


if __name__ == '__main__':
    unittest.main()
