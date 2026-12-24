"""馬体重ありモデルで馬体重が得られないとき、馬体重なしモデルで代わりに予測するテスト（実モデルの写しを使う）。"""
from datetime import datetime, timedelta
from pathlib import Path
import shutil
import tempfile
import unittest

import pandas as pd

import diverse_rank
from diverse_rank import DiverseRank, fingerprint
import winner_rank_core as core
from winner_rank import align_quotes

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'models/diverse_rank'
FIXTURE = MODEL/'deployment_check'


# 本番のバランス型（月次選別）モデルの写し。sandbox で本番に合わせた学習のときだけある。
BALANCED_SOURCE = ROOT/'models/diverse_rank_bwstage/versions/20261130_f95a52c7dc20'


def make_bundles(tmp, fallback_spec=True, policy_change=False, source=None):
    """公開中モデルを写して、馬体重なし（nobw）と、馬体重ありに見せかけたモデル（bw）を作る。"""
    source = source or DiverseRank(MODEL).directory
    root = Path(tmp)/'diverse_rank'
    nobw, bw = root/'versions/nobw', root/'versions/bw'
    shutil.copytree(source, nobw)
    shutil.copytree(source, bw)
    meta = core.read_json(bw/'meta.json')
    meta['fundamental'] = dict(meta['fundamental'], feature_cols=meta['fundamental']['feature_cols']+['馬体重', '体重増減'])
    if fallback_spec:
        fallback = DiverseRank(nobw, resolve_current=False)
        meta['fallback'] = {'directory': '../nobw', 'bundle_sha256': fallback.sha256,
                            'training_cutoff_date': fallback.meta['training_cutoff_date']}
    if policy_change:
        meta['policy'] = dict(meta['policy'], stake_yen=100)
    meta['bundle_sha256'] = fingerprint(meta)
    core.dump(bw/'meta.json', meta)
    core.dump(root/'current.json', {'directory': 'versions/bw', 'bundle_sha256': meta['bundle_sha256']})
    return root


def race_inputs(model):
    case = core.read_json(FIXTURE/'expected.json')['checks'][1]
    day = (datetime.strptime(model.meta['training_cutoff_date'], '%Y%m%d')+timedelta(days=7)).strftime('%Y%m%d')
    code = f"{day[2:4]}{case['code'][2:4]}060101"
    entries = pd.read_csv(FIXTURE/case['code']/'entries.csv', dtype=str)
    entries['URLコード'], entries['開催年月日'] = code, day
    entries['年'], entries['競馬場'], entries['回'], entries['日'], entries['レース'] = day[:4], str(int(code[2:4])), '6', '1', '1'
    odds = {p.stem: pd.read_csv(p) for p in (FIXTURE/case['code']).glob('*.csv') if p.name != 'entries.csv'}
    return entries, odds, day


class BodyWeightFallbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = make_bundles(cls.tmp.name)
        cls.model = DiverseRank(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_loads_fallback(self):
        self.assertTrue(self.model.body_weight)
        self.assertIsNotNone(self.model.fallback)
        self.assertFalse(self.model.fallback.body_weight)
        # バージョンフォルダから直接読んでも（購入の試算などの経路）代替を解決できる
        direct = DiverseRank(self.model.directory, resolve_current=False)
        self.assertEqual(direct.fallback.sha256, self.model.fallback.sha256)

    def test_missing_weights_use_fallback_prediction(self):
        entries, odds, day = race_inputs(self.model)
        self.assertNotIn('馬体重', odds['tanpuku'])   # 単複表に馬体重の列がない（未発表・取得失敗と同じ）
        result = self.model.predict_frame(entries, odds, day)
        expected = self.model.fallback.predict_frame(entries, odds, day)
        pd.testing.assert_frame_equal(result, expected)
        meta = result.attrs['winner_rank']
        # 購入判断はこのモデル（購入枠・方式）で行うので、識別情報はこのモデル
        self.assertEqual(meta['model_sha256'], self.model.sha256)
        self.assertEqual(meta['model_directory'], str(self.model.directory))
        self.assertTrue(meta['body_weight_fallback'])
        self.assertEqual(meta['fallback_model_sha256'], self.model.fallback.sha256)
        self.assertIn('馬体重', meta['body_weight_fallback_reason'])
        self.assertEqual(meta['best_candidates'], expected.attrs['winner_rank']['best_candidates'])

    def test_unannounced_weights_use_fallback(self):
        entries, odds, day = race_inputs(self.model)
        frame, _ = align_quotes(entries, odds['tanpuku'])
        odds = dict(odds, tanpuku=odds['tanpuku'].assign(馬体重='', 体重増減=''))
        result = self.model.predict_frame(entries, odds, day)
        self.assertTrue(result.attrs['winner_rank']['body_weight_fallback'])
        self.assertEqual(len(result), len(frame))

    def test_pacing_accepts_fallback_prediction(self):
        from diverse_pacing import PacingBook
        entries, odds, day = race_inputs(self.model)
        result = self.model.predict_frame(entries, odds, day)
        with tempfile.TemporaryDirectory() as base:
            bets, record = PacingBook(base, self.model).decide(result, odds, day, persist=False)
        self.assertLessEqual(len(bets), self.model.policy['race_cap'])
        self.assertTrue(record['body_weight_fallback'])
        self.assertEqual(record['fallback_model_sha256'], self.model.fallback.sha256)

    def test_pacing_rejects_unverified_fallback(self):
        from diverse_pacing import PacingBook
        entries, odds, day = race_inputs(self.model)
        result = self.model.predict_frame(entries, odds, day)
        result.attrs['winner_rank'] = dict(result.attrs['winner_rank'], fallback_model_sha256='0'*64)
        with tempfile.TemporaryDirectory() as base:
            with self.assertRaises(ValueError):
                PacingBook(base, self.model).decide(result, odds, day, persist=False)

    def test_invalid_fallback_specs_are_rejected(self):
        for directory, sha in (('.', None), ('../../nobw', None), ('../missing', None), ('../nobw', '0'*64)):
            with self.subTest(directory=directory), tempfile.TemporaryDirectory() as tmp:
                root = make_bundles(tmp)
                bw = root/'versions/bw'
                meta = core.read_json(bw/'meta.json')
                meta['fallback'] = dict(meta['fallback'], directory=directory, bundle_sha256=sha or meta['fallback']['bundle_sha256'])
                meta['bundle_sha256'] = fingerprint(meta)
                core.dump(bw/'meta.json', meta)
                core.dump(root/'current.json', {'directory': 'versions/bw', 'bundle_sha256': meta['bundle_sha256']})
                with self.assertRaises((ValueError, OSError)):
                    DiverseRank(root)

    def test_without_fallback_still_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = DiverseRank(make_bundles(tmp, fallback_spec=False))
            self.assertIsNone(model.fallback)
            entries, odds, day = race_inputs(model)
            with self.assertRaises(diverse_rank.BodyWeightUnavailable):
                model.predict_frame(entries, odds, day)

    def test_policy_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_bundles(tmp, policy_change=True)
            with self.assertRaises(ValueError):
                DiverseRank(root)


class TrainFallbackSpecTest(unittest.TestCase):
    def test_spec_points_to_published_no_weight_model(self):
        import train_diverse_rank as t
        with tempfile.TemporaryDirectory() as tmp:
            root = make_bundles(tmp)
            # 公開中が馬体重なしなら、それが代替になる
            core.dump(root/'current.json', {'directory': 'versions/nobw',
                                            'bundle_sha256': DiverseRank(root/'versions/nobw', resolve_current=False).sha256})
            spec = t.body_weight_fallback(root, root/'versions/new')
            self.assertEqual(spec['directory'], '../nobw')
            # 公開中が馬体重ありなら、その代替を引き継ぐ
            bw = DiverseRank(root/'versions/bw', resolve_current=False)
            core.dump(root/'current.json', {'directory': 'versions/bw', 'bundle_sha256': bw.sha256})
            self.assertEqual(t.body_weight_fallback(root, root/'versions/new')['bundle_sha256'], bw.fallback.sha256)

    def test_rejects_training_into_the_fallback_folder(self):
        import train_diverse_rank as t
        with tempfile.TemporaryDirectory() as tmp:
            root = make_bundles(tmp)
            core.dump(root/'current.json', {'directory': 'versions/nobw',
                                            'bundle_sha256': DiverseRank(root/'versions/nobw', resolve_current=False).sha256})
            with self.assertRaises(ValueError):
                t.body_weight_fallback(root, root/'versions/nobw')

    def test_requires_published_model(self):
        import train_diverse_rank as t
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                t.body_weight_fallback(Path(tmp), Path(tmp)/'versions/new')




@unittest.skipUnless((BALANCED_SOURCE/'balanced_history.json.gz').exists(), '本番のバランス型モデルの写しがない')
class BalancedFallbackTest(unittest.TestCase):
    """バランス型の方式では、代替モデルも月次選別の履歴・実行時の記録をこのモデルと共有する。"""

    def test_fallback_shares_balanced_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_bundles(tmp, source=BALANCED_SOURCE)
            model = DiverseRank(root)
            self.assertEqual(model.policy.get('selection'), 'adaptive_monthly_balanced')
            self.assertIs(model.fallback.balanced_selector, model.balanced_selector)
            self.assertEqual(model.balanced_selector.runtime_dir, root.resolve()/'balanced_runtime')
            entries, odds, day = race_inputs(model)
            result = model.predict_frame(entries, odds, day)
            meta = result.attrs['winner_rank']
            self.assertTrue(meta['body_weight_fallback'])
            self.assertEqual(meta['balanced']['snapshot_month'], day[:6])
            self.assertTrue(any((root/'balanced_runtime/snapshots').glob('*.json')))
            self.assertFalse((root/'versions/nobw/balanced_runtime').exists())
            from diverse_pacing import PacingBook
            bets, record = PacingBook(Path(tmp)/'state', model).decide(result, odds, day, persist=False)
            self.assertTrue(record['body_weight_fallback'])
            self.assertEqual(record.get('strategy'), 'formal_balanced')
            self.assertLessEqual(len(bets), model.policy['race_cap'])

    def test_rejects_fallback_with_other_balanced_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_bundles(tmp, source=BALANCED_SOURCE)
            nobw = root/'versions/nobw'
            history = nobw/'balanced_history.json.gz'
            import gzip, json
            with gzip.open(history, 'rt', encoding='utf-8') as stream:
                value = json.load(stream)
            value['rows'] = value['rows'][:-1]
            with gzip.open(history, 'wt', encoding='utf-8') as stream:
                json.dump(value, stream)
            meta = core.read_json(nobw/'meta.json')
            meta['artifact_sha256']['balanced_history.json.gz'] = __import__('hashlib').sha256(history.read_bytes()).hexdigest()
            meta['bundle_sha256'] = fingerprint(meta)
            core.dump(nobw/'meta.json', meta)
            bw = root/'versions/bw'
            bmeta = core.read_json(bw/'meta.json')
            bmeta['fallback'] = dict(bmeta['fallback'], bundle_sha256=meta['bundle_sha256'])
            bmeta['bundle_sha256'] = fingerprint(bmeta)
            core.dump(bw/'meta.json', bmeta)
            core.dump(root/'current.json', {'directory': 'versions/bw', 'bundle_sha256': bmeta['bundle_sha256']})
            with self.assertRaisesRegex(ValueError, 'balanced selection history'):
                DiverseRank(root)


class FallbackPacingRecordTest(unittest.TestCase):
    def test_fallback_mark_is_persisted_once(self):
        from diverse_pacing import PacingBook
        with tempfile.TemporaryDirectory() as tmp:
            root = make_bundles(tmp)
            model = DiverseRank(root)
            entries, odds, day = race_inputs(model)
            result = model.predict_frame(entries, odds, day)
            book = PacingBook(Path(tmp)/'state', model)
            bets, record = book.decide(result, odds, day, persist=True)
            self.assertTrue(record['body_weight_fallback'])
            stored = core.read_json(next((Path(tmp)/'state').rglob('pacing_*.json')))
            race_id = '20'+result.attrs['winner_rank']['race_code']
            self.assertTrue(stored['races'][race_id]['body_weight_fallback'])
            # 2回目（再起動など）は保存済みの判断をそのまま返す
            again, record2 = book.decide(result, odds, day, persist=True)
            self.assertEqual(again, bets)
            self.assertTrue(record2['body_weight_fallback'])


@unittest.skipUnless((MODEL/'cache/features_2026.json').exists(), '特徴量キャッシュがない')
class DerivedBodyWeightFeaturesTest(unittest.TestCase):
    def test_derived_from_base_cache_matches_full_build(self):
        import numpy as np
        import train_diverse_rank as t
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            a, b = Path(a), Path(b)
            for name in ('features_2026.pkl', 'features_2026.json'):
                shutil.copy2(MODEL/'cache'/name, a/name)
            xd, idd, _ = t.load_year(2026, a, body_weight=True)
            self.assertEqual(core.read_json(a/'features_bw1_2026.json').get('derived_from'), 'features_2026.pkl')
            xf, iff, _ = t.load_year(2026, b, body_weight=True)
            self.assertEqual(list(xd.columns), list(xf.columns))
            self.assertTrue(idd.reset_index(drop=True).equals(iff.reset_index(drop=True)))
            num = [c for c in xd if not c.endswith('__cat')]
            np.testing.assert_array_equal(xd[num].to_numpy(float), xf[num].to_numpy(float))

if __name__ == '__main__':
    unittest.main()
