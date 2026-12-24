# 本番環境の構成

日常運用については [手順書](手順書.md) と [バランス型正式運用](バランス型正式運用.md) を参照してください。

| 場所 | 内容 |
| --- | --- |
| `tests/` | 予測・購入判断・ダッシュボードなどの回帰テスト |
| `verification/` | 学習済みモデル・購入方針の検証、評価、性能計測 |
| `reports/` | 検証の成果物と導入記録 |

コマンドはリポジトリのルートから実行します。

```powershell
python -X utf8 -W ignore -m unittest discover -s tests -t . -q -b
python -X utf8 -m verification.validate_diverse_rank --help
```
