# 本番モデルの運用（E:\uma）

> **現行本番は正式バランス型 `balanced_no_fukushima`、福島購入除外、1口500円・最大2口／レースです。**
> 最新の操作方法は [バランス型正式運用.md](バランス型正式運用.md) を参照してください。
> 以下は最初に導入した固定5式別方式の記録です。

## 旧5式別方式の設定（参考記録）

- 既定モデル: **`diverse_rank`**。
- 対象: 枠連・馬連・ワイド・3連複・馬単。
- **1点500円、全式別合計で1レース最大1点**。
- 目標配分: 枠連60%、馬連10%、ワイド10%、3連複10%、馬単10%。
- 会場別・式別別に購入枠と過去の候補スコアを保存し、日々のCSV更新・プロセス再起動をまたいで引き継ぐ。
- 発走85秒前に最新オッズで再予測し、購入枠に従って買い目を選択する。
- 自動購入は `--auto-bet` を指定した場合に行う。

## 今回配備したモデルのデータ期限

- 学習期間: **2010年〜2026年10月25日の最新確定分**。
- 2026年CSVは2,688件から192件追加し、**2,880件**を確認。
- 旧パーサーの取消・中止表記を公開結果で補正し、対象となる2026年の平地**2,774レース・38,219頭**を最終モデルへすべて使用。
- 対象外: 障害99件、結果未成立相当の5件、1着同着2件。
- 基礎順位・速度モデルの全期間合計は**673,682行**。
- 最終モデル: `models/diverse_rank/versions/20261025_e2c80eb3b9de/`。
- 導入検証: **全131テスト成功**、研究側との確率・候補照合3例、新モデルの合成入力確認3例。

詳しい導入記録は `reports/diverse_rank_deployment_20261028.md` と同名JSONを参照。

## 開催日の操作

### 取得・予測・自動購入を一括実行

```powershell
E:\uma\run_daily_auto_bet.bat
```

当日の出馬表を取得して予測を保存した後、スケジューラーを起動する。スケジューラーは対象レースの時刻まで待機し、1点500円でIPAT自動購入する。開催日、オッズ公開後に実行する。

### 個別に実行する場合

作業ディレクトリーを `E:\uma` とする。

```powershell
# 当日データを取得して予測CSVを作る
run_daily_predictions.bat

# 自動購入を開始
run_auto_bet.bat

# 同じ操作をPythonから実行
python -X utf8 schedule_bets.py --model diverse_rank --auto-bet

# 自動購入せず、通知・購入判断だけ行う
python -X utf8 schedule_bets.py --model diverse_rank

# 発走日時の確認のみ
python -X utf8 schedule_bets.py --list
```

未来の対象レースがなければ、IPATログイン・投票を行わず終了する。障害レースは対象外。

認証には既存の `ipat_login_info.py`、通知には既存の `discord_webhook_url.py` の設定を使用する。

## データ更新と再学習

```powershell
update_and_train_diverse.bat
```

このバッチは次を順に行う。

1. 公開カレンダーで2026年の開催日・レース一覧を確認。
2. 確定済みで不足するレースを `CSV_past` へ追加。
3. 旧CSVで取消・除外・中止等の状態が読み取れていない場合、公開結果の馬番・着順で補正。補正前CSVは `models/diverse_rank/data_update/original_csv/` に保存。
4. 2010〜2026年の有効データで基礎順位・速度・券種横断モデルを最終学習。
5. モデル一式を検査し、完全な成果物が揃ってから `current.json` を原子的に切り替える。
6. 通信・実投票なしの導入検証を実行。

個別コマンド:

```powershell
python -X utf8 update_training_data.py --year 2026 --repair-existing
python -X utf8 predict_model.py --model diverse_rank --train --min-year 2010 --train-through 2026
python -X utf8 -m verification.validate_diverse_rank
```

この導入レシピの学習期間は2010〜2026年。基礎順位・速度回帰は全期間、券種横断モデルはオッズ情報を扱う2018年以降のデータを使う。いずれも有効な2026年データを最終モデルへ含める。

血統・騎手・調教師の履歴特徴は従来の前年スナップショット方式を維持する。2026年の当該レース結果を特徴量へ混ぜるのではなく、2026年の結果は教師ラベル・過去期間の較正に用いる。

券種横断情報の一部が欠ける学習行は、欠損値と完全市場フラグで扱い、架空の価格で埋めない。結果ラベルが有効なら、その行自体は最終学習に残す。

## 予測だけを作る

```powershell
# 保存済みの新モデルで、必要なら公開オッズを取得して予測
python -X utf8 predict_model.py --predict-only

# 全必要式別のオッズを取得し直す
python -X utf8 predict_model.py --predict-only --refresh-odds

# 保存済みオッズだけを使う
python -X utf8 predict_model.py --predict-only --no-fetch-odds

# 対象日を明示
python -X utf8 predict_model.py --predict-only --date YYYYMMDD
```

CSV形式・ファイル名は従来どおり。表示用の1着・2着以内・3着以内確率は `speed_projected` 系列、購入候補は式別に指定したモデルから計算する。

| 購入候補の式別 | 使用系列 |
|---|---|
| 枠連 | speed_projected |
| 馬連 | speed |
| ワイド | speed |
| 3連複 | cross |
| 馬単 | speed |

予測CSVの補助情報は `predictions/.model_metadata/` に保存し、同時確率分布・5式別の候補・モデル署名・対象日を追跡する。

学習期限以前の開催日、または学習済みの2026年レースコードを使う予測は拒否する。取得済みの古い出馬表でこのエラーが出る場合、未来の対象日の出馬表を取得して実行する。

`suggest_bets.py` は新モデルの補助情報を検出すると、更新オッズで再予測し、購入枠を消費しないプレビューを出す。実運用の購入枠の確定はスケジューラーが行う。

## 5式別の購入条件と枠の管理

- 推定確率1.5%以上、期待値1.05〜1.5。
- 枠連は10〜100倍、ほかの4式別は1〜100倍。
- 各式別で、5%価格悪化後の `(期待値−1)/(オッズ−1)` が最も高い買い目を1レースの候補にする。
- 会場の1レースを処理するたびに、枠連は0.30点分、他の4式別は各0.05点分を積み立てる。
- 購入枠が1点分以上あり、前日までの同会場・同式別の直近512レースのスコアと比べて良い候補を優先。
- 未使用枠が2点分以上に達したら、候補条件を満たす次の買い目を購入対象にする。
- 複数式別が購入対象なら、`未使用枠÷積立率` が大きい式別を優先し、全体で1点まで購入する。
- 枠連と馬連の的中条件が完全に一致する場合だけ、高いオッズへ切り替える。消費する購入枠は元の配分式別に対応する。

配分は中期的な目標。初回は購入枠0から開始するため、1日ですべての式別を買うとは限らない。候補がなければ購入せず、枠は同じ会場・式別の次の機会へ持ち越す。

枠連が非発売の小頭数レースでは枠連候補を作らない。他の式別の購入枠・候補が揃えば、そちらを購入できる。

## 保存状態と再起動

| パス | 内容 |
|---|---|
| `suggestions/diverse_state/pacing_YYYY.json` | 会場・式別別の購入枠、前日までの履歴、当日の保留スコア、処理済みレースの決定。 |
| `suggestions/discord_state/<race_id>.json` | 通知・買い目・投票状態・金額・モデル署名・処理時間。 |
| `*.lock`, `*.vote.lock` | 同時起動や複数処理の状態競合を抑えるファイルロック。 |

通常の再起動では同じレースの購入枠を二重消費しない。確定済み投票も再送しない。日次CSV削除バッチはこれらの状態を削除しない。

IPAT購入確定要求の直前に意図を保存する。確定要求の通信断・応答不明、または意図保存後のプロセス中断を検出した場合は、成否未確認として自動再送を止める。その場合はIPAT購入履歴を確認する。

日次の自動購入集計は、確認済みの実購入額（今回500円）で計算する。通知だけの100円仮定集計や、成否不明の投票を実購入へ混在させない。購入成績ダッシュボードも購入成功記録を使用する。

## 配備・学習・検証記録

```text
models/diverse_rank/current.json
models/diverse_rank/versions/<データ期限>_<入力署名>/
models/diverse_rank/training_report.json
models/diverse_rank/deployment_manifest.json
models/diverse_rank/deployment_validation.json
models/diverse_rank/portable_parity_validation.json
models/diverse_rank/data_update/progress.json
models/diverse_rank/exclusion_audit.json
```

学習に使った2026年の件数・有効レース数・除外理由・実際の期限は `training_report.json` に保存する。学習後にCSVの内容・更新日時が変わった場合、導入検証は再学習が必要と判定する。

```powershell
python -X utf8 -W ignore -m unittest discover -s tests -t . -q
python -X utf8 -m verification.validate_diverse_rank
```

導入検証では、研究側の未学習期間モデルと本番実装の確率・全5式別候補を3レースで照合する。さらに、新モデルを合成レースコードの入力で動作確認し、確率の整合性・CSV保存・学習レース拒否を検査する。合成入力の確認は実レースの予測成績ではなく、IPATログイン・実投票も行わない。

過去研究の回収率は、2026年データを含めて再学習した本番モデルの独立検証成績ではない。500円に変更した本番の実収支も、保存最終オッズによる100円単位の研究結果をそのまま保証するものではない。

## 旧モデルを明示的に使う場合

```powershell
python predict_model.py --model winner_rank --predict-only
python schedule_bets.py --model winner_rank --auto-bet
python predict_model.py --model legacy --predict-only
```

通常運用は `diverse_rank`。モデル読込は起動時に行うため、新しい学習成果物を既に起動中のスケジューラーへ反映する際は再起動する。
