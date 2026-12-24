# winner_rank 本番運用（E:\uma）

> 現在の既定本番モデルは収支重視の `diverse_rank` です。最新手順は [収支重視本番運用.md](収支重視本番運用.md) を参照してください。
> 本書は `--model winner_rank` を明示して利用する旧本番モデルの記録です。以下の既定モデルに関する説明は導入当時のものです。

## 通常のコマンド

`predict_model.py` と `schedule_bets.py` の既定モデルは **winner_rank**。
既存の起動方法で、学習・予想・最新オッズからの購入判断に利用する。

```powershell
# 学習のみ（既定は2015〜2026年）
python predict_model.py --train

# 保存済みモデルで予想。保存単勝オッズがなければJRAから取得
python predict_model.py --predict-only

# 市場オッズを取得し直して予想
python predict_model.py --predict-only --refresh-odds

# 当日の取得・予想一括
run_daily_predictions.bat

# 通知のみ
python schedule_bets.py

# 通常の自動購入
python schedule_bets.py --auto-bet
```

winner_rankは全出走馬の単勝オッズを入力に使う。**オッズ未公開の段階では予想できない**。
公開後に予想コマンドを実行する。オッズ不足のまま一様確率などを出力する処理はない。
通知・購入時には発走前の最新オッズを取得して確率を再計算し、予想CSVも更新する。

`suggest_bets.py` でも、winner_rankで作成した予想は保存オッズが更新されたら再計算する。
組み合わせ馬券にはwinner_rankの2着・3着較正を使う。

## 学習データの期間

本番に不足していた2023〜2025年の8,261ファイルを検証環境から補完した。
既存の学習CSVは上書きしていない。

- 木の学習開始は既定2015年、学習上限は既定2026年。
- 学習上限の前年で深さ・学習回数を選択し、上限年で確率と2〜3着分布を較正する。
- 最終モデルは指定範囲の全データで学習し直す。
- `CSV_past` の2026年の確定データも既定で学習する。現在は取得済みの10月10日分までが対象。
- 騎手・調教師の結果に依存した当年のターゲット符号化、今回の着順・タイム・指数・通算集計は使わない。

```powershell
# 学習期間を明示
python predict_model.py --train --min-year 2015 --train-through 2026 --workers 4

# 2025年までの検証用モデルを作る場合の明示指定
python predict_model.py --train --train-through 2025

# CPUで学習
python predict_model.py --train --device cpu
```

学習用特徴量は `models/winner_rank/cache/` にキャッシュする。
CSVと実装の署名が一致するときだけ再利用する。
学習が完了したモデルは `models/winner_rank/versions/` に保存し、
完全なモデル一式を検証後に `current.json` を原子的に切り替える。
再学習中も、読み込み済みのモデルは一貫したモデル・較正情報を使用できる。

2026年対応で不足していた10月10日の24レースを追加し、2026年CSVは2,688件。
そのうち有効な2,369レース・32,716頭が今回の学習に入った。
2025年でモデル選択、2026年で確率を較正し、最終モデルを2015〜2026年で学習した。
今回の較正係数は `[1.0219017264323471, 0.0]`。一着確率については木の補正量の重みが0と選ばれ、
市場確率の較正を主体とした予測となった。2〜3着の分布も2026年データで較正している。
2026年が学習・調整対象に入ったので、従来の2026年検証成績を新しい本番モデルの独立検証値には使わない。

学習後にすでに起動しているスケジューラへ新モデルを反映するときは、通常の再起動で読み込む。

## CSVの互換性

### 出馬表とオッズ

従来の `CSV_predict/horse_racing_data_yyppkkddrr.csv` をそのまま使う。
`fetch_odds.py` のオッズCSV、予想CSVへのオッズ列追記も従来形式。
枠連は発売されている場合に取得し、小頭数など非発売の場合は必須にはしない。
取消・除外が明示された馬は予想対象から外す。単なるオッズ欠落を取消と見なすことはしない。

### 予想CSV

ファイル名は従来と同じ:

```text
predictions/pred_2026_第4回東京3日目_1R.csv
predictions/_all_predictions.csv
```

レースごとのCSVは、従来と同じ15列・同じ列順・UTF-8 BOM付き:

```text
開催日,競馬場,レース番号,URLコード,枠番,馬番,馬名,騎手,スコア,1着確率,2着以内確率,3着以内確率,1着_順位,2着以内_順位,3着以内_順位
```

`_all_predictions.csv` は従来と同じ先頭12列（順位3列を含まない）。
`fetch_odds.py` によって付く `単勝オッズ,複勝オッズ下限,複勝オッズ上限,オッズ取得時刻` の任意4列も使用できる。
予想CSVへモデル専用の列は追加しない。

モデル識別・2〜3着の較正・使用オッズは、CSVと別の
`predictions/.model_metadata/<10桁レースコード>.json` に保存する。
この補助情報は `suggest_bets.py` が自動で読み込む。
予想CSVを外部へ移して買い目を計算する場合は、この補助フォルダも一緒に移す。

`スコア` は市場とモデルを較正した強さ（softmax前）、確率は0〜1、順位は降順の同順位最小値。
同じ馬について `1着確率 <= 2着以内確率 <= 3着以内確率`、レース内の合計は1・2・3となる。
障害レースは対象外。
対象外レースの古い予想CSVがある場合は `predictions/.excluded/` に退避し、集約CSVに混在させない。

### 買い目と購入記録

`suggestions/suggested_bets.csv` の列名、買い目の `="1-2"` 形式、式別名、
Discord／IPATの `bets` 形式は従来のまま。
通知記録には追加の追跡情報として `model` と `model_sha256` を保存する。
購入額・通知タイミング・購入条件は本番の現行設定を使う。
購入条件が検証環境と異なる場合、検証時の127.54%と同条件の成績にはならない。

## 通信なしの確認と単一レース

```powershell
python predict_model.py --predict-only --no-fetch-odds
python predict_model.py --predict-only --race-code 2605040301 --no-fetch-odds

# 導入時に用意した過去レースの検証データ。現在の予想は上書きしない
python predict_model.py --predict-only --input-dir models/winner_rank/deployment_check/CSV_predict --odds-dir models/winner_rank/deployment_check/odds --output-dir models/winner_rank/deployment_check/actual_predictions --no-fetch-odds
```

`--date YYYYMMDD`、`--input-dir`、`--odds-dir`、`--output-dir`、`--model-dir` も指定可能。
予想する全レースの入力とオッズを確認してからCSVを書き出す。

## 旧モデルの明示指定

```powershell
python predict_model.py --model legacy --predict-only
python predict_model.py --model legacy --train
python schedule_bets.py --model legacy
```

旧モデルのモデルファイルは従来の `models/` 直下、新モデルは `models/winner_rank/`。
旧モデルの既存コード・追加オプションは `--model legacy` で利用する。

## 導入時の記録

以下は最初に2025年学習版を導入した時点の記録。現在の本番モデルは上記の2026年学習版。

本番ディレクトリで実際に2015〜2025年の再学習を実行した。
生成された木モデルのSHA-256と一着確率の較正係数は、検証済みwinner_rankと完全一致した。
2〜3着の較正に伴う実数誤差を含め、過去3レースの予測確率の最大差は約4.2e-13、
検証時の購入条件を適用した買い目は一致した。

2026年10月24日の公開オッズを取得して35平地レース・457頭の本番予想CSVを出力した。
既存の障害レース予想は `.excluded/` に退避し、集約CSVは平地レースだけを含む。
`suggest_bets.py` の既存形式でも候補CSVを出力できることを確認した。
全109テストと、本番予想CSV・補助情報・集約CSVの整合性検証が成功している。
検証記録は `models/winner_rank/deployment_validation.json`。

`models/winner_rank/deployment_manifest.json` にバックアップ先・不足CSV補完数・導入元モデル署名を記録した。
変更前ソースのバックアップは `models/winner_rank_deployment_backup_20261024_072634/`。
導入時の比較用モデルは2025年まで学習した検証済みの `winner_rank`。
`deployment_check/expected.json` には検証環境で得た確率・買い目を保存している。

```powershell
python -X utf8 -W ignore -m unittest discover -s tests -t .
python -m verification.validate_winner_rank_deployment
```

## 1レースの処理時間

実測値と締切25秒前開始の検討は [予測処理時間計測_20261024.md](予測処理時間計測_20261024.md) を参照。
`schedule_bets.py` のログと `suggestions/discord_state/<race_id>.json` の `timings` に、
オッズ取得・予測／CSV・買い目生成・実投票の時間を保存する。
実投票時は `vote_seconds` に共有セッションの待ち・再ログイン・通信も含み、
`ipat_requests` にその購入で使ったCGI名と秒数だけを記録する。認証情報・送信内容は記録しない。

```powershell
# 公開オッズを取得して計測。実投票・IPATログイン・Discord送信はしない
python -m verification.benchmark_prediction_latency --repeats 3
```
