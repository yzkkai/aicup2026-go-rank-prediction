# AI CUP 2026 秋季圍棋競賽，競賽二：從棋譜預測玩家棋力（TEAM_12302）

這是 TEAM_12302 參加 AI CUP 2026 秋季圍棋競賽「競賽二：從圍棋棋譜預測玩家棋力等級」的完整程式碼。

比賽的題目是：給一位玩家同一種顏色的 5、10、15 或 20 盤棋譜，猜出他的棋力等級。等級由低到高共 10 級：D、C、B、A、1D、2D、3D、4D、5D、6D。猜中得 1 分，差一級得 e⁻¹ 分（約 0.37），差兩級以上得 0 分。

我們最後提交的檔案是 `aenplus-1e00.csv`，Public 排行榜分數 0.7622032，Private 排行榜分數 0.7345608（第 25 名）。

## 方法簡介

我們借用 KataGo 公開的 HumanSL 模型（`b18c384nbt-humanv0.ckpt`，v1.15.0）。HumanSL 能模仿指定棋力的人類棋手下棋，我們讓它分別扮演 10 級、3 級、2 段、6 段四種棋手，對棋譜的每一手算出「這種棋手下出這一手的機率」，再從這些數字推測玩家的等級。整個過程不修改 HumanSL 的權重。

這些逐手的數字餵給三個模型，每個模型各自輸出 10 個等級的機率：

1. LightGBM 模型（程式裡叫 `LGB_end`）：把每盤棋分成開局、中盤、官子三段，統計各段的平均機率等數字，再加上 6 個描述終局的特徵（例如輸定之後還繼續下的比例）。
2. 似然曲線模型（`M1_hd`）：把整盤棋在四種棋力下的總機率排成一條曲線，看玩家最像哪個棋力，再加上是否讓先的資訊。用邏輯斯迴歸訓練。
3. 逐手證據網路（`AEN+`）：一個小型神經網路，把每一手都當成支持某些等級的證據，再把一盤棋、一整題的證據加總。它的訓練資料擴充到每位玩家最多 40 盤。

最後把三個模型的機率依 0.2、0.3、0.5 的權重相乘合併，再挑「期望得分最高」的等級作答。因為差一級還有部分分數，這比直接挑機率最高的等級更划算。

## 安裝

需要 Python 3.12 與一張 NVIDIA GPU（我們用 11 GB 顯示記憶體的 RTX 2080 Ti 與 GTX 1080 Ti）。開發環境是 Ubuntu 24.04。

```bash
# 1. 建立虛擬環境，依機器的 CUDA 版本安裝 PyTorch
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. 安裝其餘套件
pip install -r requirements.txt

# 3. 下載 KataGo 的程式碼（固定在 commit d91ea855）與 HumanSL 權重
bash scripts/fetch_katago.sh
```

## 從頭重現提交檔

先把官方資料放好：10 個訓練檔 `train_<等級>.csv` 放在 `data/training/`，官方測試集放在 `data/tests/rank/tests/`。

我們切分訓練與驗證玩家的結果已經放在倉庫裡（只有玩家 ID，不含棋譜），用同一份切分就能得到一樣的結果：

- `data/val/heldout_players.txt`：不參與訓練的 800 位保留玩家。
- `data/val/rank_folds.parquet`：其餘玩家分成 5 折交叉驗證的編號。
- `data/val/rank_players.csv`、`data/val/rank_answers.csv`：驗證題用到的玩家與答案。

接著依序執行下面的指令。`$N` 和 `$STORE` 是放中間檔案的資料夾，請換成自己的路徑。

```bash
export PYTHONPATH=src
N=/path/to/rank_v2_s1
STORE=/path/to/aen_store

# 0. 把 10 個官方 CSV 依 1D..6D、A、B、C、D 的順序串成 data/train.parquet
#    （第一次讀取時，src/aicup/store.py 會自動建立 data/cache/ 下的快取）
python -c "import pandas as pd; pd.concat([pd.read_csv(f'data/training/train_{r}.csv') for r in ['1D','2D','3D','4D','5D','6D','A','B','C','D']], ignore_index=True).to_parquet('data/train.parquet')"

# 1. 用保留玩家重建驗證題（驗證題內含棋譜，所以不放進倉庫）
#    make_val.py 也會讀子題一用的 data/val/pid_candidates.csv（不在本倉庫）；
#    如果只需要 5 折切分，直接用倉庫附的 rank_folds.parquet 即可。
python scripts/make_val.py --rank-only

# 2. 列出要處理的訓練與測試對局，用 HumanSL 逐手算出特徵
python scripts/train_rank.py spec --out runs/rank_full/games.parquet
python scripts/make_test_spec.py --tests data/tests/rank/tests --out runs/rank_v2/test_games.parquet
python scripts/extract_v2.py --games runs/rank_full/games.parquet --profiles rank_10k,rank_3k,rank_2d,rank_6d --ply-step 1 --out $N/train_s1 --workers 6
python scripts/extract_v2.py --games runs/rank_v2/test_games.parquet --profiles rank_10k,rank_3k,rank_2d,rank_6d --ply-step 1 --out $N/test --workers 6

# 3. 整理成每盤棋的統計特徵與終局特徵，訓練 LightGBM 與似然曲線模型
python scripts/v2_to_a.py --parts $N/train_s1 --games runs/rank_full/games.parquet --out $N/a_rows
python scripts/v2_to_a.py --parts $N/test --games runs/rank_v2/test_games.parquet --out $N/test_a_rows
python scripts/end_cols.py --v2 $N/train_s1 --games runs/rank_full/games.parquet --out $N/end_train.parquet
python scripts/end_cols.py --v2 $N/test --games runs/rank_v2/test_games.parquet --out $N/end_test.parquet

python scripts/train_rank.py cv --shards $N/a_rows --extra $N/end_train.parquet --heads lgb --m1 --m1-hd --out runs/rank_v2/cv_s1_end.json --oof-out $N/oof_s1_end.parquet --val-out $N/val_s1_end.parquet
python scripts/train_rank.py refit --shards $N/a_rows --extra $N/end_train.parquet --head lgb --out runs/rank_v2/head_lgbend_s1.pkl
python scripts/train_rank.py refit --shards $N/a_rows --head m1 --m1-hd --out runs/rank_v2/head_m1hd_s1.pkl

# 4. 建立逐手證據網路的資料庫，並把每位玩家的訓練棋譜擴充到最多 40 盤
#    （擴充的對局每三手取一手，省下約三分之二的 GPU 時間）
python scripts/aen_store.py fit-basis --v2 $N/train_s1 --games runs/rank_full/games.parquet --out $STORE/basis.npz
python scripts/aen_store.py build --v2 $N/train_s1 --games runs/rank_full/games.parquet --basis $STORE/basis.npz --out $STORE/train
python scripts/aen_store.py build --v2 $N/test --games runs/rank_v2/test_games.parquet --basis $STORE/basis.npz --out $STORE/test

python scripts/make_plus_spec.py --store-spec runs/rank_full/games.parquet --train data/cache/train.parquet --cap 40 --out runs/rank_plus/tier1_cap40.parquet
python scripts/make_plus_spec.py --combine --store-spec runs/rank_full/games.parquet --tiers runs/rank_plus/tier1_cap40.parquet --out runs/rank_plus/games_plus.parquet
python scripts/extract_v2.py --games runs/rank_plus/tier1_cap40.parquet --profiles rank_10k,rank_3k,rank_2d,rank_6d --ply-step 3 --out $N/plus_t1 --workers 6
python scripts/aen_store.py append --old $STORE/train --v2 $N/plus_t1 --games runs/rank_plus/games_plus.parquet --out $STORE/train_plus

# 5. 訓練 15 個逐手證據網路（5 折 × 3 個隨機種子），合併三個模型，產生提交檔
python scripts/train_aen.py train --store $STORE/train_plus --oof $N/oof_s1_end.parquet --arm t0t1 --epochs 20 --seeds 0,1,2 --out $N/aen/cv_t0t1_plus
python scripts/train_aen.py head --cv $N/aen/cv_t0t1_plus --out runs/rank_v2/head_aenplus.pkl
python scripts/train_aen.py test --store $STORE/test --cv $N/aen/cv_t0t1_plus --out $N/aen/plus_test_gv.parquet --device cuda:0

python scripts/train_rank.py blend \
  --heads runs/rank_v2/head_lgbend_s1.pkl,runs/rank_v2/head_m1hd_s1.pkl,runs/rank_v2/head_aenplus.pkl \
  --weights 0.2,0.3,0.5 \
  --out runs/rank_v2/head_blend_s1_aenplus.pkl

python scripts/predict_rank.py \
  --tests data/tests/rank/tests \
  --weights runs/rank_v2/head_blend_s1_aenplus.pkl \
  --rows $N/test_a_rows \
  --extra $N/end_test.parquet \
  --aen-vectors $N/aen/plus_test_gv.parquet \
  --out runs/rank_v2/submission_rank_s1_aenplus.csv
```

最後一步輸出的 `submission_rank_s1_aenplus.csv` 有 800 列，就是我們上傳的 `aenplus-1e00.csv`。

## 執行測試

```bash
.venv/bin/python -m pytest tests -q -k "not e0"
```

少數測試需要比賽資料、GPU 或沒有放進倉庫的實驗腳本，缺少時會自動跳過。

## 各個檔案在做什麼

`scripts/` 是依步驟執行的腳本：

| 腳本 | 做什麼 | 讀入 | 產出 |
|---|---|---|---|
| `make_val.py` | 建立驗證題與 5 折切分 | `data/train.parquet`、保留玩家清單 | `rank_queries.csv`、`rank_folds.parquet` |
| `train_rank.py spec` / `make_test_spec.py` | 列出要處理的訓練與測試對局 | 訓練資料、官方測試集 | 對局清單 `.parquet` |
| `extract_v2.py` | 用 HumanSL 逐手算特徵（需要 GPU） | 對局清單、HumanSL 權重 | 每手的特徵 `pos-*.parquet`、`emb-*.npy` |
| `v2_to_a.py` / `end_cols.py` | 整理成每盤棋的統計特徵與 6 個終局特徵 | 逐手特徵 | `a_rows/`、`end_*.parquet` |
| `train_rank.py cv/refit/blend` | 訓練 LightGBM 與似然曲線模型，並合併三個模型 | 每盤棋的特徵 | `head_*.pkl` |
| `aen_store.py` | 建立逐手證據網路用的資料庫（含 PCA 降維） | 逐手特徵 | `aen_store/` |
| `make_plus_spec.py` | 挑出擴充用的對局（每人補到最多 40 盤） | 對局清單、訓練資料 | `tier1_cap40.parquet`、`games_plus.parquet` |
| `train_aen.py` | 訓練 15 個逐手證據網路並對測試集推論 | `aen_store/`、交叉驗證結果 | `head_aenplus.pkl`、測試集向量 |
| `accept.py` | 判斷一個新版本是否真的比較好（事前定好的統計檢定） | 新舊版本在各資料集上的分數差 | `ACCEPT` 或 `REJECT` |
| `predict_rank.py` | 產生最終提交檔 | 官方測試集、模型、測試集特徵 | 800 列的提交檔 |

`src/aicup/` 是腳本共用的程式庫：

| 模組 | 做什麼 |
|---|---|
| `sgf.py`、`board.py`、`store.py` | 讀 SGF 棋譜、重播棋盤、快取落子序列 |
| `humansl.py` | 載入 HumanSL，設定日本規則貼目（互先 6.5 目、讓先 0.5 目），取出模型內部的特徵 |
| `v2.py`、`v2rows.py`、`v2feat.py` | 逐手特徵的計算與儲存，並整理成每盤棋的統計欄位 |
| `endgame.py` | 終局特徵 |
| `aggregate.py` | LightGBM 模型、從訓練玩家模擬題目、各等級與局數的平衡權重 |
| `m1.py` | 似然曲線模型 |
| `aenstore.py`、`aen.py` | 逐手證據網路的資料庫與網路本身 |
| `stack.py`、`metrics.py` | 合併三個模型、官方計分、期望得分解碼 |

## 外部資源與生成式 AI 揭露

- KataGo HumanSL 權重（`b18c384nbt-humanv0.ckpt`，v1.15.0，MIT 授權）：<https://github.com/lightvector/KataGo/releases/tag/v1.15.0>
- LightGBM（v4.7.0，MIT 授權）：<https://github.com/microsoft/LightGBM>
- 生成式 AI 使用揭露：本專案的程式碼全部由生成式 AI（Anthropic 的 Claude，透過 Claude Code）撰寫，實驗方向的討論與文件撰寫也使用了生成式 AI。我們負責決定實驗方向、檢查結果與上傳提交檔；所有驗證數據與最終提交結果皆經程式實測與人工檢查確認。
