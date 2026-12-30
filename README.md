---
type: experiment
exp_id: "EXP-001"
title: "TS-SFA: Semantic-Guided Dual-Axis FiLM Forecasting Autoencoder với 64-Centroid LLM–CLIP Semantic Bank cho TSAD"
status: in_progress
created_at: 2026-12-29
source_papers:
  - "[[2022_Wong_AER]]"
  - "[[2024_Wang_FCVAE]]"
  - "[[2026_Guo_MSCAD]]"
  - "[[2026_Ozer_STREAMVAE]]"
---

# EXP-001: TS-SFA: Semantic-Guided Dual-Axis FiLM Forecasting Autoencoder với 64-Centroid LLM–CLIP Semantic Bank cho TSAD

> **Active Scope Update (2026-12-30):** Phạm vi đánh giá chính và bảng tổng hợp chuẩn [`exp_001_ts_sfa_results.xlsx`](exp_001_ts_sfa_results.xlsx) chỉ giữ **2 tập có captioning (`SMD`, `PSM`)** theo luồng **Direct Plot → VLM → CLIP** trên cả **5 backbones** (`STREAM-VAE`, `ConvTSAE Recon`, `ConvTSAE Forecast`, `MSCAD`, `CrossAD`), dùng **tên phương pháp tường minh** (không dùng mã nội bộ `A0/A1/A2/A3/A4`). Code K-Means cluster bank và log lịch sử `MSL`/`SMAP` vẫn được giữ nguyên trong repo để tham khảo, **không nằm trong bảng kết quả**.

## Thông tin từ Backlog
- **Nguồn:** [[2022_Wong_AER]], [[2024_Wang_FCVAE]], [[2026_Ozer_STREAMVAE]], [[2026_Guo_MSCAD]] | **Concepts:** [[Identity Shortcut]], [[Joint Reconstruction-Forecasting]], [[Conditional VAE]], [[Reconstruction Error]], [[VUS-PR]], [[PCA Error]]
- **Giả thuyết:** Trong Time-Series Anomaly Detection (TSAD), bơm ngữ nghĩa trực tiếp từ cửa sổ $X$ hiện tại vào bottleneck của Reconstruction AE tạo đường tắt `Identity Shortcut` (Decoder nhận thông tin anomaly từ nhánh text và tái tạo mượt luôn bất thường). Chuyển bài toán sang Multi-Step Forecasting ($X_{t-L:t} \to \hat{X}_{t:t+H}$) triệt tiêu tận gốc rò rỉ này vì cả Encoder lẫn mọi nhánh điều kiện đều chỉ thấy $X_{\text{past}}$ và mù hoàn toàn với $X_{\text{future}}$. Kế thừa cơ chế `ModifiedSFA` + `AdaptiveFusion` từ `tools/Modified-SFA-main/` — tách điều biến FiLM theo hai trục từ embedding CLIP $e \in \mathbb{R}^{512}$: trục kênh (`proj_channel` $\to 2C$ cho $\gamma_c, \beta_c$) và trục thời gian/không gian (`proj_spatial` $\to 2T'$ hoặc $2HW$ cho $\gamma_t, \beta_t$), trộn qua gate `Sigmoid(Conv1x1)` kèm residual `fused + z`, đồng thời nâng cấp **L2-normalize** trên đầu ra `CLIPTextEncoder` và **zero-init** lớp `Linear` cuối để tại step 0 mô hình giữ nguyên hành vi base AE — kết hợp **64-Cluster Centroid Text-LLM $\to$ Frozen CLIP Semantic Bank** $E_{\text{bank}} \in \mathbb{R}^{64 \times 512}$ xây duy nhất trên tập train normal, sẽ giúp Forecasting AE phân biệt operating regime tốt hơn và cải thiện `VUS-PR` / `AUPRC` vượt `Base Forecasting AE`, `Numeric-Stats SFA`, cùng các baseline đã tái lập (`Vanilla-AE 0.4706`, `STREAM-VAE causal 0.4081`, `PCA-Error 0.3675` trên `SMD`). *Lưu ý chẩn đoán (post-`proposal-eval` Mode B):* trên thiết lập per-entity `SMD`, bank rank-64 có rủi ro **Rank-64 Linear Isomorphism** so với random bank và trục `2T'` từ caption tổng quát dễ thiếu tọa độ pha (`phase blindness`); vì vậy `EXP-001` coi per-entity `SMD` là fast diagnostic probe (kèm tùy chọn **Cross-Modal Alignment Loss** $1 - \cos(\text{proj}(z_{\text{pool}}), e)$ và probe **Shared-Bank cross-machine**) đồng thời kiểm chứng trực tiếp `2T'` có mang lại lợi ích vượt `2C`-only hay không.
- **Thiết kế PoC:** **Protocol chung đã khóa (`eval_stride=1`):** Dùng **1D-Conv Forecasting AE** làm backbone `A0` giữ latent 3D $z \in \mathbb{R}^{B \times C \times T'}$ (khớp trực tiếp `TS-ModifiedSFA` + `AdaptiveFusion1D`), `eval_stride=1`, **causal multi-step error aggregation** (tại timestamp $t$, lấy trung bình MSE từ các cửa sổ quá khứ dự báo tới $t$, tuyệt đối không peek tương lai). Chạy trên bộ **3 máy `SMD` cân bằng độ khó** tại `data/SMD_entities/` (`machine-1-1` trung bình `0.509`, `machine-1-2` khó `0.230`, `machine-2-1` khó/đoạn dài `0.199`; thay `machine-1-6` quá dễ `0.779`), `seed=42`, `win_size=100`, horizon $H \in \{16, 32\}$. **Stage 0a (0-LLM Gate — ~5–10 phút, chạy trước khi gọi LLM):** Chạy `A0 (1D-Conv Forecasting AE)` + 3 baseline tối giản (`Persistence / Last-Value`, `DLinear Forecaster`, và 0-train `K-Means(64) Distance` làm confounder control) đối chiếu với `Vanilla-AE` đã lưu. Nếu `A0` tụt sâu so với `Vanilla-AE` trên anomaly dài (*collective anomaly error decay*), chuyển loss sang **Joint Reconstruction–Forecasting** kiểu `AER` trước khi gắn LLM/CLIP. **Stage 0b (4 biến thể có kiểm soát + vá K-Means):** Pipeline offline 1 lần: fit `MiniBatchKMeans(K=64)` trên **không gian nén PCA/Summary (~20–32 chiều, train-only z-score)** thay vì 3,800 chiều raw $\to$ xuất Compact Numeric Digest (Top-3 PCA downsampled 20 điểm + `slope, std, dominant_period, active_channels, mean_abs_corr`) $\to$ gọi Text-LLM (`Gemini Flash` API hoặc `Qwen2.5-7B`, `temperature=0.0`, $\le 40$ từ/câu) sinh `captions.json` $\to$ encode bằng frozen `CLIPTextEncoder` (`openai/clip-vit-base-patch16`, thêm L2-norm) lưu `E_bank (64, 512)`. Khi train/test (0 ms LLM overhead): $e = \text{softmax}(-d(X_{\text{past}}, \mu_k)/\tau) E_{\text{bank}} \to \text{TS-ModifiedSFA}(z, e)$ (cả `proj_channel` và `proj_temporal` chiếu từ $e$, zero-init lớp cuối, trộn qua `AdaptiveFusion1D` với `Conv1d(2C, C, 1)`). So sánh **4 biến thể cùng `seed=42`**: (1) `A0`: Base 1D-Conv Forecasting AE; (2) `A1a`: Capacity Control (`Random Orthogonal E_bank`); (3) `A1b`: Numeric Control (vector thống kê số trực tiếp qua `TS-ModifiedSFA`); (4) `A2`: Full `TS-SFA` (Text-LLM $\to$ CLIP `E_bank` + `AdaptiveFusion1D`). Log $\|\gamma_c\|, \|\beta_c\|, \|\gamma_t\|, \|\beta_t\|, \bar{\alpha}$ và **normalized routing entropy** $H(w)/\log(64)$ mỗi epoch; chạy thêm ablation nhanh `channel-only (2C)` vs `temporal-only (2T')` vs `AdaptiveFusion1D`, cộng tùy chọn `A2+align` (thêm Cross-Modal Alignment Loss) và probe **Shared-Bank cross-machine**. **Stage 1 (Full Benchmark — chỉ chạy khi Stage 0 đạt Go):** Mở rộng lên full **`SMD` 28/28 máy** (`seed=42` so 1–1 với `REPRO-2026_Ozer_STREAMVAE`: `Vanilla-AE 0.4706`, `STREAM-VAE causal 0.4081 / acausal 0.4919`, `DVGCRN 0.3677`, `PCA-Error 0.3675`, rồi 3 seeds `[42, 2024, 123]`), tùy chọn đối chiếu **`TSB-AD-M/MSL` 14/14 chuỗi** (`seed=2026`) với `MSCAD (0.6365)`, và ablation đổi `captions.json` từ Text-LLM sang VLM 2-Panel Plot.
- **Datasets:** SMD (Stage 0: 3 machines -> Stage 1: 28/28), TSB-AD-M/MSL (Stage 1 optional, 14/14) | **Metrics:** VUS-PR, VUS-ROC, AUPRC, AUROC, Best-F1 (no PA) | **Chi phí:** `Low`
- **Tiêu chí thành công:** **Go (Stage 0 $\to$ Stage 1):** Trên 3 máy `SMD` (`machine-1-1`, `machine-1-2`, `machine-2-1`, `seed=42`, `eval_stride=1`), `A2 (TS-SFA)` đạt $\Delta\text{VUS-PR} \ge +0.015$ so với `A0 (Base 1D-Conv Forecasting AE)`, đồng thời vượt **cả 3 control** (`A1a` Random Orthogonal Bank, `A1b` Numeric-Stats SFA, và 0-train `K-Means(64) Distance`) tối thiểu $+0.005$ `VUS-PR`; nhánh FiLM không collapse ($\|\gamma\|, \|\beta\| > 10^{-3}$, $\bar{\alpha} \in [0.15, 0.85]$) và K-Means routing không suy biến ($0.1 < H(w)/\log(64) < 0.95$). **Pivot:** Nếu `Stage 0a` cho thấy `A0` thua nặng `Vanilla-AE` (`> 0.08 VUS-PR`) trên anomaly dài $\to$ pivot ngay sang **Joint Reconstruction–Forecasting (`AER`)** trước khi gọi LLM; nếu `A2 > A0` nhưng `A2 \le A1a` hoặc `A2 \le A1b` $\to$ pivot thử `A2+align` (Cross-Modal Alignment Loss), **Shared-Bank cross-machine**, hoặc **VLM 2-Panel Plot** (chỉ thay `captions.json`); nếu `2T'` làm tụt điểm so với `2C`-only $\to$ bỏ nhánh temporal, giữ Channel-only FiLM. **Kill:** Nếu `A2 \le A0` và `A2 \le A1a` trên cả hai nguồn caption Text-LLM và VLM dù FiLM/routing khỏe mạnh $\to$ dừng hướng `SFA` trên bottleneck Forecasting AE và ghi kết quả âm vào `findings_ledger.md`. **Stage 1 Target:** Trên `SMD` 28/28 (`seed=42`, causal), `TS-SFA` vượt `Vanilla-AE (0.4706)` và `STREAM-VAE causal (0.4081)` về `VUS-PR` (không PA).
- **Ngày tạo:** 2026-12-29

## Cấu trúc Repository (5 Backbones × 4 Datasets)

Toàn bộ thí nghiệm `EXP-001` (`TS-SFA`) và backbone thứ 5 `CrossAD` (`EXP-002`) được tổ chức gọn gàng, độc lập và sẵn sàng tái lập:

```text
exp_001_ts_sfa/
├── config.yaml                  # Config chính (SMD, ConvTSAE, STREAM-VAE, CrossAD, DIVAD, K=64 bank)
├── requirements.txt             # Dependencies chung cho runner & export_excel.py
├── run.py                       # CLI: --backbone conv|streamvae|crossad|divad (smoke / 0a / 0b / 1)
├── run_multidataset.py          # CLI: PSM, MSL, SMAP × (STREAM-VAE, ConvTSAE, MSCAD)
├── build_semantic_bank.py       # Offline K=64 cluster digest -> LLM -> CLIP E_bank
├── raw_caption_bank.py          # Align raw VLM captions (.jsonl) per SMD machine -> CLIP
├── export_excel.py              # Xuất bảng tổng hợp exp_001_ts_sfa_results.xlsx (đọc live results/crossad_smd/)
├── src/
│   ├── sfa/                     # Mirror 1–1 tools/Modified-SFA-main/
│   │   ├── modified_sfa.py      # ModifiedSFA (3D/4D, L2-norm, zero-init, sfa_mode)
│   │   ├── fusion.py            # AdaptiveFusion (Conv1d / Conv2d gate)
│   │   ├── clip_text_encoder.py # Frozen CLIPTextEncoder (+ L2-norm & --mock-clip)
│   │   ├── ts_captioner.py      # TimeSeriesCaptioner (gemini / openai_compat / template)
│   │   └── text_guidance.py     # TextGuidance + SemanticBankGuidance
│   ├── backbones/               # Self-contained backbones của EXP-001
│   │   ├── conv_ae.py           # ConvTSAE (Recon & Forecasting H=16) + DLinearForecaster
│   │   ├── streamvae_sfa.py     # STREAM-VAE + ModifiedSFA (es_mode=val_nll, --sfa-gate-moe)
│   │   ├── crossad_sfa.py       # CrossAD (win_size=192) + zero-init ModifiedSFA
│   │   ├── divad_sfa.py         # DIVAD-GM recurrent (win_size=20) + zero-init ModifiedSFA
│   │   └── mscad_sfa.py         # MSCAD (d_model=256) + zero-init ModifiedSFA
│   └── utils/
│       ├── data_smd.py          # Train-only z-score, X_past windowing, PCA-24, numeric stats
│       └── metrics.py           # VUS-PR / VUS-ROC / AUPRC / AUROC / Best-F1 / PA-F1-best
├── captions/                    # Bundled raw VLM text captions (~2 MB, thuần text)
│   ├── SMD/                     # {train,val,test}_captions.jsonl
│   └── PSM/                     # {train,val,test}_captions.json + generate_psm_text.py
└── results/
    ├── *.json                   # 11+ JSON kết quả đã verified (SMD, PSM, MSL, SMAP)
    ├── crossad_smd/             # Kết quả CrossAD SMD archived (~88 KB, loaded live bởi export_excel.py)
    ├── banks/                   # *_k64_captions.json (*.pt CLIP banks được gitignore)
    └── logs/                    # Toàn bộ log huấn luyện
```

| File gốc (`Modified-SFA-main/`) | File trong `src/sfa/` | Điều chỉnh cho TSAD |
| :--- | :--- | :--- |
| `image_captioner.py` (`ImageCaptioner`) | [`src/sfa/ts_captioner.py`](src/sfa/ts_captioner.py) | Đọc Compact Numeric Digest (thay PNG), hỗ trợ `gemini`, `openai_compat`, `template`. |
| `clip_text_encoder.py` (`CLIPTextEncoder`) | [`src/sfa/clip_text_encoder.py`](src/sfa/clip_text_encoder.py) | Giữ nguyên khóa `.eval()`, thêm **L2-normalize** & `--mock-clip` cho smoke test. |
| `text_guidance.py` (`TextGuidance`) | [`src/sfa/text_guidance.py`](src/sfa/text_guidance.py) | Thêm `SemanticBankGuidance` tra cứu `E_bank` offline bằng soft-attention chuẩn hóa theo `dist_scale`. |
| `fusion.py` (`AdaptiveFusion`) | [`src/sfa/fusion.py`](src/sfa/fusion.py) | Hỗ trợ cả `spatial_dims=1` (`Conv1d` cho `[B, C, T']`) lẫn `spatial_dims=2` (`Conv2d` gốc cho `[B, C, H, W]`). |
| `Modified_SFA_v1.py` (`ModifiedSFA`) | [`src/sfa/modified_sfa.py`](src/sfa/modified_sfa.py) | Giữ nguyên tên `proj_channel` / `proj_spatial` & signature `forward(fmap, e)`; nhận cả 3D/4D, thêm **zero-init** & `sfa_mode`. |

## Data Setup

Raw datasets, checkpoints (`*.pth`) và precomputed CLIP banks (`*.pt`) không đẩy lên Git (đã liệt kê trong `.gitignore`). Các file text caption (`captions/SMD/` và `captions/PSM/`, `~2 MB`) đã đi kèm sẵn trong repo.

### Cấu trúc dữ liệu chuẩn (Active Scope: `SMD` + `PSM`, thuần text Direct VLM)

```text
exp_001_ts_sfa/
├── data/                         # (gitignored)
│   ├── SMD_entities/
│   │   ├── train/                # 28 files machine-*.txt (708,405 lines total)
│   │   ├── test/                 # 28 files machine-*.txt (708,420 lines total)
│   │   └── test_label/           # 28 files machine-*.txt (708,420 lines total)
│   └── PSM/
│       └── psm_raw_and_label.npz # cached train=(132481,25), test=(87841,25)
├── captions/                     # (tracked in Git, ~2 MB)
│   ├── SMD/{train,val,test}_captions.jsonl
│   └── PSM/{train,val,test}_captions.json
└── results/banks/
    └── smd_raw_vlm_clip.pt       # (gitignored; generated in ~25s on GPU via raw_caption_bank.py)
```

| Tài nguyên | Vị trí đặt khi chạy | Nguồn tải / Cách tạo |
| :--- | :--- | :--- |
| **`SMD` (28 máy)** | `data/SMD_entities/{train,test,test_label}/` | `NetManAIOps/OmniAnomaly` (`ServerMachineDataset`) hoặc `exp_001_ts_sfa_data.zip` trên Drive |
| **`PSM` (raw/cache)** | `data/PSM/psm_raw_and_label.npz` | Có sẵn trong `exp_001_ts_sfa_data.zip`, hoặc `run_multidataset.py` **tự động tải** `PSM.csv` từ zip chính thức của `decisionintelligence/CrossAD` |
| **`smd_raw_vlm_clip.pt`** | `results/banks/smd_raw_vlm_clip.pt` | Chạy `raw_caption_bank.py` (~25s trên GPU) từ `captions/SMD/` + `data/SMD_entities/` |
| **`MSL` / `SMAP`** *(archived)* | `data/{MSL,SMAP}/{train,test,test_label}.npy` | Kaggle `karweii/time-series-for-anomaly-detection` *(ngoài phạm vi bảng kết quả hiện tại)* |
| **K-Means CLIP Banks** *(archived)* | `results/banks/*.pt` | `build_semantic_bank.py` *(chỉ dùng nếu cần tái lập bảng lịch sử K-Means)* |

*(Khi clone độc lập, đặt raw data vào `exp_001_ts_sfa/data/`; khi chạy trong monorepo `TSAD_AIC`, `run.py` và `run_multidataset.py` tự fallback sang `../../data/`.)*

### Colab GPU Quick Setup (`MyDrive/exp_001_ts_sfa_data.zip`)

```bash
# 1. Mount Drive & clone code onto fast /content SSD
git clone https://github.com/phanthehoang2503/exp_001_ts_sfa.git /content/exp_001_ts_sfa
cd /content/exp_001_ts_sfa
pip install -q -r requirements.txt

# 2. Unzip Drive archive onto /content SSD & place data/ into repo
unzip -q /content/drive/MyDrive/exp_001_ts_sfa_data.zip -d /content
rm -rf /content/exp_001_ts_sfa/data
mv /content/exp_001_ts_sfa_data/data /content/exp_001_ts_sfa/data
rm -rf /content/exp_001_ts_sfa_data

# 3. Encode SMD raw VLM captions once with frozen CLIP (~25s on GPU)
python -u raw_caption_bank.py --smd-caption-dir captions/SMD --smd-entities-dir data/SMD_entities --out results/banks/smd_raw_vlm_clip.pt
```

## Lệnh chạy nhanh

```bash
# --- 1. Smoke tests ---
python -u run.py --backbone conv --stage smoke
python -u run.py --backbone streamvae --stage smoke
python -u run.py --backbone crossad --stage smoke
python -u run.py --backbone divad --stage smoke

# --- 2. SMD 28/28 — Direct VLM (no K-Means) ---
python -u run.py --backbone crossad --stage 0b --arms A0,A1b,A3,A3_temporal,A3shuf_temporal,A3curr_temporal --raw-caption-bank results/banks/smd_raw_vlm_clip.pt
python -u run.py --backbone streamvae --stage 1 --arms A0,A1b,A3,A3_temporal,A3shuf_temporal,A3curr_temporal --raw-caption-bank results/banks/smd_raw_vlm_clip.pt
python -u run.py --backbone conv --stage 1 --arms A0,A1b,A3,A3_temporal,A3shuf_temporal,A3curr_temporal --raw-caption-bank results/banks/smd_raw_vlm_clip.pt
python -u run.py --backbone divad --stage 0b --machines machine-1-1

# --- 3. PSM — Direct VLM (STREAM-VAE, ConvTSAE Recon/Forecast, MSCAD, CrossAD gap-fill) ---
python -u run_multidataset.py --datasets psm
python -u run_multidataset.py --datasets psm --backbones crossad

# --- 4. Xuất bảng tổng hợp Excel (tự đọc live JSON trong results/) ---
python -u export_excel.py
```

### Backbone `divad`

Bản PyTorch của **DIVAD-GM recurrent** (`exathlonbenchmark/divad` @ `47a0893`), dùng đúng cấu hình tác giả chạy trên `ASD` (`scripts/asd/evaluate_all_divads.sh`): cửa sổ `20`, `Conv1D(32) -> GRU(32)`, `latent=16`, prior 8 Gaussian, `beta=5`, `lr=1e-5`, `300` epoch. Toàn bộ nằm ở mục `divad:` trong `config.yaml`.

- **Vị trí nhánh text:** `[z_y, z_d]` lặp lại theo thời gian `-> ModifiedSFA -> Decoder` (zero-init, step 0 trùng `A0`).
- **Điểm số:** `endpoint_nll` (mặc định, cùng loại với `STREAM-VAE`), `endpoint_mse`, `win_mean_end`, `win_mean_center`, và 2 điểm gốc của DIVAD là `prior_nll`, `agg_post_nll`. Đổi điểm chính bằng `divad.primary_score`. Hai điểm gốc chỉ đọc `z_y` từ encoder nên text chỉ ảnh hưởng chúng qua lúc train, không qua lúc test.
- **Domain:** tác giả coi mỗi file là một domain. `run.py` train riêng từng máy nên chỉ có 1 domain, `d_loss` luôn bằng `0`: phần domain-invariant của DIVAD không hoạt động trong protocol này.
- **Bank:** cửa sổ `20` khác `100`, nên `A1a`/`A2` tạo bank riêng `*_k64_w20.pt` (cần gọi LLM lại) trừ khi truyền `--shared-bank`.

## Kết quả thực nghiệm (Results Log)

| Run | Config / Ghi chú | Metric chính | Kết luận |
| :--- | :--- | :--- | :--- |
| Smoke (CPU) | Recon + `X_past`, `machine-1-1` slice, `K=8`, 2 ep, mock CLIP | parity 3D/4D `0.00e+00`, polarity `VUS-PR=0.9362 / AUPRC=1.0000`, `norm_entropy=0.8208` (test `0.3059`, `dist_scale=18.89`), `forecasting shape=(2,8,38)`; `A0=0.8879`, `A1a=0.8912`, `A1b=0.8870`, `A2=0.8912` | **PASS** *(default Reconstruction + `X_past`, `--task forecasting` giữ sẵn)* |
| Stage 0a (`PCA-Error` / `KMeans-Dist` / `A0`) | 3 máy `SMD`, `seed=42`, `eval_stride=1`, CPU `1m30s` | Macro `VUS-PR`: `PCA-Error=0.2758`, `KMeans-Dist=0.2213`, **`A0=0.3134`** *(win_mean=`0.3243`, vs `STREAM-VAE endpoint_nll=0.3128`)* | **PASS (0-LLM Gate)** — `A0` (`95.9k` params) thắng `PCA-Error` (`+0.0376`) & `KMeans-Dist` (`+0.0921`); `H(w) ∈ [0.694, 0.877]` khỏe cả 3/3 máy! |
| Stage 0b (`A0` / `A1a` / `A1b` / `A2`) | 3 máy `SMD`, `seed=42`, `K=64`, `gemini-3.5-flash-lite` + CLIP thật (`mock=False`), CPU `11m10s` | Macro `VUS-PR`: `A0=0.3134`, `A1a=0.3233`, `A1b=0.3202`, `A2=0.3242`, `A2_ch=0.3264`, **`A2_t=0.3283`** | **`PIVOT`** — FiLM từ `X_past` thắng `A0` (`+0.0108` đến `+0.0149`), nhưng `A2 ≈ A1a` (`+0.0009`) xác nhận **Rank-64 Isomorphism**! |
| Stage 0b (`STREAM-VAE + ModifiedSFA`) | `NVIDIA A100-SXM4-40GB`, `6m`, 3 máy `SMD`, `es_mode=val_nll`, `seed=42`, `K=64` | Macro `endpoint_nll` `VUS-PR`: `ref=0.3128`, `A0=0.3271`, `A1a=0.3347`, **`A1b=0.3521`**, `A2=0.3186`, `A2_ch=0.3320`, `A2_t=0.3399` | **`KILL` (nhánh `A2` Gemini→CLIP) / `HUGE WIN` cho `val_nll` ES + `A1b` Numeric-Stats `ModifiedSFA` (`+0.0393` vs paper ref!)** |
| Stage 1 (`SMD` 28/28, `STREAM-VAE` `A0` vs `A1b`) | `A100-40GB` 2 shards song song, `seed=42`, `es_mode=val_nll` | `endpoint_nll` `VUS-PR`: `ref=0.4081`, **`A0=0.4226`**, `A1b=0.4192` (`14/28`); `Vanilla-AE` ref=`0.4706` | **`val_nll` ES fix = WIN thật (`+0.0145`!)**; `A1b` 3-máy (`+0.0250`) **tan biến trên 28/28 (`-0.0034`, tung đồng xu `14/28`)**! |
| Stage 1 (`SMD` 28/28, Shared Bank `K=64`, `STREAM-VAE` `A2` / `A2_t` / `A1a_t`) | `A100-40GB` 3 shards song song (~19m), `shared_k64.pt` (`gemini-3.5-flash-lite` + CLIP, `mock=False`, `dist_scale=11.8961`), `seed=42`, `es_mode=val_nll` | `endpoint_nll` `VUS-PR`: **`A2_temporal=0.4261`** (`wm_ctr=0.4932`), `A1a_temporal=0.4184`, `A2=0.4121` | **`A2 (AdaptiveFusion)` = `KILL` (`-0.0105` vs `A0`)**; **`A2_t` thắng `A1a_t` ở `seed=42` (`+0.0077`, `19/28`, `wilc_p=0.0337`)** |
| Stage 1 (`SMD` 28/28, Raw VLM `7,323` caps, `STREAM-VAE` `A3*` + `--sfa-gate-moe`) | `A100-40GB` 3 shards, `smd_raw_vlm_clip.pt` (GPU CLIP `23.3s`), `seed=42`, `es_mode=val_nll` | `endpoint_nll` `VUS-PR`: `A3=0.4150`, `A3_t=0.4241`, **`A3shuf_t=0.4252`**, `A3curr_t=0.4170`, `A2_t_moe=0.4221`, `A3_t_moe=0.4131` | **`A3_t ≈ A3shuf_t` (`-0.0012`, `p=0.78`) = pure CLIP regularization!** `A3curr_t` sập `-0.0070` = bắt sống text-side `Identity Shortcut`! `--sfa-gate-moe` kéo tụt điểm cả hai arm! |
| Stage 1 (`SMD` 28/28, **3-Seed `[42, 43, 44]`** `STREAM-VAE`) | `A100-40GB`, `shared_k64.pt`, `es_mode=val_nll` | `endpoint_nll` 3-seed mean: `A0=0.4197±0.0038`, `A1a_t=0.4187±0.0023`, **`A2_t=0.4224±0.0032`** | **Phán quyết 3-seed:** `A2_t` dẫn đầu nhẹ (`+0.0027` vs `A0`, `w_p=0.66`; `+0.0037` vs `A1a_t`, `w_p=0.26`) — **KHÔNG significant sau 3 seeds!** |
| Stage 1 (`SMD` 28/28, **`ConvTSAE` Recon & Forecasting `H=16`**) | `A100-40GB`, `6.2m` tổng cộng, `seed=42` | Recon `ep_mse`: `A0=0.4435`, **`A2_t=0.4480`** (`18/28`, `w_p=0.0426`!), `A3_t=0.4468`, `A3shuf_t=0.4467`, `A3curr_t=0.4476` \| Forecast `agg`: `DLinear=0.3934`, **`A0=0.4013`**, `A2_t=0.3895`, `A3_t=0.3888`, `A3shuf_t=0.3899` | Recon: **`A2_t > A0` có ý nghĩa (`w_p=0.0426`, `18/28`)**, nhưng `A3_t ≈ A3shuf_t` (`+0.0001`). Forecast: **SFA làm hại (`-0.012` vs `A0`)!** |
| Multi-Dataset (**`PSM`, `MSL`, `SMAP`** × **3 Backbones** incl. **`MSCAD d_model=256`**) | `A100-40GB`, `50.1m`, `rc=0`, `seed=42` | Best causal `VUS-PR`: `PSM`=`A1b STREAM-VAE 0.5678` (`Conv A0 0.5659`), `MSL`=`MSCAD A0 0.1730` (`SV A2 0.1647`, `SV A2_t_moe wm_end 0.1813`), `SMAP`=`MSCAD A0 0.1443` (`SV A2_t wm_end 0.1976`) | **Hiệu ứng phụ thuộc dataset & backbone:** trên `PSM` (raw VLM) & `MSCAD` thì `A3_t`/`A2_t` thua baseline; trên `SMAP` `A2_t` bùng `wm_end=+0.0727`! |

### Tổng hợp Overnight Campaign (11/11 JSONs verified, A100 runtime closed cleanly via `runtime.unassign()`)

#### 1. `SMD 28/28` — `STREAM-VAE` **3-Seed `[42, 43, 44]`** (`es_mode=val_nll`)
| Arm | `s42` | `s43` | `s44` | `endpoint_nll` Mean ± Std | `win_mean_end` Mean ± Std | `win_mean_center` Mean ± Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0` *(no SFA, `val_nll` ES)* | `0.4226` | `0.4210` | `0.4155` | `0.4197 ± 0.0038` | `0.3612 ± 0.0015` | `0.4861 ± 0.0020` |
| `A1a_temporal` *(RandOrth `2T'`)* | `0.4184` | `0.4166` | `0.4211` | `0.4187 ± 0.0023` | **`0.3647 ± 0.0027`** | `0.4893 ± 0.0039` |
| **`A2_temporal`** *(Shared Gemini→CLIP `2T'`)* | **`0.4261`** | `0.4206` | `0.4206` | **`0.4224 ± 0.0032`** | `0.3646 ± 0.0043` | **`0.4896 ± 0.0038`** |

- **Paired tests (`endpoint_nll`, 28-machine 3-seed avg / pooled 84 pairs):**
  - `A2_temporal - A0`: `mean=+0.0027`, `12/28` (`45/84`), `t_p=0.2712`, `wilc_p=0.6618` (84-pair `w_p=0.8865`) — **n.s.**
  - `A2_temporal - A1a_temporal`: `mean=+0.0037`, `16/28` (`45/84`), `t_p=0.3710`, `wilc_p=0.2642` (84-pair `w_p=0.3421`) — **n.s.** *(tín hiệu `p=0.0337` ở `seed=42` bị pha loãng ở `seed=44`!)*

#### 2. `SMD 28/28` — `STREAM-VAE` Full 11-Arm (`seed=42`)
| Arm | `ep_nll` `VUS-PR` | `AUPRC` | `Best-F1` | `wm_end` | `wm_ctr` *(acausal)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`A2_temporal`** *(Shared Gemini→CLIP `2T'`)* | **`0.4261`** | **`0.4394`** | **`0.4976`** | **`0.3693`** | `0.4932` |
| `A3shuf_temporal` *(Raw VLM shuffled `2T'`)* | `0.4252` | `0.4382` | `0.4970` | `0.3654` | `0.4919` |
| `A3_temporal` *(Raw VLM causal `2T'`)* | `0.4241` | `0.4371` | `0.4967` | `0.3644` | `0.4895` |
| `A0` *(`val_nll` ES fix)* | `0.4226` | `0.4351` | `0.4955` | `0.3612` | `0.4872` |
| `A2_temporal_moe` *(`--sfa-gate-moe`)* | `0.4221` | `0.4356` | `0.4874` | `0.3679` | **`0.4935`** |
| `A1b` *(Numeric-Stats `AdaptiveFusion`)* | `0.4192` | `0.4318` | `0.4852` | `0.3584` | `0.4840` |
| `A1a_temporal` *(Shared RandOrth `2T'`)* | `0.4184` | `0.4311` | `0.4885` | `0.3663` | `0.4926` |
| `A3curr_temporal` *(Raw VLM **acausal** `2T'`)* | `0.4170` | `0.4295` | `0.4856` | `0.3639` | `0.4904` |
| `A3` *(Raw VLM `AdaptiveFusion`)* | `0.4150` | `0.4275` | `0.4835` | `0.3660` | `0.4923` |
| `A3_temporal_moe` *(`--sfa-gate-moe`)* | `0.4131` | `0.4255` | `0.4815` | `0.3591` | `0.4840` |
| `A2` *(Shared Gemini→CLIP `AdaptiveFusion`)* | `0.4121` | `0.4249` | `0.4776` | `0.3581` | `0.4816` |

#### 3. `SMD 28/28` — `ConvTSAE` Reconstruction & Forecasting `H=16` (`seed=42`)
- **Recon (`endpoint_mse` / `win_mean` `VUS-PR`):** `A0=0.4435/0.3555`, **`A2_temporal=0.4480/0.3601`** (`+0.0045`, `18/28`, **`wilc_p=0.0426`**!), `A3_temporal=0.4468/0.3581` (`w_p=0.0505`), `A3shuf_temporal=0.4467/0.3582` (`A3_t - A3shuf_t = +0.0001`, `p=0.73`), `A3curr_temporal=0.4476/0.3588`.
- **Forecasting `H=16` (`agg` / `step1` `VUS-PR`):** `DLinear=0.3934/0.3692`, **`A0=0.4013/0.4049`**, `A2_temporal=0.3895/0.3912` (`-0.0119` vs `A0`), `A3_temporal=0.3888/0.3932` (`-0.0125`), `A3shuf_temporal=0.3899/0.3943`.

#### 4. Multi-Dataset Matrix (`PSM`, `MSL`, `SMAP`, primary causal `VUS-PR`, `seed=42`)
| Dataset (`PCA-Error`) | Backbone | `A0` | `A1b` / `A1a_t` | `A2` / `A3` | **`A2_t` / `A3_t`** | `A3shuf_t` | `A3curr_t` | `*_t_moe` | Extra |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`PSM`** *(`0.5423`, raw VLM)* | `STREAM-VAE` | `0.5355` | **`0.5678`** *(A1b)* | `0.5544` | `0.5449` | `0.5504` | `0.5548` | `0.5378` | — |
| `PSM` | `ConvTSAE_recon` | **`0.5659`** | — | — | `0.5276` | `0.5341` | `0.5264` | — | — |
| `PSM` | `ConvTSAE_fcst` | **`0.5585`** | — | — | `0.5463` | `0.5415` | — | — | `DLinear=0.4004` |
| `PSM` | `MSCAD` *(256)* | `0.4262` | — | — | `0.4003` | **`0.4406`** *(ep3)* | `0.4154` | — | `ctr A0=0.4431` |
| **`MSL`** *(`0.1539`, K=64 bank)* | `STREAM-VAE` | `0.1533` | `0.1465` / `0.1539` | **`0.1647`** | `0.1521` | — | — | `0.1587` | `moe wm_end=0.1813` |
| `MSL` | `ConvTSAE_recon` | `0.1424` | `0.1431` *(A1a_t)* | — | `0.1431` | — | — | — | — |
| `MSL` | `ConvTSAE_fcst` | `0.1592` | `0.1578` *(A1a_t)* | — | `0.1527` | — | — | — | **`DLinear=0.1640`** |
| `MSL` | `MSCAD` *(256)* | **`0.1730`** | `0.1680` *(A1a_t)* | — | `0.1700` | — | — | — | `avg A0=0.1994` |
| **`SMAP`** *(`0.1124`, K=64 bank)* | `STREAM-VAE` | `0.1036` | `0.1001` / **`0.1343`** | `0.1152` | `0.1307` | — | — | `0.1010` | **`A2_t wm_end=0.1976`** |
| `SMAP` | `ConvTSAE_recon` | **`0.1098`** | `0.1087` *(A1a_t)* | — | `0.1085` | — | — | — | — |
| `SMAP` | `ConvTSAE_fcst` | `0.1400` | `0.1380` *(A1a_t)* | — | **`0.1410`** | — | — | — | `DLinear=0.1335` |
| `SMAP` | `MSCAD` *(256)* | **`0.1443`** | `0.1416` *(A1a_t)* | — | `0.1437` | — | — | — | `avg A0=0.1549` |

#### Kết luận cuối cùng (`EXP-001` Complete Verdict)
1. **Bản vá có ý nghĩa thực sự lớn nhất:** **`val_nll` EarlyStopping trên `STREAM-VAE`** (`0.4081 → 0.4197 ± 0.0038`, **`+0.0116` 3-seed avg**, `ep≤4` giảm `7/28 → 0–1/28`).
2. **Giả thuyết "LLM→CLIP text semantics cải thiện TSAD đáng kể qua FiLM": `NEGATIVE / MIXED (NO CONSISTENT CAUSAL GAIN)`:**
   - Trên **`SMD 28/28`**, **`A3_temporal ≈ A3shuf_temporal`** trên cả `STREAM-VAE` (`0.4241 vs 0.4252`) lẫn `ConvTSAE_recon` (`0.4468 vs 0.4467`); **`A2_temporal`** nhỉnh nhẹ trên 3 seeds `STREAM-VAE` (`0.4224 vs A0 0.4197 / A1a_t 0.4187`, `p=0.26–0.66` n.s.) và nhỉnh có ý nghĩa trên `ConvTSAE_recon` (`0.4480 vs 0.4435`, `wilc_p=0.0426`), nhưng vẫn thua `Vanilla-AE (0.4706)`.
   - Trên **`PSM`** (1,147 caption raw VLM thật), **`A3_temporal` thua `A3shuf_temporal`** trên `STREAM-VAE`/`ConvTSAE_recon`/`MSCAD`, và **`A1b (Numeric-Stats)`** dẫn đầu `STREAM-VAE (0.5678)`.
   - Trên **`ConvTSAE_forecast (H=16)`**, FiLM **làm hại** trên `SMD` (`-0.012`), `PSM` (`-0.012`), và `MSL` (`-0.0065`).
   - Trên **`MSCAD (256)`**, **vanilla `A0`** thắng cả `MSL (0.1730)` lẫn `SMAP (0.1443)` — channel-independent `MSCAD` vượt trội trên dữ liệu nhiều chế độ rời rạc (`MSL`/`SMAP`) nhưng thua nặng `PCA-Error (0.5423)` trên `PSM (0.4262)`.
3. **Điểm sáng cơ chế đáng giữ:** **`A2_temporal`** trên `STREAM-VAE` `win_mean_end` nhảy vọt **`0.1249 → 0.1976 (+0.0727)`** trên `SMAP`, và **`--sfa-gate-moe`** nhảy **`0.1461 → 0.1813 (+0.0352)`** trên `MSL` — gợi ý FiLM/semantic gating hữu ích nhất khi dataset có **nhiều sub-regime không đồng nhất trộn chung một chuỗi** (`SMAP`/`MSL`).
4. **Cảnh báo `Identity Shortcut`:** Trên `STREAM-VAE` `SMD 28/28`, `A3curr_temporal` (nhìn caption cửa sổ hiện tại) sập **`-0.0070`** so với `A3_temporal` (`0.4170 vs 0.4241`).

### Chi tiết `Stage 1 — Full SMD 28/28` *(bảng seed=42 ban đầu)*

| Model / Protocol | Causal? | `VUS-PR` | `VUS-ROC` | `AUPRC` | `AUROC` | `Best-F1` | `PA-F1-best` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Vanilla-AE` *(ref `REPRO-STREAMVAE`)* | ✅ | **`0.4706`** | `0.8486` | **`0.4752`** | `0.8581` | **`0.5235`** | `0.9240` |
| **`STREAM-VAE A2_temporal`** *(Shared Gemini→CLIP, `2T'`)* | ✅ | **`0.4261`** | `0.8055` | **`0.4394`** | `0.8200` | **`0.4976`** | `0.9297` |
| `STREAM-VAE A0` *(`val_nll` ES fix)* | ✅ | `0.4226` | `0.8035` | `0.4351` | `0.8176` | `0.4955` | `0.9293` |
| `STREAM-VAE A1b` *(`val_nll` + Stats `ModifiedSFA`)* | ✅ | `0.4192` | **`0.8063`** | `0.4318` | **`0.8201`** | `0.4852` | **`0.9306`** |
| `STREAM-VAE A1a_temporal` *(Shared RandOrth, `2T'`)* | ✅ | `0.4184` | `0.8054` | `0.4311` | `0.8198` | `0.4885` | `0.9279` |
| `STREAM-VAE A2` *(Shared Gemini→CLIP, `AdaptiveFusion`)* | ✅ | `0.4121` | `0.8045` | `0.4249` | `0.8189` | `0.4776` | `0.9300` |
| `STREAM-VAE` *(upstream `val_loss` ES ref)* | ✅ | `0.4081` | `0.8040` | `0.4205` | `0.8176` | `0.4698` | `0.9292` |
| `DVGCRN` *(ref)* | ✅ | `0.3677` | `0.7925` | `0.3790` | `0.8066` | `0.4470` | `0.8752` |
| `PCA-Error` *(ref, 0-train)* | ✅ | `0.3675` | `0.7519` | `0.3772` | `0.7639` | `0.4465` | `0.8919` |
| *`STREAM-VAE A2_temporal` (`win_mean_center`)* | ❌ | *`0.4932`* | *`0.8980`* | *`0.4872`* | *`0.8998`* | *`0.5722`* | *`0.7250`* |
| *`STREAM-VAE A1a_temporal` (`win_mean_center`)* | ❌ | *`0.4926`* | *`0.8987`* | *`0.4868`* | *`0.9005`* | *`0.5745`* | *`0.7177`* |
| *`STREAM-VAE` (`win_mean_center` ref)* | ❌ | *`0.4919`* | *`0.8950`* | *`0.4872`* | *`0.8981`* | *`0.5705`* | *`0.7229`* |
| *`STREAM-VAE A0` (`win_mean_center`)* | ❌ | *`0.4872`* | *`0.8955`* | *`0.4814`* | *`0.8974`* | *`0.5725`* | *`0.7046`* |
| *`STREAM-VAE A1b` (`win_mean_center`)* | ❌ | *`0.4840`* | *`0.8977`* | *`0.4779`* | *`0.8995`* | *`0.5639`* | *`0.7080`* |
| *`STREAM-VAE A2` (`win_mean_center`)* | ❌ | *`0.4816`* | *`0.8970`* | *`0.4749`* | *`0.8983`* | *`0.5657`* | *`0.7089`* |

- **Kiểm định cặp (`endpoint_nll` `VUS-PR`, `n=28`):**
  - `A2_temporal - A1a_temporal`: `mean=+0.0077`, `median=+0.0024`, wins **`19/28`** (`20/28` trên `endpoint_mse`), `t_p=0.0559`, **`wilc_p=0.0337`** (có ý nghĩa thống kê ở `α=0.05`).
  - `A2_temporal - A0`: `mean=+0.0035`, `median=+0.0014`, wins `16/28`, `t_p=0.6377`, `wilc_p=0.5519` (**không** có ý nghĩa thống kê so với `A0`; `machine-3-10 +0.1233` bù trừ `machine-3-7 -0.1283`).
  - `A2_temporal - A2`: `mean=+0.0140`, `median=+0.0016`, wins `17/28`, `t_p=0.0697`, `wilc_p=0.1315`.
  - `A2 - A0`: `mean=-0.0105`, `median=-0.0004`, wins `12/28`, `t_p=0.1812`, `wilc_p=0.3272`.
  - `A1a_temporal - A0`: `mean=-0.0043`, wins `12/28`, `wilc_p=0.2741`.
  - `A1b - A0`: `mean=-0.0035`, wins `14/28`, `wilc_p=0.7966`.
- **`best_epoch` recovery (`val_nll` ES fix):** từ **`7/28` máy dừng `ep ≤ 4`** (`10/28` `ep ≤ 10`) xuống **`1/28`** ở `A0/A1b/A1a_temporal` và **`0/28`** ở `A2/A2_temporal` (median `27.0–28.5`) → kéo **`+0.0145 VUS-PR`**, **`+0.0146 AUPRC`**, **`+0.0257 Best-F1`** thật trên toàn bộ `SMD 28/28`!
- **Kết luận trung thực trên `SMD 28/28`:**
  1. **`A2` (`AdaptiveFusion`) = `KILL` tuyệt đối** (`0.4121`, `-0.0105` vs `A0`, `12/28` wins) — ghép hai trục qua `Sigmoid(Conv1x1)` tiếp tục gây over-modulation (`|γ_t|=0.6848`) trên cả hai backbone.
  2. **`A2_temporal` (Shared `Gemini → CLIP`, `2T'`) đứng #1 ở cả 4/4 score views** (`ep_nll=0.4261`, `ep_mse=0.4257`, `wm_end=0.3693`, `wm_ctr=0.4932 > ref 0.4919`) và **vượt `A1a_temporal` có ý nghĩa thống kê (`+0.0077`, `19/28` wins, `wilc_p=0.0337`)** — cho thấy Shared Bank đã **phá được Rank-64 Linear Isomorphism** ở cấp độ per-entity nhờ CLIP semantic regularization mượt hơn (`|γ_t|=0.4566` vs `0.6364`).
  3. **Reality check:** `A2_temporal` so với `A0` chỉ nhỉnh `+0.0035` (`16/28`, `wilc_p=0.5519` n.s.); phần lớn mức tăng `+0.0180` so với upstream `STREAM-VAE (0.4081)` đến từ bản vá **`val_nll` EarlyStopping (`+0.0145`)**, và causal `STREAM-VAE` vẫn thua **`Vanilla-AE (0.4706)`** (`Δ -0.0445`).
  4. **`A1b` 3-máy (`+0.0250`) là nhiễu mẫu nhỏ:** trên `28/28` tụt còn `-0.0035` (`14/28` wins; thắng đậm `machine-1-2 +0.0772` nhưng sập `machine-3-7 -0.0917` & `machine-3-10 -0.0551`).

### Chi tiết `Stage 0b — STREAM-VAE + ModifiedSFA` (`results/stage0b_streamvae_results.json`, A100-40GB)

#### Per-machine `endpoint_nll` `VUS-PR` (`seed=42`, `es_mode=val_nll`, `cond=past`)
| Machine | `STREAM-VAE` ref *(`val_loss` ES)* | `A0` *(`val_nll` ES)* | `A1a` *(RandOrth)* | **`A1b` *(Numeric-Stats)*** | `A2` *(CLIP Adapt)* | `A2_ch` *(2C)* | `A2_t` *(2T')* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `machine-1-1` | `0.5092` | `0.5417` | `0.5463` | `0.5469` | `0.5324` | `0.5352` | **`0.5903`** |
| `machine-1-2` | `0.2299` | `0.2348` | `0.2621` | **`0.3120`** | `0.2323` | `0.2607` | `0.2503` |
| `machine-2-1` | `0.1992` | **`0.2048`** | `0.1957` | `0.1974` | `0.1910` | `0.2000` | `0.1789` |
| **Macro (3 máy)** | `0.3128` | `0.3271` | `0.3347` | **`0.3521`** | `0.3186` | `0.3320` | `0.3399` |

#### Macro `VUS-PR` qua cả 4 Score Views (`A1b` vô địch 4/4 views!)
| Score View | `A0` | `A1a` *(RandOrth)* | **`A1b` *(Stats)*** | `A2` *(CLIP Adapt)* | `A2_ch` *(2C)* | `A2_t` *(2T')* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `endpoint_nll` *(primary causal)* | `0.3271` | `0.3347` | **`0.3521`** | `0.3186` | `0.3320` | `0.3399` |
| `endpoint_mse` *(causal)* | `0.3266` | `0.3346` | **`0.3515`** | `0.3184` | `0.3319` | `0.3399` |
| `win_mean_end` *(causal)* | `0.3479` | `0.3402` | **`0.3485`** | `0.3405` | `0.3465` | `0.3436` |
| `win_mean_center` *(acausal)* | `0.4620` | `0.4687` | **`0.4787`** | `0.4614` | `0.4455` | `0.4646` |

- **Automated Verdict (`A2` Gemini→CLIP):** **`KILL`** (`Δ(A2-A0)=-0.0085`, `Δ(A2-A1a)=-0.0161`, `Δ(A2-A1b)=-0.0335`; `film_healthy=true`, `routing_healthy=true`).
- **Kết luận cực giá trị (cả 2 backbone `ConvTSAE` & `STREAM-VAE` đồng thuận!):**
  1. **Sửa `EarlyStopping` (`val_nll`) ăn ngay `+0.0143` macro** trên `STREAM-VAE` (riêng `machine-1-1`: `0.5092 → 0.5417`, `+0.0325`).
  2. **Data Processing Inequality thắng áp đảo trên dữ liệu ẩn danh `SMD`:** **`A1b` (`Numeric-Stats → ModifiedSFA`)** vô địch **cả 4/4 score views** (`endpoint_nll = 0.3521`, **`+0.0250` vs `A0`**, **`+0.0393` vs paper ref**!), đập bẹp `A2 (Gemini → Text → CLIP)`.
  3. **Đơn trục (`2T'` / `2C`) luôn thắng `AdaptiveFusion` trên CẢ HAI backbone** (`STREAM-VAE`: `0.3399 / 0.3320` vs `0.3186`; `ConvTSAE`: `0.3283 / 0.3264` vs `0.3242`).

### Chi tiết `Stage 0a` (`results/stage0a_results.json`, `seed=42`, `task=reconstruction`, `cond=past`)

| Machine | `PCA-Error` (`VUS-PR`) | `KMeans-Dist` (`VUS-PR` / `H(w)`) | `A0` `endpoint_mse` (`VUS-PR` / `AUPRC`) | `A0` `win_mean` (`VUS-PR`) | `STREAM-VAE` ref (`endpoint_nll`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `machine-1-1` | `0.5005` | `0.4426` / `0.6940` | **`0.5438`** / `0.5397` | `0.5082` | `0.5092` |
| `machine-1-2` | `0.1699` | `0.0266` / `0.8765` | `0.2085` / `0.2135` | **`0.2577`** | `0.2299` |
| `machine-2-1` | `0.1571` | `0.1948` / `0.8620` | `0.1881` / `0.1852` | **`0.2069`** | `0.1992` |
| **Macro (3 máy)** | `0.2758` | `0.2213` / `0.8108` | **`0.3134`** / `0.3128` | **`0.3243`** | `0.3128` |

### Chi tiết `Stage 0b` (`results/stage0b_results.json`, `VUS-PR` dạng `endpoint_mse` / `win_mean`)

| Machine | `PCA-Error` | `KMeans-Dist` | `A0` *(Base)* | `A1a` *(RandOrth)* | `A1b` *(Stats)* | `A2` *(CLIP Adapt)* | `A2_ch` *(2C)* | `A2_t` *(2T')* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `machine-1-1` | `0.5005` | `0.4426` | `0.5438` / `0.5082` | `0.5699` / `0.5172` | `0.5540` / `0.5197` | **`0.5781`** / `0.5147` | `0.5620` / `0.5181` | `0.5749` / `0.5170` |
| `machine-1-2` | `0.1699` | `0.0272` | `0.2085` / `0.2577` | `0.2179` / `0.2600` | `0.2241` / `0.2610` | `0.2099` / `0.2584` | **`0.2290`** / **`0.2662`** | `0.2277` / `0.2622` |
| `machine-2-1` | `0.1571` | `0.1948` | `0.1881` / `0.2069` | `0.1821` / `0.2125` | `0.1824` / `0.2112` | `0.1846` / `0.2101` | **`0.1881`** / `0.2146` | `0.1823` / **`0.2162`** |
| **Macro (3 máy)** | `0.2758` | `0.2216` | `0.3134` / `0.3243` | `0.3233` / `0.3299` | `0.3202` / `0.3306` | `0.3242` / `0.3277` | `0.3264` / **`0.3330`** | **`0.3283`** / `0.3318` |

- **Verdict:** **`PIVOT`** (`Δ(A2-A0)=+0.0108`, `Δ(A2-A1a)=+0.0009`, `Δ(A2-A1b)=+0.0041`, `Δ(A2-KMeansDist)=+0.1027`, `Δ(A2-PCAError)=+0.0484`; `film_healthy=true`, `routing_healthy=true`).
- **4 phát hiện rút ra từ `Stage 0b`:**
  1. **FiLM điều biến từ `X_past` thực sự hiệu quả (zero-leak):** `val_loss` giảm sạch trên cả 3/3 máy (`1-1`: `0.0400→0.0239`, `1-2`: `0.0964→0.0809`, `2-1`: `0.2066→0.1579`) và cả `A1a/A1b/A2` đều vượt `A0` / `PCA-Error` / `KMeans-Dist`.
  2. **Tiên tri `Rank-64 Linear Isomorphism` trúng phóc:** `A2 (0.3242)` chỉ nhỉnh hơn `A1a Random Orthogonal Bank (0.3233)` đúng `+0.0009` — trên per-entity `SMD`, gain chính đang đến từ **Past-Conditioned FiLM + 64-Cluster Soft Routing**, chưa chứng minh được CLIP thắng Random Bank.
  3. **Đơn trục thắng `AdaptiveFusion`:** `A2_temporal (0.3283)` và `A2_channel (0.3264, win_mean=0.3330)` đều vượt `AdaptiveFusion (0.3242)`, chạy nhanh hơn ~35% và tránh over-modulation (`|γ_c|=5.3642` ở `machine-1-2` với `AdaptiveFusion`).
  4. **Captions Gemini hơi khuôn mẫu:** Do prompt khóa chặt 5 thống kê số, 192 captions tuy chính xác nhưng cấu trúc lặp lại (`"This operating regime exhibits..."`), làm thu hẹp độ đa dạng ngữ nghĩa trong không gian CLIP.

## Kết luận & Phản hồi về Knowledge Base
- (Cập nhật sau khi chạy xong: giả thuyết ĐÚNG hay SAI, vì sao?)
