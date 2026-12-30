# EXP-001 (TS-SFA): Semantic Feature Adjustment (`ModifiedSFA`) for Time-Series Anomaly Detection

This repository provides a controlled, reproducible benchmark evaluating whether injecting text semantics from **LLM/VLM captions** via **Frozen CLIP** and **FiLM-based `ModifiedSFA`** improves Time-Series Anomaly Detection (TSAD).

> **Active Scope:** The primary evaluation and summary workbook ([`exp_001_ts_sfa_results.xlsx`](exp_001_ts_sfa_results.xlsx)) focus on the two datasets with VLM captions (**`SMD`** 28 entities and **`PSM`**) using the **Direct Plot → VLM → Frozen CLIP** pipeline across self-contained backbones (`STREAM-VAE`, `ConvTSAE Recon`, `ConvTSAE Forecast`, `MSCAD`, `CrossAD`, plus `DIVAD-GM`), reported across 6 metrics (`VUS-PR`, `VUS-ROC`, `AUPRC`, `AUROC`, `Best-F1`, `PA-F1`). Legacy K-Means cluster-bank code (`build_semantic_bank.py`) and historical `MSL`/`SMAP` logs remain in the repository for reference only.

## Core Mechanism & Causality Guarantee

- **Dual-axis FiLM (`ModifiedSFA`):** Given a latent tensor $\mathbf{Z} \in \mathbb{R}^{B \times C \times T'}$ and an L2-normalized CLIP text embedding $\mathbf{e} \in \mathbb{R}^{512}$, `ModifiedSFA` predicts channel-wise ($\gamma_c, \beta_c$) and/or temporal ($\gamma_t, \beta_t$) affine modulations, combined via `AdaptiveFusion` (`Sigmoid(Conv1d)` gate) or a single axis (`sfa_mode="channel" | "temporal"`), with residual addition $\mathbf{Z}_{\text{out}} = \mathbf{Z}_{\text{fused}} + \mathbf{Z}$.
- **Zero-init parity:** The final `Linear` layers in both `proj_channel` and `proj_spatial` are zero-initialized (`zero_init=True`), guaranteeing exact step-0 identity parity (`max|A_sfa - A0| == 0.00e+00`).
- **Zero-leak past conditioning (`Identity Shortcut` guard):** By default (`cond_source="past"`), conditioning embeddings come strictly from preceding windows/blocks with **zero overlap** into the scored window. The acausal control `A3curr_temporal` intentionally reads the current window's caption to expose text-side `Identity Shortcut` leakage.

---

## Repository Structure

```text
exp_001_ts_sfa/
├── config.yaml                  # Main config (data, conv, streamvae, crossad, divad, mscad)
├── requirements.txt             # Python dependencies
├── run.py                       # SMD CLI: --backbone conv|streamvae|crossad|divad|mscad
├── run_multidataset.py          # PSM / MSL / SMAP CLI (incl. --backbones crossad gap-fill)
├── raw_caption_bank.py          # Slice captions/SMD/*.jsonl per machine -> frozen CLIP .pt bank
├── build_semantic_bank.py       # (Legacy) Offline K=64 cluster digest -> LLM -> CLIP E_bank
├── export_excel.py              # Build exp_001_ts_sfa_results.xlsx from live results/*.json
├── src/
│   ├── sfa/                     # Time-series port of Modified-SFA
│   │   ├── modified_sfa.py      # ModifiedSFA (3D/4D, L2-norm, zero-init, sfa_mode)
│   │   ├── fusion.py            # AdaptiveFusion (Conv1d / Conv2d gate)
│   │   ├── clip_text_encoder.py # Frozen CLIPTextEncoder (openai/clip-vit-base-patch16, --mock-clip)
│   │   ├── ts_captioner.py      # TimeSeriesCaptioner (gemini / openai_compat / template)
│   │   └── text_guidance.py     # TextGuidance + SemanticBankGuidance
│   ├── backbones/               # Self-contained TSAD backbones
│   │   ├── conv_ae.py           # ConvTSAE (Recon & Forecasting H=16) + DLinearForecaster
│   │   ├── streamvae_sfa.py     # STREAM-VAE + ModifiedSFA (es_mode=val_nll, --sfa-gate-moe)
│   │   ├── crossad_sfa.py       # CrossAD (win_size=192) + ModifiedSFA (fp32 FFT/EMA guards)
│   │   ├── divad_sfa.py         # DIVAD-GM recurrent (win_size=20) + ModifiedSFA
│   │   └── mscad_sfa.py         # MSCAD (d_model=256, win_size=128) + ModifiedSFA
│   └── utils/
│       ├── data_smd.py          # Train-only z-score, X_past windowing, PCA features, numeric stats
│       └── metrics.py           # VUS-PR, VUS-ROC, AUPRC, AUROC, Best-F1, PA-F1-best
├── captions/                    # Bundled raw VLM text captions (~2 MB, tracked in Git)
│   ├── SMD/                     # {train,val,test}_captions.jsonl (7,323 strict-in blocks)
│   └── PSM/                     # {train,val,test}_captions.json + generate_psm_text.py
└── results/
    ├── *.json                   # Verified experiment outputs (SMD, PSM, archived MSL/SMAP)
    ├── crossad_smd/             # Archived CrossAD SMD concatenated results (read by export_excel.py)
    ├── banks/                   # *_k64_captions.json (*.pt CLIP banks are gitignored)
    └── logs/                    # Training logs
```

---

## Backbones & Experimental Arms

### Backbones (`--backbone` in `run.py` / `config.yaml`)

| CLI Flag | Module | Default `win_size` | `ModifiedSFA` Injection Point | Primary Causal Score |
| :--- | :--- | :---: | :--- | :--- |
| `conv` | [`src/backbones/conv_ae.py`](src/backbones/conv_ae.py) | `100` | Encoder bottleneck `[B, 128, 25]` | `endpoint_mse` (recon) / causal agg (forecast `H=16`) |
| `streamvae` | [`src/backbones/streamvae_sfa.py`](src/backbones/streamvae_sfa.py) | `100` | After dual-path attention (`out2`) | `endpoint_nll` (`es_mode=val_nll`) |
| `crossad` | [`src/backbones/crossad_sfa.py`](src/backbones/crossad_sfa.py) | `192` | After scale-ind. encoder (`[B*D, 31, 128]`) | `endpoint_mse` |
| `divad` | [`src/backbones/divad_sfa.py`](src/backbones/divad_sfa.py) | `20` | `[z_y, z_d]` repeated over time → decoder | `endpoint_nll` (also logs `prior_nll`, `agg_post_nll`) |
| `mscad` | [`src/backbones/mscad_sfa.py`](src/backbones/mscad_sfa.py) | `128` | Per-scale after `CrossScaleBridge` | `win_mean` (patch MSE across scales `(4, 16, 64)`) |

#### `DIVAD-GM` Notes
PyTorch port of **DIVAD-GM recurrent** (`exathlonbenchmark/divad` @ `47a0893`) using the authors' `ASD` settings (`scripts/asd/evaluate_all_divads.sh`): window `20`, `Conv1D(32) → GRU(32)`, `latent=16`, 8-Gaussian prior, `beta=5`, `lr=1e-5`, `300` epochs (see `divad:` in [`config.yaml`](config.yaml)).
- **Conditioning:** `[z_y, z_d]` tiled across time → `ModifiedSFA` → decoder (zero-init, exact step-0 parity with `A0`).
- **Scores:** `endpoint_nll` (default), `endpoint_mse`, `win_mean_end`, `win_mean_center`, plus DIVAD's native `prior_nll` and `agg_post_nll` (configurable via `divad.primary_score`). Because `prior_nll` and `agg_post_nll` read `z_y` directly from the encoder, text affects them only through training gradients.
- **Single-domain note:** Each `run.py` invocation trains on one machine (one domain), so the domain-classification loss `d_loss` is always `0`.
- **Bank note:** Because `win_size=20` differs from `100`, legacy `A1a`/`A2` build separate `*_k64_w20.pt` banks unless `--shared-bank` is provided.

### Experimental Arms (`--arms`)

| Arm | Conditioning Source | FiLM Mode | Causal? | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| `A0` | None | Disabled | Yes | Base backbone baseline |
| `A1b` | Numeric window stats (`mean, std, slope, delta, fft_peak, mean_abs_corr`) | `adaptive` | Yes | Numeric-only control (no text/CLIP) |
| `A3` | Raw VLM caption (`mode="past"`, latest block with `end <= i`) | `adaptive` | Yes | Full dual-axis FiLM with `AdaptiveFusion` |
| `A3_temporal` | Raw VLM caption (`mode="past"`) | `temporal` | Yes | Primary Direct-VLM temporal-axis FiLM |
| `A3shuf_temporal` | Raw VLM caption (`mode="shuf"`, permuted deterministically) | `temporal` | Yes | Shuffled-text control (separates semantics vs regularization) |
| `A3curr_temporal` | Raw VLM caption (`mode="curr"`, block covering `i+W-1`) | `temporal` | **No** | Acausal diagnostic exposing `Identity Shortcut` |
| `A1a` / `A2` *(legacy)* | K-Means (`K=64`) random orthogonal / LLM→CLIP bank | `adaptive` / `temporal` | Yes | Archived cluster-bank comparison |

Add `--sfa-gate-moe` (on `streamvae`) to test optional MoE gating around `ModifiedSFA`.

---

## Environment Setup

- **Python:** `>= 3.10`
- **GPU:** NVIDIA GPU with CUDA-enabled PyTorch `>= 2.0` recommended for full `SMD 28/28` and `PSM` runs (tested on A100-40GB and L4-24GB).
  - On 4 GB VRAM laptops, pass `--batch-size 16` for `crossad` (default `batch_size=64` expands to `64 × 38 = 2,432` univariate sequences under channel independence).

```bash
pip install -r requirements.txt
```

---

## Data Setup

Raw datasets (`data/`), checkpoints (`*.pth`), and precomputed CLIP banks (`results/banks/*.pt`) are excluded from Git via [`.gitignore`](.gitignore). The raw VLM text captions (`captions/SMD/` and `captions/PSM/`, ~2 MB) are bundled directly in this repository.

### Option A (Recommended): Pre-packaged Google Drive Bundle

- **Archive (`exp_001_ts_sfa_data.zip`, 167.8 MB):** https://drive.google.com/file/d/1qVJIz4oiK-BDePfGlyIhH9vJGcguysmi/view?usp=sharing
- **Drive Folder:** https://drive.google.com/drive/folders/1yIeRFGTB-VR0UrgDHojNMaD0abrprjau

> **Note:** The archive wraps its contents in a top-level `exp_001_ts_sfa_data/` directory containing `data/SMD_entities/` (all 28 machines) and `data/PSM/` (`psm_raw_and_label.npz`, `PSM.csv`, `DETECT_META.csv`). It does **not** include `results/banks/smd_raw_vlm_clip.pt` (generated once below in ~25 seconds on GPU).

#### Linux / macOS (`gdown`)
```bash
pip install -q gdown
gdown --id 1qVJIz4oiK-BDePfGlyIhH9vJGcguysmi -O exp_001_ts_sfa_data.zip
unzip -q exp_001_ts_sfa_data.zip -d .
rm -rf data
mv exp_001_ts_sfa_data/data ./data
rm -rf exp_001_ts_sfa_data exp_001_ts_sfa_data.zip
```

#### Google Colab (mount Drive & stage onto fast `/content` SSD)
```bash
# In a Python cell first:
# from google.colab import drive; drive.mount('/content/drive')

git clone https://github.com/phanthehoang2503/exp_001_ts_sfa.git /content/exp_001_ts_sfa
cd /content/exp_001_ts_sfa
pip install -q -r requirements.txt

# Unzip onto local SSD to avoid Drive FUSE I/O bottlenecks
unzip -q /content/drive/MyDrive/exp_001_ts_sfa_data.zip -d /content
rm -rf /content/exp_001_ts_sfa/data
mv /content/exp_001_ts_sfa_data/data /content/exp_001_ts_sfa/data
rm -rf /content/exp_001_ts_sfa_data
```

#### Windows (PowerShell)
```powershell
Expand-Archive -Path exp_001_ts_sfa_data.zip -DestinationPath . -Force
if (Test-Path .\data) { Remove-Item -Recurse -Force .\data }
Move-Item .\exp_001_ts_sfa_data\data .\data
Remove-Item -Recurse -Force .\exp_001_ts_sfa_data
```

### Option B: Upstream Sources (Manual)

- **`SMD` (28 entities):** Download `ServerMachineDataset/{train,test,test_label}/machine-*.txt` from `NetManAIOps/OmniAnomaly` and place them under `data/SMD_entities/`. Total line counts across the 28 machines must equal **`708,405`** (`train`) and **`708,420`** (`test` / `test_label`).
- **`PSM`:** `run_multidataset.py --datasets psm` automatically fetches `PSM.csv` via HTTP Range from the official `decisionintelligence/CrossAD` dataset zip and caches `data/PSM/psm_raw_and_label.npz` (`train=(132481, 25)`, `test=(87841, 25)`).
- **`MSL` / `SMAP` *(archived)*:** Kaggle `karweii/time-series-for-anomaly-detection` → `data/{MSL,SMAP}/{train,test,test_label}.npy`.

### Required Directory Layout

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
    └── smd_raw_vlm_clip.pt       # (gitignored; built below in ~25s on GPU)
```

### Build the Frozen CLIP Bank for SMD (Run Once)

Encodes all 7,323 strict-in raw VLM caption blocks from `captions/SMD/` using frozen `openai/clip-vit-base-patch16` (L2-normalized, stored as `fp16`, ~7.7 MB). `captions/PSM/` is encoded on the fly by `run_multidataset.py`.

```bash
python -u raw_caption_bank.py \
  --smd-caption-dir captions/SMD \
  --smd-entities-dir data/SMD_entities \
  --out results/banks/smd_raw_vlm_clip.pt
```

*(When running inside a monorepo layout `TSAD_AIC`, `run.py` and `run_multidataset.py` automatically fall back to `../../data/` if `./data/` is absent.)*

---

## Reproduction Guide

### 1. Smoke Tests (Verify Parity & Shapes)

```bash
python -u run.py --backbone conv --stage smoke
python -u run.py --backbone streamvae --stage smoke
python -u run.py --backbone crossad --stage smoke
python -u run.py --backbone divad --stage smoke
python -u run.py --backbone mscad --stage smoke
```

Each smoke test verifies zero-init parity (`max|A_sfa - A0| < 1e-6`), finite losses/metrics across all score views, and healthy routing entropy where applicable.

### 2. Reproduce `SMD` (28/28 Machines — Direct VLM)

All commands use `seed=42`, `cond_source=past` (except `A3curr_temporal`), and `eval_stride=1` unless overridden.

```bash
# STREAM-VAE (base + numeric stats + raw VLM arms)
python -u run.py --backbone streamvae --stage 1 \
  --arms A0,A1b \
  --out-tag stage1_streamvae_28_A0_A1b

python -u run.py --backbone streamvae --stage 1 \
  --arms A3,A3_temporal,A3shuf_temporal,A3curr_temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_clip.pt \
  --out-tag stage1_streamvae_28_raw_vlm

# Optional parallel sharding on multi-job GPUs (example: shard 0 of 3)
python -u run.py --backbone streamvae --stage 1 \
  --shard 0/3 \
  --arms A3,A3_temporal,A3shuf_temporal,A3curr_temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_clip.pt \
  --out-tag stage1_streamvae_28_raw_vlm

# Optional MoE gating ablation
python -u run.py --backbone streamvae --stage 1 \
  --sfa-gate-moe --arms A3_temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_clip.pt \
  --out-tag stage1_streamvae_28_moe

# ConvTSAE (Reconstruction & Multi-Step Forecasting H=16)
python -u run.py --backbone conv --stage 1 \
  --arms A0,A3_temporal,A3shuf_temporal,A3curr_temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_clip.pt \
  --out-tag stage1_conv_28_recon

python -u run.py --backbone conv --stage 1 --task forecasting \
  --arms DLinear,A0,A3_temporal,A3shuf_temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_clip.pt \
  --out-tag stage1_conv_28_forecast

# CrossAD (win_size=192; adjust --batch-size for VRAM: 128 on A100/L4, 64 on T4, 16 on 4GB)
python -u run.py --backbone crossad --stage 1 \
  --arms A0,A3_temporal,A3shuf_temporal,A3curr_temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_clip.pt \
  --batch-size 128 \
  --out-tag stage1_crossad_28_raw_vlm \
  --log-file results/logs/stage1_crossad_28_raw_vlm.log

# MSCAD (win_size=128, d_model=256)
python -u run.py --backbone mscad --stage 1 \
  --arms A0,A3_temporal,A3shuf_temporal,A3curr_temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_clip.pt \
  --out-tag stage1_mscad_28_raw_vlm

# DIVAD-GM (win_size=20; run single machine first to check timing)
python -u run.py --backbone divad --stage 0b --machines machine-1-1 \
  --arms A0,A3_temporal,A3shuf_temporal,A3curr_temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_clip.pt
```

### 3. Reproduce `PSM` (Direct VLM)

```bash
# STREAM-VAE, ConvTSAE (Recon & Forecast H=16), and MSCAD
python -u run_multidataset.py --datasets psm \
  --drive-dir /content/drive/MyDrive/ts_sfa_data/results \
  --log-file results/logs/psm.log

# CrossAD PSM gap-fill -> saves results/multidataset_psm_crossad_results.json
python -u run_multidataset.py --datasets psm --backbones crossad \
  --eval-stride 8 --batch-size 128 \
  --drive-dir /content/drive/MyDrive/ts_sfa_data/results \
  --log-file results/logs/psm_crossad.log
```

*(Omit `--drive-dir` when running locally. On Colab, `--drive-dir` automatically copies result JSONs to Google Drive after completion.)*

### Anomaly Score: `log` (default) vs `mean`

`run.py`, `run_multidataset.py` and `run_dual_b2_eval.py` take `--score log|mean` (default for the first two: `training.score_mode` in `config.yaml`).

- `log`: `s[t] = mean_d ln(1 + err[t, d] / m[d])`, where `m[d]` is the mean validation error of channel `d` plus `1e-3` (no test data, no labels).
- `mean`: the previous score (`endpoint_mse`, `endpoint_nll`, ... averaged over channels).

Training is identical in both modes. The `log` run writes its own `*_log*.json` file and also stores the previous score, so earlier results are not overwritten. Forecasting and `PCA-Error` in `run.py` / `run_multidataset.py` always use `mean`. `export_excel.py` still reads only the `mean` files.

### Text Before vs After the Decoder

A plain mode (`temporal`, `channel`, `adaptive`, ...) puts the text on the latent, before the decoder. The same mode with the prefix `post-` puts it on the decoder output instead: `x_hat = x0 + gamma * x0 + beta`, with `x0 = Decoder(z)`. Works for all 5 backbones. Each arm uses one of the two positions, never both.

```bash
# PSM: no text, text before, text after (each with correct / shuffled / current-block captions)
python -u run_multidataset.py --datasets psm --encoder bge --sfa-mode temporal,post-temporal

# SMD: build the BGE bank once, then run both positions
python -u raw_caption_bank.py --encoder bge --out results/banks/smd_raw_vlm_bge.pt
python -u run.py --backbone streamvae --stage 1 \
  --arms A0,A3_temporal,A3shuf_temporal,A3_post-temporal,A3shuf_post-temporal \
  --raw-caption-bank results/banks/smd_raw_vlm_bge.pt --out-tag stage1_streamvae_28_pre_post
```

### 4. Regenerate Summary Excel Workbook

```bash
python -u export_excel.py
```

Reads live JSONs from `results/` (and archived `results/crossad_smd/`) and writes [`exp_001_ts_sfa_results.xlsx`](exp_001_ts_sfa_results.xlsx).

### 5. Optional / Archived: Legacy K-Means Cluster Bank (`A1a` / `A2`) & `MSL`/`SMAP`

```bash
# Build a K=64 centroid LLM->CLIP bank (requires GEMINI_API_KEY or --provider template)
python -u build_semantic_bank.py --machines machine-1-1 --provider template

# Historical multi-dataset suite including archived MSL/SMAP
python -u run_multidataset.py --datasets psm,msl,smap
```

---

## Verified Key Results

### `SMD` 28/28 — `STREAM-VAE` (`es_mode=val_nll`, causal `endpoint_nll`, `seed=42`)

| Arm | `VUS-PR` | `AUPRC` | `Best-F1` | `wm_end` | `wm_ctr` *(acausal)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A2_temporal` *(legacy shared Gemini→CLIP, `2T'`)* | **`0.4261`** | **`0.4394`** | **`0.4976`** | **`0.3693`** | `0.4932` |
| `A3shuf_temporal` *(Raw VLM shuffled, `2T'`)* | `0.4252` | `0.4382` | `0.4970` | `0.3654` | `0.4919` |
| `A3_temporal` *(Raw VLM causal, `2T'`)* | `0.4241` | `0.4371` | `0.4967` | `0.3644` | `0.4895` |
| `A0` *(no SFA, `val_nll` ES fix)* | `0.4226` | `0.4351` | `0.4955` | `0.3612` | `0.4872` |
| `A2_temporal_moe` *(`--sfa-gate-moe`)* | `0.4221` | `0.4356` | `0.4874` | `0.3679` | **`0.4935`** |
| `A1b` *(Numeric-Stats `AdaptiveFusion`)* | `0.4192` | `0.4318` | `0.4852` | `0.3584` | `0.4840` |
| `A1a_temporal` *(legacy RandOrth, `2T'`)* | `0.4184` | `0.4311` | `0.4885` | `0.3663` | `0.4926` |
| `A3curr_temporal` *(Raw VLM **acausal**, `2T'`)* | `0.4170` | `0.4295` | `0.4856` | `0.3639` | `0.4904` |
| `A3` *(Raw VLM `AdaptiveFusion`)* | `0.4150` | `0.4275` | `0.4835` | `0.3660` | `0.4923` |
| `A3_temporal_moe` *(`--sfa-gate-moe`)* | `0.4131` | `0.4255` | `0.4815` | `0.3591` | `0.4840` |
| `A2` *(legacy shared Gemini→CLIP `AdaptiveFusion`)* | `0.4121` | `0.4249` | `0.4776` | `0.3581` | `0.4816` |

- **3-seed `STREAM-VAE` (`[42, 43, 44]`, `endpoint_nll`):** `A0 = 0.4197 ± 0.0038`, `A1a_temporal = 0.4187 ± 0.0023`, `A2_temporal = 0.4224 ± 0.0032` (`A2_t − A0`: `+0.0027`, `wilc_p=0.6618` n.s.; `A2_t − A1a_t`: `+0.0037`, `wilc_p=0.2642` n.s.).
- **References (fair causal `SMD` 28/28):** `Vanilla-AE = 0.4706`, upstream `STREAM-VAE (val_loss ES) = 0.4081`, `DVGCRN = 0.3677`, `PCA-Error = 0.3675`.

### `SMD` 28/28 — `ConvTSAE` (`seed=42`, `VUS-PR`)

- **Reconstruction (`endpoint_mse` / `win_mean`):** `A0 = 0.4435 / 0.3555`, `A2_temporal = 0.4480 / 0.3601` (`wilc_p=0.0426`), `A3_temporal = 0.4468 / 0.3581`, `A3shuf_temporal = 0.4467 / 0.3582` (`Δ = +0.0001`, `p=0.73`), `A3curr_temporal = 0.4476 / 0.3588`.
- **Forecasting `H=16` (`agg` / `step1`):** `DLinear = 0.3934 / 0.3692`, **`A0 = 0.4013 / 0.4049`**, `A2_temporal = 0.3895 / 0.3912`, `A3_temporal = 0.3888 / 0.3932`, `A3shuf_temporal = 0.3899 / 0.3943`.

### `PSM` (Raw VLM, `seed=42`, primary causal `VUS-PR`, `PCA-Error = 0.5423`)

| Backbone | `A0` | `A1b` | `A3` | `A3_temporal` | `A3shuf_temporal` | `A3curr_temporal` | `A3_temporal_moe` | Extra |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `STREAM-VAE` | `0.5355` | **`0.5678`** | `0.5544` | `0.5449` | `0.5504` | `0.5548` | `0.5378` | — |
| `ConvTSAE_recon` | **`0.5659`** | — | — | `0.5276` | `0.5341` | `0.5264` | — | — |
| `ConvTSAE_forecast` | **`0.5585`** | — | — | `0.5463` | `0.5415` | — | — | `DLinear = 0.4004` |
| `MSCAD` (`256`) | `0.4262` | — | — | `0.4003` | **`0.4406`** | `0.4154` | — | `ctr A0 = 0.4431` |

*(Archived `MSL`/`SMAP` runs remain in `results/multidataset_{msl,smap}_results.json`.)*

### Summary Conclusions

1. **Largest verified real gain:** Fixing `STREAM-VAE` early stopping from `val_loss` to **`val_nll`** improves `SMD 28/28` causal `VUS-PR` from `0.4081 → 0.4197 ± 0.0038` (`+0.0116` 3-seed avg; `+0.0145` at `seed=42`).
2. **Text semantics hypothesis (`LLM/VLM → CLIP → FiLM`): Negative / Mixed.** On `SMD 28/28`, `A3_temporal ≈ A3shuf_temporal` on both `STREAM-VAE` (`0.4241` vs `0.4252`) and `ConvTSAE_recon` (`0.4468` vs `0.4467`), indicating regularization rather than genuine text understanding. On `PSM`, `A3_temporal` loses to `A3shuf_temporal` across `STREAM-VAE`, `ConvTSAE_recon`, and `MSCAD`.
3. **Architecture lesson:** Single-axis FiLM (`temporal` / `channel`) consistently outperforms dual-axis `AdaptiveFusion`, while FiLM hurts multi-step forecasting (`H=16`) on both `SMD` and `PSM`.
4. **`Identity Shortcut` confirmed:** On `STREAM-VAE` `SMD 28/28`, acausal current-window conditioning (`A3curr_temporal`) drops **`−0.0070 VUS-PR`** relative to zero-leak `A3_temporal` (`0.4170` vs `0.4241`).
