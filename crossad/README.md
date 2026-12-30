# exp_002_crossad_text_smd

Standalone SMD experiment combining pretrained **CrossAD** with zero-init **ModifiedSFA** FiLM modulation and dual-branch latent-text **Align** scoring.

## Tensor Flow

```text
Input window x: [B, 192, 38]                Chunk CLIP e: [B, 512] (L2-norm)
        |                                           |
        v (CI reshape -> [B*38, 192, 1])            | center by train mean
CrossAD Multi-Scale Encoder                         | (optional)
        |                                           v
        v  z: [B*38, 31, 128] ----+---------> Align (2-branch MLP + InfoNCE/Cosine)
        |                         |                 |
        |   ModifiedSFA FiLM <----+                 +--> align_loss (train)
        |   (zero-init final Linear -> exact        +--> window_align_score [B] (infer)
        |    step-0 identity parity)
        v
Context Bank (eval() when frozen) -> [B*38, 160, 128]
        |
        v
CrossAD Decoder -> recon: [B, 372, 38] (train MSE vs ms_gt)
                -> point_recon_score [B, 192] (infer)

Final score (val z-scored, zero test leakage):
  score = z_val(point_recon_score) + lambda * repeat(z_val(window_align_score), 192)
```

## Folder Layout

```text
exp_002_crossad_text_smd/
├── config.yaml                  # Paths, data, multimodal, train, eval config
├── data_smd.py                  # SMDClipDataset + build_smd_dataloaders
├── train_eval.py                # CLI: baseline_check | train | eval | ablation
├── colab_run.ipynb              # Colab runner (stages to /content SSD)
├── README.md
├── requirements.txt
├── smoke_test.py                # Fast unit/integration sanity check
├── configs/
│   ├── model_configs_0.json     # CrossAD SMD backbone hyperparameters
│   └── baseline_smd_metrics.json
├── data/
│   ├── smd_prepared.npz         # train (566724,38), val (141681,38), test (708420,38), test_label
│   └── text_captions/SMD/       # {train,val,test}_clip.pt [2951|737|3689, 512]
├── pretrained/
│   └── checkpoint.pth           # Pretrained CrossAD SMD seed 0 (read-only)
├── crossad_core/                # Minimal CrossAD backbone code
├── modules/                     # ModifiedSFA, Align, ControlVAE, CrossADMultimodal
└── ts_ad_evaluation/            # Official CrossAD evaluator package
```

## Local Smoke Test

Run from `d:\AIC_lab\TSAD\exp_002_crossad_text_smd`:

```powershell
# Fast parity check + short train/eval smoke run
d:\AIC_lab\TSAD\DADA\repo\.venv\Scripts\python.exe train_eval.py `
  --stage baseline_check --max_eval_batches 2 --fast_eval --exp_name smoke_parity

d:\AIC_lab\TSAD\DADA\repo\.venv\Scripts\python.exe train_eval.py `
  --stage train --epochs 1 --max_train_batches 2 --max_eval_batches 2 `
  --fast_eval --exp_name smoke_train
```

Outputs are written to `checkpoints/<exp_name>/best.pth` and `results/<exp_name>/{metrics.json,comparison.csv,history.json}`. `pretrained/checkpoint.pth` is never modified.

## Colab Execution

1. Upload `exp_002_crossad_text_smd/` to Google Drive at `MyDrive/TSAD/exp_002_crossad_text_smd` (or push to GitHub).
2. Open `colab_run.ipynb` in Colab with a GPU runtime (L4 / A100 / T4).
3. Run cells 1–7 in order; Cell 2 copies the project to `/content/exp_002_crossad_text_smd` so training avoids Drive I/O bottlenecks, and Cell 7 copies `checkpoints/` + `results/` back to Drive and zips `results/`.

## Baseline Reference (CrossAD SMD, Seed 0)

| Metric | Value |
| --- | ---: |
| `AUC_ROC` | `0.782254` |
| `AUC_PR` | `0.186410` |
| `F1_best` | `0.241196` |
| `P_best` | `0.184685` |
| `R_best` | `0.347541` |
| `ACC_best` | `0.909095` |
| `R_AUC_ROC` | `0.842115` |
| `R_AUC_PR` | `0.258887` |
| `VUS_ROC` | `0.857971` |
| `VUS_PR` | `0.234413` |
