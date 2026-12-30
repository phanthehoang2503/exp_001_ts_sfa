"""Standalone end-to-end verification suite for exp_002_crossad_text_smd."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from crossad_core.Basic_CrossAD import Model as CrossADBackbone
from data_smd import SMDClipDataset, VALID_COND_MODES, build_smd_dataloaders, load_smd_arrays
from modules.crossad_multimodal import CrossADMultimodal
from types import SimpleNamespace

ALL_SFA_MODES = ("adaptive", "channel", "temporal", "sum", "gated_residual")
ALL_ALIGN_LOSSES = ("infonce", "cosine", "hybrid", "none")
ALL_TRAIN_MODES = ("adapter_only", "adapter_plus_decoder", "full_finetune")


def load_backbone_cfg() -> dict:
    with open(HERE / "configs" / "model_configs_0.json", "r", encoding="utf-8") as f:
        return json.load(f)


def check_data_and_clip_assets() -> tuple[dict, torch.Tensor]:
    raw = load_smd_arrays(HERE / "data")
    expected_shapes = {
        "train": (566724, 38),
        "val": (141681, 38),
        "test": (708420, 38),
        "test_label": (708420,),
    }
    for key, exp in expected_shapes.items():
        arr = raw[key]
        assert arr.shape == exp, f"{key} shape {arr.shape} != {exp}"
        assert np.isfinite(arr).all(), f"Non-finite values in smd_prepared.npz[{key}]"

    uniq_labels = set(np.unique(raw["test_label"]).tolist())
    assert uniq_labels.issubset({0, 1}), f"Unexpected test_label values: {uniq_labels}"
    assert int(raw["test_label"].sum()) > 0, "test_label has zero positive anomalies"

    expected_clips = {
        "train_clip": (2951, 512),
        "val_clip": (737, 512),
        "test_clip": (3689, 512),
    }
    for key, exp in expected_clips.items():
        t = raw[key]
        assert tuple(t.shape) == exp, f"{key} shape {tuple(t.shape)} != {exp}"
        assert torch.isfinite(t).all().item(), f"Non-finite values in {key}"

    # Verify build_smd_dataloaders computes text_mean strictly from train_clip.
    _, _, _, meta = build_smd_dataloaders(
        data_dir=HERE / "data",
        seq_len=192,
        train_step=16,
        eval_step=192,
        batch_size=16,
        eval_batch_size=16,
        cond_mode="curr",
        num_workers=0,
        pin_memory=False,
        max_train_windows=32,
        max_eval_windows=32,
    )
    expected_mean = raw["train_clip"].mean(dim=0)
    mean_diff = float((meta["text_mean"] - expected_mean).abs().max().item())
    assert mean_diff < 1e-6, f"text_mean mismatch vs train_clip mean: {mean_diff:.3e}"
    assert len(meta["test_labels"]) == 32 * 192, f"Unexpected trimmed test_labels len: {len(meta['test_labels'])}"

    print(
        "[PASS] (a) Data & CLIP assets: "
        f"train={raw['train'].shape}, val={raw['val'].shape}, test={raw['test'].shape}, "
        f"clips=({len(raw['train_clip'])}/{len(raw['val_clip'])}/{len(raw['test_clip'])}x512), "
        f"zero NaNs/Infs, train-only text_mean diff={mean_diff:.2e}"
    )
    return raw, expected_mean


def check_pretrained_loading(backbone_cfg: dict, text_mean: torch.Tensor) -> dict[str, int]:
    ckpt_path = HERE / "pretrained" / "checkpoint.pth"
    assert ckpt_path.exists(), f"Missing pretrained checkpoint: {ckpt_path}"
    model = CrossADMultimodal(backbone_cfg, {"sfa_mode": "adaptive"}, text_mean=text_mean)
    info = model.load_pretrained_backbone(ckpt_path)
    assert info["loaded_keys"] == 130, f"Expected 130 loaded keys, got {info}"
    assert info["stripped_thop_keys"] == 74, f"Expected 74 stripped thop keys, got {info}"
    print(f"[PASS] (b) Pretrained checkpoint load (strict=True): {info}")
    return info


@torch.inference_mode()
def check_step0_parity(
    backbone_cfg: dict,
    raw: dict,
    text_mean: torch.Tensor,
    device: torch.device,
) -> None:
    ckpt_path = HERE / "pretrained" / "checkpoint.pth"
    ds = SMDClipDataset(raw["test"], raw["test_clip"], seq_len=192, step=192, cond_mode="curr", max_windows=8)
    xs, ts = zip(*(ds[i] for i in range(8)))
    x_batch = torch.stack(xs, dim=0).to(device)
    t_batch = torch.stack(ts, dim=0).to(device)

    raw_backbone = CrossADBackbone(SimpleNamespace(**backbone_cfg)).to(device)
    raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    clean_sd = {k: v for k, v in raw_ckpt.items() if not k.endswith(("total_ops", "total_params"))}
    raw_backbone.load_state_dict(clean_sd, strict=True)
    raw_backbone.eval()

    raw_recon_loss, _ = raw_backbone.forward(x_batch)
    raw_infer_score = raw_backbone.infer(x_batch)[0].float().mean(dim=-1)

    diffs: dict[str, float] = {}
    for sfa_mode in ALL_SFA_MODES:
        model = CrossADMultimodal(backbone_cfg, {"sfa_mode": sfa_mode}, text_mean=text_mean)
        model.load_pretrained_backbone(ckpt_path)
        model.to(device).eval()

        mm_fwd = model.forward(x_batch, t_batch)
        mm_inf = model.infer(x_batch, t_batch)

        fwd_diff = float((mm_fwd["recon_loss"].float() - raw_recon_loss.float()).abs().max().item())
        inf_diff = float((mm_inf["point_recon_score"].float() - raw_infer_score).abs().max().item())
        max_diff = max(fwd_diff, inf_diff)
        diffs[sfa_mode] = max_diff
        assert max_diff < 1e-5, f"Step-0 parity failed for sfa_mode={sfa_mode}: max_abs_diff={max_diff:.3e}"

    summary = ", ".join(f"{k}={v:.2e}" for k, v in diffs.items())
    print(f"[PASS] (c) Step-0 identity parity ({device.type}, <1e-5): {summary}")


def check_grad_flow_and_frozen_ema(
    backbone_cfg: dict,
    raw: dict,
    text_mean: torch.Tensor,
    device: torch.device,
) -> dict[str, dict[str, int]]:
    ckpt_path = HERE / "pretrained" / "checkpoint.pth"
    ds = SMDClipDataset(raw["train"], raw["train_clip"], seq_len=192, step=16, cond_mode="curr", max_windows=16)
    xs, ts = zip(*(ds[i] for i in range(8)))
    x_batch = torch.stack(xs, dim=0).to(device)
    t_batch = torch.stack(ts, dim=0).to(device)

    param_summary: dict[str, dict[str, int]] = {}
    for train_mode in ALL_TRAIN_MODES:
        torch.manual_seed(42)
        model = CrossADMultimodal(
            backbone_cfg,
            {"sfa_mode": "adaptive", "align_loss_type": "infonce", "align_weight": 0.1},
            text_mean=text_mean,
        )
        model.load_pretrained_backbone(ckpt_path)
        counts = model.configure_trainable(train_mode, freeze_context_net=True)
        param_summary[train_mode] = counts
        model.to(device).train()

        assert not model.backbone.context_net.training, f"context_net should be eval in {train_mode}"

        ema_count_before = model.backbone.context_net.extractor.ema_count.detach().clone()
        ema_dw_before = model.backbone.context_net.extractor.ema_dw.detach().clone()
        ctx_before = model.backbone.context_net.extractor.context.detach().clone()
        frozen_before = {
            name: p.detach().clone()
            for name, p in model.backbone.named_parameters()
            if not p.requires_grad
        }

        groups = model.get_param_groups(adapter_lr=1e-3, backbone_lr=2e-5, weight_decay=1e-5)
        opt = torch.optim.AdamW(groups)

        # Run 2 steps so both zero-init output layers (step 1) and upstream layers (step 2) receive grads.
        align_nonzero = 0
        fusion_nonzero = 0
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = model.forward(x_batch, t_batch)
            loss = out["loss"]
            assert torch.isfinite(loss).item(), f"Non-finite loss in {train_mode}: {loss}"
            loss.backward()

            for name, p in model.named_parameters():
                if not p.requires_grad:
                    assert p.grad is None, f"Frozen param {name} unexpectedly got grad in {train_mode}"
                elif p.grad is not None:
                    assert torch.isfinite(p.grad).all().item(), f"Non-finite grad on {name} in {train_mode}"

            align_nonzero = sum(
                1 for p in model.align.parameters() if p.grad is not None and p.grad.abs().max().item() > 0
            )
            fusion_nonzero = sum(
                1 for p in model.fusion.parameters() if p.grad is not None and p.grad.abs().max().item() > 0
            )
            opt.step()

        assert align_nonzero > 0, f"align received zero grads in {train_mode}"
        assert fusion_nonzero > 0, f"fusion received zero grads in {train_mode}"

        ema_diff = float((model.backbone.context_net.extractor.ema_count - ema_count_before).abs().max().item())
        dw_diff = float((model.backbone.context_net.extractor.ema_dw - ema_dw_before).abs().max().item())
        ctx_diff = float((model.backbone.context_net.extractor.context - ctx_before).abs().max().item())
        assert ema_diff == 0.0 and dw_diff == 0.0 and ctx_diff == 0.0, (
            f"context_net EMA drifted in {train_mode}: ema={ema_diff}, dw={dw_diff}, ctx={ctx_diff}"
        )

        for name, p_before in frozen_before.items():
            p_now = dict(model.backbone.named_parameters())[name]
            assert float((p_now - p_before).abs().max().item()) == 0.0, f"Frozen param {name} mutated in {train_mode}"

    # Also verify non-zero gradient flow across all 5 sfa_modes (catches double-zero saddle points).
    for sfa_mode in ALL_SFA_MODES:
        torch.manual_seed(42)
        m = CrossADMultimodal(backbone_cfg, {"sfa_mode": sfa_mode, "align_loss_type": "infonce"}, text_mean=text_mean)
        m.load_pretrained_backbone(ckpt_path)
        m.configure_trainable("adapter_only", freeze_context_net=True)
        m.to(device).train()
        opt = torch.optim.AdamW(m.get_param_groups(adapter_lr=1e-3, backbone_lr=2e-5))
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            m.forward(x_batch, t_batch)["loss"].backward()
            nonzero = sum(1 for p in m.fusion.parameters() if p.grad is not None and p.grad.abs().max().item() > 0)
            opt.step()
        assert nonzero > 0, f"TSModifiedSFA(sfa_mode={sfa_mode!r}) received zero gradients (saddle point)"

    summary = ", ".join(
        f"{m}={c['trainable_params']:,}/{c['total_params']:,}" for m, c in param_summary.items()
    )
    print(f"[PASS] (d) Grad flow (5 sfa_modes + 3 train_modes) & frozen EMA (diff=0.0): {summary}")
    return param_summary


def check_vae_and_control_beta(
    backbone_cfg: dict,
    raw: dict,
    text_mean: torch.Tensor,
    device: torch.device,
) -> None:
    ckpt_path = HERE / "pretrained" / "checkpoint.pth"
    ds = SMDClipDataset(raw["train"], raw["train_clip"], seq_len=192, step=16, cond_mode="curr", max_windows=8)
    xs, ts = zip(*(ds[i] for i in range(8)))
    x_batch = torch.stack(xs, dim=0).to(device)
    t_batch = torch.stack(ts, dim=0).to(device)

    model = CrossADMultimodal(
        backbone_cfg,
        {"sfa_mode": "adaptive", "use_vae": True, "vae_target_kl": 0.5, "vae_init_beta": 1e-4},
        text_mean=text_mean,
    )
    model.load_pretrained_backbone(ckpt_path)
    model.configure_trainable("adapter_plus_decoder", freeze_context_net=True)
    model.to(device)

    # Eval identity parity with use_vae=True.
    model.eval()
    with torch.inference_mode():
        mm_score = model.infer(x_batch, t_batch)["point_recon_score"].float()
        raw_score = model.backbone.infer(x_batch)[0].float().mean(dim=-1)
        eval_diff = float((mm_score - raw_score).abs().max().item())
    assert eval_diff < 1e-5, f"VAE step-0 eval parity failed: {eval_diff:.3e}"

    # Training forward/backward.
    model.train()
    opt = torch.optim.AdamW(model.get_param_groups(adapter_lr=1e-3, backbone_lr=2e-5))
    opt.zero_grad(set_to_none=True)
    out = model.forward(x_batch, t_batch)
    assert torch.isfinite(out["loss"]).item() and torch.isfinite(out["kl_loss"]).item()
    assert out["kl_loss"].item() > 0.0, f"Expected positive KL loss, got {out['kl_loss'].item()}"
    out["loss"].backward()
    assert model.vae_head is not None
    vae_grads = sum(
        1 for p in model.vae_head.parameters() if p.grad is not None and p.grad.abs().max().item() > 0
    )
    assert vae_grads > 0, "vae_head received zero gradients"
    opt.step()

    # ControlVAE beta update checks.
    beta0 = model.vae_head.beta
    model.vae_head.update_kl_beta(5.0)  # above target_kl=0.5 -> beta should rise
    beta_hi = model.vae_head.beta
    assert beta_hi > beta0, f"Expected beta to increase above target_kl: {beta0} -> {beta_hi}"

    model.vae_head.kl_ema = 0.05
    model.vae_head.update_kl_beta(0.05)  # below target_kl=0.5 -> beta should drop
    beta_lo = model.vae_head.beta
    assert beta_lo < beta_hi, f"Expected beta to decrease below target_kl: {beta_hi} -> {beta_lo}"

    model.vae_head.update_kl_beta(float("nan"))
    assert math.isfinite(model.vae_head.beta) and model.vae_head.beta == beta_lo

    print(
        f"[PASS] (e) ResidualVAEHead + ControlVAE: eval_diff={eval_diff:.2e}, "
        f"kl={out['kl_loss'].item():.4f}, beta={beta0:.2e}->{beta_hi:.2e}->{beta_lo:.2e}"
    )


def check_cond_modes_and_align_losses(
    backbone_cfg: dict,
    raw: dict,
    text_mean: torch.Tensor,
    device: torch.device,
) -> None:
    # 1) All 4 cond_modes on dataset.
    emb_by_mode: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for cm in VALID_COND_MODES:
        ds = SMDClipDataset(raw["val"], raw["val_clip"], seq_len=192, step=192, cond_mode=cm, seed=42, max_windows=4)
        x0, t0 = ds[0]
        x1, t1 = ds[1]
        assert tuple(x0.shape) == (192, 38) and tuple(t0.shape) == (512,)
        assert torch.isfinite(t0).all().item() and torch.isfinite(t1).all().item()
        emb_by_mode[cm] = (t0, t1)

    assert torch.allclose(emb_by_mode["curr"][0], raw["val_clip"][0])
    assert torch.allclose(emb_by_mode["curr"][1], raw["val_clip"][1])
    assert torch.allclose(emb_by_mode["past"][0], raw["val_clip"][0])
    assert torch.allclose(emb_by_mode["past"][1], raw["val_clip"][0])
    assert float(emb_by_mode["zero"][0].abs().max().item()) == 0.0
    assert abs(float(emb_by_mode["random"][0].norm().item()) - 1.0) < 1e-4

    # 2) All 4 align_loss_types on model (B=4 and edge case B=1).
    ckpt_path = HERE / "pretrained" / "checkpoint.pth"
    ds_curr = SMDClipDataset(raw["val"], raw["val_clip"], seq_len=192, step=192, cond_mode="curr", max_windows=4)
    xs, ts = zip(*(ds_curr[i] for i in range(4)))
    x4 = torch.stack(xs, dim=0).to(device)
    t4 = torch.stack(ts, dim=0).to(device)

    loss_vals: dict[str, float] = {}
    for al in ALL_ALIGN_LOSSES:
        m = CrossADMultimodal(backbone_cfg, {"sfa_mode": "adaptive", "align_loss_type": al}, text_mean=text_mean)
        m.load_pretrained_backbone(ckpt_path)
        m.configure_trainable("adapter_only", freeze_context_net=True)
        m.to(device).train()

        out4 = m.forward(x4, t4)
        assert torch.isfinite(out4["loss"]).item() and torch.isfinite(out4["align_loss"]).item()
        out4["loss"].backward()
        if al == "none":
            assert out4["align_loss"].item() == 0.0, f"Expected 0 align_loss for 'none', got {out4['align_loss'].item()}"
        else:
            assert out4["align_loss"].item() > 0.0, f"Expected >0 align_loss for {al}"
        loss_vals[al] = float(out4["align_loss"].item())

        # B=1 fallback safety check.
        m.zero_grad(set_to_none=True)
        out1 = m.forward(x4[:1], t4[:1])
        assert torch.isfinite(out1["loss"]).item() and torch.isfinite(out1["align_loss"]).item()

        m.eval()
        with torch.inference_mode():
            inf = m.infer(x4, t4)
            assert tuple(inf["point_recon_score"].shape) == (4, 192)
            assert tuple(inf["window_align_score"].shape) == (4,)

    summary = ", ".join(f"{k}={v:.4f}" for k, v in loss_vals.items())
    print(f"[PASS] (f) 4 cond_modes & 4 align_loss_types (B=4 & B=1): {summary}")


def check_checkpoint_roundtrip(
    backbone_cfg: dict,
    raw: dict,
    text_mean: torch.Tensor,
    device: torch.device,
) -> None:
    ckpt_path = HERE / "pretrained" / "checkpoint.pth"
    ds = SMDClipDataset(raw["test"], raw["test_clip"], seq_len=192, step=192, cond_mode="curr", max_windows=4)
    xs, ts = zip(*(ds[i] for i in range(4)))
    x_batch = torch.stack(xs, dim=0).to(device)
    t_batch = torch.stack(ts, dim=0).to(device)

    m1 = CrossADMultimodal(backbone_cfg, {"sfa_mode": "adaptive", "use_vae": True}, text_mean=text_mean)
    m1.load_pretrained_backbone(ckpt_path)
    m1.configure_trainable("adapter_plus_decoder", freeze_context_net=True)
    m1.to(device).train()

    # Take 1 optimizer step so adapter weights are non-zero before roundtrip save/load.
    opt = torch.optim.AdamW(m1.get_param_groups(adapter_lr=1e-3, backbone_lr=2e-5))
    opt.zero_grad(set_to_none=True)
    m1.forward(x_batch, t_batch)["loss"].backward()
    opt.step()
    m1.eval()

    with torch.inference_mode():
        ref = m1.infer(x_batch, t_batch)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_file = Path(tmpdir) / "roundtrip.pth"
        torch.save({"model_state_dict": m1.state_dict()}, save_file)

        m2 = CrossADMultimodal(backbone_cfg, {"sfa_mode": "adaptive", "use_vae": True}, text_mean=None)
        payload = torch.load(save_file, map_location="cpu", weights_only=False)
        m2.load_state_dict(payload["model_state_dict"], strict=True)
        m2.to(device).eval()

        with torch.inference_mode():
            got = m2.infer(x_batch, t_batch)

    recon_diff = float((ref["point_recon_score"] - got["point_recon_score"]).abs().max().item())
    align_diff = float((ref["window_align_score"] - got["window_align_score"]).abs().max().item())
    assert recon_diff < 1e-6 and align_diff < 1e-6, (
        f"Roundtrip parity failed: recon_diff={recon_diff:.3e}, align_diff={align_diff:.3e}"
    )
    print(f"[PASS] (g) Checkpoint save/reload roundtrip parity: recon_diff={recon_diff:.2e}, align_diff={align_diff:.2e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test for exp_002_crossad_text_smd")
    parser.add_argument("--device", type=str, default=None, help="Force 'cpu' or 'cuda'")
    return parser.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== exp_002_crossad_text_smd smoke_test (device={device}, torch={torch.__version__}) ===")

    backbone_cfg = load_backbone_cfg()
    raw, text_mean = check_data_and_clip_assets()
    check_pretrained_loading(backbone_cfg, text_mean)
    check_step0_parity(backbone_cfg, raw, text_mean, device)
    check_grad_flow_and_frozen_ema(backbone_cfg, raw, text_mean, device)
    check_vae_and_control_beta(backbone_cfg, raw, text_mean, device)
    check_cond_modes_and_align_losses(backbone_cfg, raw, text_mean, device)
    check_checkpoint_roundtrip(backbone_cfg, raw, text_mean, device)

    elapsed = time.perf_counter() - t0
    print(f"=== ALL 7 SMOKE TESTS PASSED in {elapsed:.2f}s (device={device}) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
