"""Time-series digest captioner mirroring tools/Modified-SFA-main/Modified-SFA-main/image_captioner.py."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from torch import nn

HERE = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = HERE / ".env"
DEFAULT_ENV_PATHS: tuple[Path, ...] = (
    DEFAULT_ENV_PATH,
    HERE.parent / "Modified-SFA-main" / "Modified-SFA-main" / ".env",
    *(
        (HERE.parents[1] / "tools" / "Modified-SFA-main" / "Modified-SFA-main" / ".env",)
        if len(HERE.parents) >= 2
        else ()
    ),
)


def _load_gemini_api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key.strip()
    for env_path in DEFAULT_ENV_PATHS:
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"^\s*GEMINI_API_KEY\s*=\s*['\"]?([^'\"\s#]+)['\"]?\s*$", line)
                if m:
                    return m.group(1).strip()
    return None


def _downsample_1d(arr: np.ndarray, n_pts: int = 20) -> list[float]:
    chunks = np.array_split(arr, n_pts)
    return [round(float(c.mean()), 2) for c in chunks]


def _trim_words(text: str, max_words: int = 40) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().strip('"').strip("'"))
    words = cleaned.split()
    return " ".join(words[:max_words])


def build_numeric_digest(window: np.ndarray, pca3: PCA, n_pts: int = 20) -> tuple[str, dict[str, float]]:
    """Build compact ~150-token numeric digest from one representative window (W, D)."""
    w, d = window.shape
    proj = pca3.transform(window)  # (W, min(3, D))
    pcs = [_downsample_1d(proj[:, i], n_pts) for i in range(proj.shape[1])]

    t = np.linspace(-0.5, 0.5, w, dtype=np.float32)
    t_norm = t / float(np.sum(t * t) + 1e-8)
    slopes = np.einsum("t,td->d", t_norm, window)
    mean_slope = float(np.mean(np.abs(slopes)))
    signed_pc1_slope = float(np.einsum("t,t->", t_norm, proj[:, 0]))
    vol = float(np.std(window))
    active_ch = int(np.sum(np.max(np.abs(window), axis=0) > 2.0))

    spec = np.abs(np.fft.rfft(window - window.mean(axis=0, keepdims=True), axis=0))[1:, :]
    spec_power = spec.mean(axis=1)
    if len(spec_power) > 0 and spec_power.sum() > 1e-8:
        peak_idx = int(np.argmax(spec_power))
        peak_share = float(spec_power[peak_idx] / spec_power.sum())
        dom_period = float(w / (peak_idx + 1))
    else:
        peak_share = 0.0
        dom_period = 0.0

    std_ch = window.std(axis=0)
    valid = std_ch > 1e-5
    if int(valid.sum()) >= 2:
        corr = np.corrcoef(window[:, valid].T)
        tri = np.abs(corr[np.triu_indices(corr.shape[0], k=1)])
        mean_abs_corr = float(np.nanmean(tri)) if len(tri) else 0.0
    else:
        mean_abs_corr = 0.0

    stats = {
        "signed_pc1_slope": round(signed_pc1_slope, 4),
        "mean_abs_slope": round(mean_slope, 4),
        "volatility": round(vol, 4),
        "dominant_period": round(dom_period, 2),
        "fft_peak_share": round(peak_share, 4),
        "active_channels": active_ch,
        "total_channels": d,
        "mean_abs_corr": round(mean_abs_corr, 4),
    }

    lines = [
        f"window_len={w}, channels={d}, active_gt_2sigma={active_ch}",
        f"pc1_slope={stats['signed_pc1_slope']}, mean_abs_slope={stats['mean_abs_slope']}, volatility={stats['volatility']}",
        f"dominant_period={stats['dominant_period']}, fft_peak_share={stats['fft_peak_share']}, mean_abs_corr={stats['mean_abs_corr']}",
    ]
    for i, seq in enumerate(pcs, start=1):
        lines.append(f"PC{i}: {seq}")
    return "\n".join(lines), stats


def template_caption(stats: dict[str, float]) -> str:
    """Deterministic fallback caption (0-cost offline debugging / smoke tests)."""
    s = stats["signed_pc1_slope"]
    trend = "rising trend" if s > 0.25 else ("falling trend" if s < -0.25 else "stable baseline")
    v = stats["volatility"]
    vol = "high volatility" if v > 1.2 else ("moderate fluctuations" if v > 0.6 else "low volatility")
    per = "clear periodic cycles" if stats["fft_peak_share"] > 0.12 else "mostly aperiodic dynamics"
    c = stats["mean_abs_corr"]
    coup = "strongly coupled channels" if c > 0.45 else ("moderately coupled channels" if c > 0.2 else "weakly coupled channels")
    act = int(stats["active_channels"])
    tot = int(stats["total_channels"])
    return (
        f"Multivariate regime with {trend}, {vol}, {per}, "
        f"{act} of {tot} channels exceeding two sigma, and {coup}."
    )


class TimeSeriesCaptioner(nn.Module):
    """Generate concise English regime descriptions for TS digests (mirrors ImageCaptioner)."""

    PROMPT = (
        "You are analyzing a multivariate server time-series cluster centroid digest.\n"
        "Summarize the operating regime and dynamics in ONE concise English sentence "
        "(at most {max_words} words) to guide short-term forecasting: mention trend, "
        "periodicity, volatility, active channel activity, and cross-channel coupling. "
        "Do NOT repeat raw arrays or speculate on root causes. Output ONLY the sentence.\n\n"
        "Digest:\n{digest}"
    )

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        provider: str = "gemini",
        openai_base_url: str = "http://localhost:11434/v1",
        openai_model: str = "qwen2.5:7b",
        max_words: int = 40,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.temperature = float(temperature)
        self.provider = provider
        self.openai_base_url = openai_base_url
        self.openai_model = openai_model
        self.max_words = int(max_words)
        self._client: Any = None
        self._gen_cfg: Any = None

    def _ensure_gemini_client(self) -> tuple[Any, Any]:
        if self._client is not None:
            return self._client, self._gen_cfg
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "Provider 'gemini' requires google-genai (`pip install google-genai`). "
                "Or use provider='openai_compat' / 'template'."
            ) from exc
        api_key = _load_gemini_api_key()
        if not api_key:
            raise RuntimeError(f"GEMINI_API_KEY not found in env or {DEFAULT_ENV_PATH}")
        self._client = genai.Client(api_key=api_key)
        self._gen_cfg = types.GenerateContentConfig(temperature=self.temperature)
        return self._client, self._gen_cfg

    def _call_gemini_with_retry(self, contents: str, label: str, json_mode: bool = False) -> str:
        from google.genai import types

        client, _ = self._ensure_gemini_client()
        cfg = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json" if json_mode else None,
        )
        delays = [5, 15, 30, 45, 60]
        last_err: Exception | None = None
        for attempt, delay in enumerate(delays):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=cfg,
                )
                text = (response.text or "").strip()
                if not text:
                    raise RuntimeError(f"Empty Gemini response at {label}.")
                return text
            except Exception as err:
                last_err = err
                msg = str(err).upper()
                if any(tok in msg for tok in ("401", "403", "INVALID_API_KEY", "API_KEY_INVALID", "NOT_FOUND")):
                    raise
                if attempt < len(delays) - 1:
                    wait = delay if ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg) else min(delay, 10)
                    print(f"  [gemini] retry {attempt + 1} for {label} in {wait}s ({type(err).__name__})", flush=True)
                    time.sleep(wait)
        raise RuntimeError(f"Gemini failed at {label}: {last_err}")

    def _caption_gemini(self, digest: str, idx: int) -> str:
        prompt = self.PROMPT.format(max_words=self.max_words, digest=digest)
        raw = self._call_gemini_with_retry(prompt, label=f"centroid {idx}", json_mode=False)
        caption = _trim_words(raw, self.max_words)
        if not caption:
            raise RuntimeError(f"Empty Gemini caption at index {idx}.")
        return caption

    def _caption_gemini_batch(self, digests: list[str], start_idx: int) -> list[str]:
        n = len(digests)
        numbered = "\n\n".join(f"[{i}] {d}" for i, d in enumerate(digests))
        prompt = (
            f"You are analyzing {n} multivariate server time-series cluster centroid digests.\n"
            f"For EACH digest [0]..[{n - 1}], summarize its operating regime and dynamics in ONE concise "
            f"English sentence (at most {self.max_words} words) to guide anomaly detection: mention trend, "
            "periodicity, volatility, active channel activity, and cross-channel coupling. "
            "Do NOT repeat raw arrays or speculate on root causes.\n"
            f"Return ONLY a JSON array of exactly {n} strings in the exact same order.\n\n"
            f"{numbered}"
        )
        raw = self._call_gemini_with_retry(prompt, label=f"batch {start_idx}..{start_idx + n - 1}", json_mode=True)
        # Strip optional markdown code fences before parsing
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list) and len(parsed) == n and all(isinstance(x, str) and x.strip() for x in parsed):
                return [_trim_words(x, self.max_words) for x in parsed]
        except json.JSONDecodeError:
            pass
        print(f"  [gemini] batch {start_idx}..{start_idx + n - 1} parse/len mismatch; falling back per-item", flush=True)
        return [self._caption_gemini(d, start_idx + i) for i, d in enumerate(digests)]

    def _caption_openai_compat(self, digest: str) -> str:
        prompt = self.PROMPT.format(max_words=self.max_words, digest=digest)
        url = self.openai_base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = json.dumps(
            {
                "model": self.openai_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": 80,
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return _trim_words(body["choices"][0]["message"]["content"], self.max_words)

    def forward(
        self,
        digests: list[str],
        stats_list: list[dict[str, float]] | None = None,
        batch_size: int = 16,
    ) -> list[str]:
        """Generate one concise caption per digest (batched for Gemini to avoid RPM limits)."""
        if self.provider == "template":
            if stats_list is None or len(stats_list) != len(digests):
                raise ValueError("stats_list matching digests length is required for provider='template'.")
            return [_trim_words(template_caption(st), self.max_words) for st in stats_list]

        captions: list[str] = []
        if self.provider == "gemini":
            for start in range(0, len(digests), batch_size):
                chunk = digests[start : start + batch_size]
                batch_caps = self._caption_gemini_batch(chunk, start)
                captions.extend(batch_caps)
                print(f"  [gemini] captioned {len(captions)}/{len(digests)}", flush=True)
            return captions

        for i, digest in enumerate(digests):
            if self.provider == "openai_compat":
                caption = self._caption_openai_compat(digest)
            else:
                raise ValueError(f"Unknown captioner provider: {self.provider}")
            if not caption:
                raise RuntimeError(f"Empty caption at index {i}.")
            captions.append(caption)
            if (i + 1) % 16 == 0 or (i + 1) == len(digests):
                print(f"  [{self.provider}] captioned {i + 1}/{len(digests)}", flush=True)
        return captions
