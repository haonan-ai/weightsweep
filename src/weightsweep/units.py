"""Byte size, duration parsing/formatting, and model identifier normalization helpers."""

from __future__ import annotations

import re
from datetime import datetime, timezone

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgtpe]?i?b?)?\s*$", re.IGNORECASE)
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdwy])\s*$", re.IGNORECASE)

_SIZE_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
    "p": 1024**5,
    "pb": 1024**5,
    "pib": 1024**5,
}

_DURATION_MULTIPLIERS: dict[str, float] = {
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
    "w": 7 * 86400.0,
    "y": 365 * 86400.0,
}

_QUANT_RE = re.compile(
    r"(?:^|[-_.:])((?:iq[1-4]_[a-z0-9]+|q[2-8]_[01km](?:_[sml])?|q[2-8]|fp16|fp32|bf16|fp8|f16|f32|int8|int4|awq|gptq))(?:$|[-_.:])",
    re.IGNORECASE,
)


def parse_size(spec: str) -> int:
    """Parse human size strings such as '500M', '100G', '1.5GiB', or '0' into integer bytes."""
    m = _SIZE_RE.match(spec)
    if not m:
        raise ValueError(f"Invalid byte size specification: {spec!r} (examples: 500M, 20G, 1.5TiB)")
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    mult = _SIZE_MULTIPLIERS.get(unit)
    if mult is None:
        raise ValueError(f"Unsupported size unit in {spec!r}")
    return int(val * mult)


def format_size(num_bytes: int) -> str:
    """Format byte counts into concise binary units (B, KB, MB, GB, TB)."""
    sign = "-" if num_bytes < 0 else ""
    val = float(abs(num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if val < 1024.0 or unit == "PB":
            if unit == "B":
                return f"{sign}{int(val)} B"
            return f"{sign}{val:.1f} {unit}"
        val /= 1024.0
    return f"{sign}{val:.1f} PB"


def parse_duration_seconds(spec: str) -> float:
    """Parse human duration strings such as '30d', '12h', '2w', '90m' into seconds."""
    m = _DURATION_RE.match(spec)
    if not m:
        raise ValueError(f"Invalid duration specification: {spec!r} (examples: 30d, 12h, 2w)")
    val = float(m.group(1))
    unit = m.group(2).lower()
    return val * _DURATION_MULTIPLIERS[unit]


def format_age(mtime_epoch: float, *, now_epoch: float | None = None) -> str:
    """Format an epoch mtime as a concise relative age ('3d', '14h', '2mo')."""
    if mtime_epoch <= 0:
        return "unknown"
    ref = datetime.now(timezone.utc).timestamp() if now_epoch is None else now_epoch
    delta = max(0.0, ref - mtime_epoch)
    if delta < 60:
        return f"{int(delta)}s"
    if delta < 3600:
        return f"{int(delta // 60)}m"
    if delta < 86400:
        return f"{int(delta // 3600)}h"
    if delta < 60 * 86400:
        return f"{int(delta // 86400)}d"
    if delta < 365 * 86400:
        return f"{int(delta // (30 * 86400))}mo"
    return f"{delta / (365 * 86400):.1f}y"


def extract_quantization(name: str) -> str | None:
    """Extract quantization tag (e.g., Q4_K_M, Q8_0, FP16, BF16, AWQ) from a filename or tag."""
    stem = re.sub(r"\.(?:gguf|safetensors|bin|pt|pth|onnx)$", "", name, flags=re.IGNORECASE)
    m = _QUANT_RE.search(stem)
    return m.group(1).upper() if m else None


def normalize_model_family(raw_name: str) -> str:
    """Normalize cross-ecosystem model names into a canonical family key for overlap detection.

    Examples:
      'meta-llama/Meta-Llama-3.1-8B-Instruct-GGUF' -> 'llama-3.1-8b-instruct'
      'library/llama3.1:8b-instruct-q4_K_M'       -> 'llama-3.1-8b-instruct'
      'Qwen/Qwen2.5-7B-Instruct'                  -> 'qwen-2.5-7b-instruct'
    """
    s = raw_name.strip().lower()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    s = re.sub(r"\.(?:gguf|safetensors|bin|pt|pth|onnx)$", "", s)
    s = s.replace(":", "-").replace("_", "-")
    # Strip common wrapper prefixes/suffixes
    s = re.sub(r"^(?:meta-|google-|mistralai-|qwen-|microsoft-|deepseek-ai-)", "", s)
    # Remove quantization tokens and '-gguf' / '-hf' / '-mlx' suffixes
    s = re.sub(
        r"-(?:gguf|hf|mlx|awq|gptq|iq[1-4]-[a-z0-9]+|q[2-8]-[01km](?:-[sml])?|q[2-8]|fp16|fp32|bf16|f16|f32|latest)(?=-|$)",
        "",
        s,
    )
    # Normalize 'llama3.1' -> 'llama-3.1', 'qwen2.5' -> 'qwen-2.5'
    s = re.sub(r"([a-z])(\d)", r"\1-\2", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s
