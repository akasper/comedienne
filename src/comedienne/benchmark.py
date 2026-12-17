"""Benchmark against labeled manifest clips."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from comedienne.analyze import analyze_source
from comedienne.cache import AnalysisCache
from comedienne.config import AnalyzeParams, default_model

EventType = Literal["laughter", "applause"]


@dataclass
class LabeledEvent:
    type: EventType
    start_sec: float
    end_sec: float
    intensity: float | None = None


@dataclass
class ManifestItem:
    source: str
    labels: list[LabeledEvent]
    models: list[str] | None = None


def load_manifest(path: Path) -> list[ManifestItem]:
    data = json.loads(path.read_text())
    items = data.get("items") or data
    out: list[ManifestItem] = []
    for raw in items:
        labels = [
            LabeledEvent(
                type=le["type"],
                start_sec=float(le["start_sec"]),
                end_sec=float(le["end_sec"]),
                intensity=float(le["intensity"]) if le.get("intensity") is not None else None,
            )
            for le in raw.get("labels") or []
        ]
        out.append(
            ManifestItem(
                source=raw["source"],
                labels=labels,
                models=raw.get("models"),
            )
        )
    return out


def _interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    if union <= 0:
        return 0.0
    return inter / union


def _match_events(
    predicted: list[dict[str, Any]],
    labeled: list[LabeledEvent],
    *,
    iou_threshold: float = 0.3,
    etype: EventType,
) -> tuple[list[tuple[dict, LabeledEvent]], list[dict], list[LabeledEvent]]:
    preds = [p for p in predicted if p["type"] == etype]
    labs = [lab for lab in labeled if lab.type == etype]
    matched_p: set[int] = set()
    matched_l: set[int] = set()
    pairs: list[tuple[dict, LabeledEvent]] = []
    for pi, p in enumerate(preds):
        best = -1.0
        best_li = -1
        for li, lab in enumerate(labs):
            if li in matched_l:
                continue
            iou = _interval_iou(p["start_sec"], p["end_sec"], lab.start_sec, lab.end_sec)
            if iou > best:
                best = iou
                best_li = li
        if best >= iou_threshold and best_li >= 0:
            pairs.append((p, labs[best_li]))
            matched_p.add(pi)
            matched_l.add(best_li)
    false_pos = [p for i, p in enumerate(preds) if i not in matched_p]
    false_neg = [lab for i, lab in enumerate(labs) if i not in matched_l]
    return pairs, false_pos, false_neg


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def intensity_errors(pairs: list[tuple[dict, LabeledEvent]]) -> dict[str, float]:
    diffs: list[float] = []
    pred_vals: list[float] = []
    lab_vals: list[float] = []
    for pred, lab in pairs:
        if lab.intensity is None:
            continue
        pv = float(pred["intensity"])
        lv = float(lab.intensity)
        diffs.append(abs(pv - lv))
        pred_vals.append(pv)
        lab_vals.append(lv)
    if not diffs:
        return {"mae": 0.0, "correlation": 0.0, "pairs": 0}
    mae = float(np.mean(diffs))
    if len(pred_vals) >= 2:
        corr = float(np.corrcoef(pred_vals, lab_vals)[0, 1])
        if np.isnan(corr):
            corr = 0.0
    else:
        corr = 0.0
    return {"mae": round(mae, 4), "correlation": round(corr, 4), "pairs": len(diffs)}


def run_benchmark(
    manifest_path: Path,
    *,
    models: list[str] | None = None,
    ollama_host: str | None = None,
    params: AnalyzeParams | None = None,
    cache: AnalysisCache | None = None,
    no_cache: bool = False,
) -> dict[str, Any]:
    items = load_manifest(manifest_path)
    params = params or AnalyzeParams()
    cache = AnalysisCache(None if no_cache else None, enabled=not no_cache)
    default_m = default_model()
    report_models = models or []

    results: list[dict[str, Any]] = []

    for item in items:
        item_models = item.models or report_models or [default_m]
        for model in item_models:
            t0 = time.perf_counter()
            out = analyze_source(
                item.source,
                model=model,
                ollama_host=ollama_host,
                params=params,
                cache=cache,
            )
            elapsed = time.perf_counter() - t0
            tw = out["stats"]["total_windows"] or 1
            per_win = elapsed / tw
            duration_60 = 3600.0
            # Approximate window count for a 60-minute file with the same hop/window.
            n_win_60 = max(1, int((duration_60 - 0.25) // params.hop_sec))
            est_60_sec = per_win * n_win_60

            per_type_metrics: dict[str, Any] = {}
            for et in ("laughter", "applause"):
                pairs, fp, fn = _match_events(out["events"], item.labels, etype=et)  # type: ignore
                prf = _prf(len(pairs), len(fp), len(fn))
                int_err = intensity_errors(pairs)
                per_type_metrics[et] = {**prf, "intensity": int_err, "tp": len(pairs)}

            results.append(
                {
                    "source": item.source,
                    "model": model,
                    "metrics": per_type_metrics,
                    "latency": {
                        "elapsed_sec": round(elapsed, 3),
                        "sec_per_window": round(per_win, 4),
                        "est_minutes_per_60min_video": round(est_60_sec / 60, 2),
                    },
                    "stats": out["stats"],
                }
            )

    return {
        "schema_version": "1.0",
        "manifest": str(manifest_path),
        "results": results,
    }


def format_benchmark_table(report: dict[str, Any]) -> str:
    lines = ["Benchmark summary", "================="]
    for row in report.get("results") or []:
        src = row["source"][:40]
        model = row["model"]
        lines.append(f"\n{src} @ {model}")
        for et, m in row.get("metrics", {}).items():
            lines.append(
                f"  {et}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
                f"MAE={m['intensity']['mae']:.3f}"
            )
        lat = row.get("latency") or {}
        lines.append(
            f"  latency: {lat.get('sec_per_window')} s/window, "
            f"~{lat.get('est_minutes_per_60min_video')} min per 60-min video"
        )
    return "\n".join(lines)