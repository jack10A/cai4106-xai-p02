"""FastAPI backend for P02 Medical Fact Tracer."""

from __future__ import annotations

import os
import sys
import csv
import json
import hashlib
import threading
import numpy as np
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure project root is importable when running from web/backend
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from p02_tracing_core import (  # noqa: E402
    COMPS,
    DEFAULT_NOISE_MULT,
    DEFAULT_SEED,
    DEFAULT_WINDOW,
    MAX_SEEDS,
    MODEL_NAMES,
    MODEL_RUN_LOCK,
    default_paraphrases,
    encode_target,
    get_model,
    model_status,
    peaks_per_component,
    run_full_trace,
    trace as gaussian_trace,
    validate_inputs,
)

app = FastAPI(title="P02 Medical Fact Tracer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Trace-Cache"],
)

# In-memory LRU cache for completed traces. Repeating the same run (or
# restoring the last run) should not cost another 1-2 minutes on CPU.
TRACE_CACHE_MAX = max(1, int(os.environ.get("XAI_TRACE_CACHE_SIZE", "8")))
_TRACE_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_TRACE_CACHE_LOCK = threading.Lock()


class TraceRequest(BaseModel):
    model_name: Literal["gpt2-medium", "gpt2-large"] = "gpt2-medium"
    subject: str = Field(default="Hepatitis")
    continuation: str = Field(default=" is an inflammation of the")
    target: str = Field(default=" liver")
    swap_subject: str = Field(default="Glaucoma")
    noise_mult: float = Field(default=DEFAULT_NOISE_MULT, ge=0.1, le=20.0)
    window: int = Field(default=DEFAULT_WINDOW, ge=0, le=10)
    seed: int = Field(default=DEFAULT_SEED, ge=0, le=9999)
    # Optional explicit seed set for seed-averaged heatmaps. When omitted the
    # single `seed` value is used (original behaviour).
    seeds: List[Annotated[int, Field(ge=0, le=9999)]] = Field(default_factory=list, max_length=MAX_SEEDS)
    # Optional foil token for the logit-difference metric (single token, with
    # its leading space). Blank = strongest non-target prediction on the swap run.
    foil: str = Field(default="", max_length=64)


def _trace_cache_key(req: TraceRequest) -> str:
    payload = {
        "model_name": req.model_name,
        "subject": req.subject,
        "continuation": req.continuation,
        "target": req.target,
        "swap_subject": req.swap_subject,
        "noise_mult": req.noise_mult,
        "window": req.window,
        # `seed` only matters when no explicit seed set is given.
        "seed": None if req.seeds else req.seed,
        "seeds": sorted(set(req.seeds)),
        "foil": req.foil,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class EditRequest(BaseModel):
    model_name: Literal["gpt2-medium", "gpt2-large"]
    layer: int = Field(ge=0, le=35)
    subject: str = Field(min_length=1, max_length=256)
    continuation: str = Field(min_length=1, max_length=512)
    target: str = Field(min_length=1, max_length=64)
    new_target: str = Field(min_length=1, max_length=64)
    control: str = Field(min_length=1, max_length=512)


@app.post("/api/rome-edit")
def live_rome(req: EditRequest):
    from web.backend.live_rome import run_edit
    try:
        return run_edit(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/rome-results")
def rome_results() -> Dict[str, Any]:
    """Read the saved notebook ROME comparison without loading either model."""
    result_path = os.environ.get(
        "ROME_RESULTS_PATH",
        os.path.join(ROOT, "outputs", "rome_multifact_medium_vs_large.csv"),
    )
    if not os.path.isfile(result_path):
        return {"available": False, "records": [], "summary": [],
                "message": "ROME results CSV not found. Run the notebook study and place its CSV at outputs/rome_multifact_medium_vs_large.csv, or set ROME_RESULTS_PATH."}

    numeric_fields = {
        "layer", "tracing_selected_layer", "target_probability_before",
        "target_probability_after_edit_prompt", "target_gain_edit_prompt",
        "mean_heldout_paraphrase_gain", "original_target_probability_before",
        "original_target_probability_after", "locality_kl", "optimized_delta_norm",
    }
    records: List[Dict[str, Any]] = []
    with open(result_path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            parsed: Dict[str, Any] = dict(row)
            for key in numeric_fields:
                value = row.get(key, "")
                try:
                    parsed[key] = int(float(value)) if key in {"layer", "tracing_selected_layer"} else float(value)
                except (TypeError, ValueError):
                    parsed[key] = None
            records.append(parsed)

    groups: Dict[tuple, Dict[str, Any]] = {}
    for row in records:
        key = (row.get("model"), row.get("layer_condition"))
        group = groups.setdefault(key, {"model": key[0], "layer_condition": key[1],
                                         "n": 0, "target_gain": [], "heldout_gain": [], "locality_kl": []})
        group["n"] += 1
        for source, target in [("target_gain_edit_prompt", "target_gain"),
                               ("mean_heldout_paraphrase_gain", "heldout_gain"),
                               ("locality_kl", "locality_kl")]:
            value = row.get(source)
            if isinstance(value, (int, float)):
                group[target].append(value)
    summary = []
    for group in groups.values():
        summary.append({
            "model": group["model"], "layer_condition": group["layer_condition"], "n": group["n"],
            "mean_target_gain": sum(group["target_gain"]) / len(group["target_gain"]) if group["target_gain"] else None,
            "mean_heldout_gain": sum(group["heldout_gain"]) / len(group["heldout_gain"]) if group["heldout_gain"] else None,
            "mean_locality_kl": sum(group["locality_kl"]) / len(group["locality_kl"]) if group["locality_kl"] else None,
        })
    return {"available": bool(records), "records": records, "summary": summary,
            "n_records": len(records), "source": os.path.basename(result_path)}


@app.get("/api/experiment-results")
def experiment_results() -> Dict[str, Any]:
    """Serve the notebook's portable CSV/JSON/figure bundle to the dashboard."""
    bundle_root = Path(os.environ.get("XAI_RESULTS_DIR", os.path.join(ROOT, "gui_results"))).resolve()
    manifest_path = bundle_root / "manifest.json"
    if not manifest_path.is_file():
        return {"available": False, "artifacts": [],
                "message": "Experiment bundle not found. Run the notebook's final packaging cell and extract gui_experiment_results.zip into the project folder."}
    try:
        import json
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Could not read experiment manifest: {exc}")
    for artifact in manifest.get("artifacts", []):
        if artifact.get("kind") == "figure" and artifact.get("relative_path"):
            artifact["asset_url"] = "/api/experiment-assets/" + quote(artifact["relative_path"], safe="/")
    manifest["available"] = True
    return manifest


@app.get("/api/extra-stats")
def extra_stats() -> Dict[str, Any]:
    """Post-hoc cluster-bootstrap / equivalence / top-1 results written by scripts/extra_stats.py."""
    bundle_root = Path(os.environ.get("XAI_RESULTS_DIR", os.path.join(ROOT, "gui_results"))).resolve()
    path = bundle_root / "artifacts" / "extra_stats" / "extra_stats.json"
    if not path.is_file():
        return {"available": False,
                "message": "Run `python scripts/extra_stats.py` from the project root to create these statistics."}
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Could not read extra statistics: {exc}")
    return {"available": True, **data}


@app.get("/api/experiment-assets/{asset_path:path}")
def experiment_asset(asset_path: str) -> FileResponse:
    """Serve only files inside the extracted GUI bundle's artifact directory."""
    bundle_root = Path(os.environ.get("XAI_RESULTS_DIR", os.path.join(ROOT, "gui_results"))).resolve()
    assets_root = (bundle_root / "artifacts").resolve()
    requested = (assets_root / asset_path).resolve()
    if not requested.is_relative_to(assets_root) or not requested.is_file():
        raise HTTPException(status_code=404, detail="Experiment asset not found")
    return FileResponse(requested)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    with _TRACE_CACHE_LOCK:
        cached = len(_TRACE_CACHE)
    return {
        "ok": True,
        **model_status(),
        "models": list(MODEL_NAMES),
        "components": COMPS,
        "max_seeds": MAX_SEEDS,
        "trace_cache_entries": cached,
        "trace_cache_max": TRACE_CACHE_MAX,
    }


@app.post("/api/validate")
def validate(req: TraceRequest) -> Dict[str, Any]:
    try:
        with MODEL_RUN_LOCK:
            info = validate_inputs(req.subject, req.continuation, req.target, req.swap_subject,
                                   model_name=req.model_name)
        if info["target_token_count"] != 1:
            raise ValueError("Target must encode as exactly one token. Choose a single-token answer, including its leading space.")
        return {"ok": True, "model_name": req.model_name, **info}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/trace")
def trace(req: TraceRequest, response: Response) -> Dict[str, Any]:
    cache_key = _trace_cache_key(req)
    with _TRACE_CACHE_LOCK:
        cached = _TRACE_CACHE.get(cache_key)
        if cached is not None:
            _TRACE_CACHE.move_to_end(cache_key)
    if cached is not None:
        response.headers["X-Trace-Cache"] = "hit"
        return cached

    try:
        with MODEL_RUN_LOCK:
            info = validate_inputs(req.subject, req.continuation, req.target, req.swap_subject,
                                   model_name=req.model_name)
            if info["target_token_count"] != 1:
                raise ValueError("Target must encode as exactly one token. Choose a single-token answer, including its leading space.")
            if not info["same_length"]:
                raise ValueError(
                    f"Swap prompt token length mismatch: prompt has {info['prompt_token_count']} tokens, "
                    f"swap prompt has {info['swap_prompt_token_count']} tokens. "
                    "Use a swap subject with the same tokenized length."
                )
            result = run_full_trace(
                subject=req.subject,
                continuation=req.continuation,
                target=req.target,
                swap_subject=req.swap_subject,
                noise_mult=req.noise_mult,
                window=req.window,
                seed=req.seed,
                seeds=req.seeds or None,
                model_name=req.model_name,
                foil=req.foil or None,
            )
        payload = {"ok": True, **result}
        with _TRACE_CACHE_LOCK:
            _TRACE_CACHE[cache_key] = payload
            _TRACE_CACHE.move_to_end(cache_key)
            while len(_TRACE_CACHE) > TRACE_CACHE_MAX:
                _TRACE_CACHE.popitem(last=False)
        response.headers["X-Trace-Cache"] = "miss"
        return payload
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Trace failed: {e}")


class ParaphraseTestRequest(BaseModel):
    model_name: Literal["gpt2-medium", "gpt2-large"] = "gpt2-medium"
    subject: str = Field(default="Hepatitis")
    continuation: str = Field(default=" is an inflammation of the")
    target: str = Field(default=" liver")
    noise_mult: float = Field(default=DEFAULT_NOISE_MULT, ge=0.1, le=20.0)
    window: int = Field(default=DEFAULT_WINDOW, ge=0, le=10)
    seed: int = Field(default=DEFAULT_SEED, ge=0, le=9999)
    # Optional explicit paraphrase continuations. When omitted, two heuristic
    # template rewrites of the original continuation are used.
    paraphrases: Optional[List[str]] = None


def _jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


@app.post("/api/paraphrase-test")
def paraphrase_test(req: ParaphraseTestRequest) -> Dict[str, Any]:
    """Trace the fact and heuristic paraphrases of it (Gaussian only) and
    compare where the peak lands. Same seed/noise for every variant so the
    differences come from the wording, not the corruption."""
    try:
        with MODEL_RUN_LOCK:
            variants: List[Dict[str, Any]] = []
            continuations = [" " + req.continuation.strip()]
            if req.paraphrases:
                continuations += [p if p.startswith(" ") else " " + p.strip() for p in req.paraphrases][:2]
            else:
                continuations += default_paraphrases(req.continuation)
            for cont in continuations:
                prompt = req.subject + cont
                model, _, _, L = get_model(req.model_name)
                tid = encode_target(model, req.target)
                subj_end = int(model.to_tokens(req.subject).shape[1])
                p_clean, p_corrupt, grids, _pref, _abl, _ko, _ld = gaussian_trace(
                    prompt, subj_end, tid, req.seed, req.noise_mult, req.window,
                    req.model_name, with_ablation=False,
                )
                peak = peaks_per_component(grids, p_corrupt, p_clean)
                top5 = {
                    comp: [int(l) for l in np.argsort(-grids[comp].max(axis=1))[:5]]
                    for comp in COMPS
                }
                variants.append({
                    "continuation": cont.strip(),
                    "prompt": prompt,
                    "p_clean": p_clean,
                    "p_corrupt": p_corrupt,
                    "peak": peak,
                    "top5_layers": top5,
                })
            comparison: Dict[str, Any] = {}
            original = variants[0]
            for comp in COMPS:
                peak_layers = [v["peak"][comp]["layer"] for v in variants]
                jaccards = [
                    _jaccard(set(original["top5_layers"][comp]), set(v["top5_layers"][comp]))
                    for v in variants[1:]
                ]
                comparison[comp] = {
                    "peak_layers": peak_layers,
                    "peak_tokens": [v["peak"][comp]["token_pos"] for v in variants],
                    "top5_layers": [v["top5_layers"][comp] for v in variants],
                    "jaccard_vs_original": jaccards,
                    "mean_jaccard": float(np.mean(jaccards)) if jaccards else 1.0,
                }
        return {"ok": True, "variants": variants, "comparison": comparison}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Paraphrase test failed: {e}")
