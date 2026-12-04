"""Pretrained BioFusion-MoE checkpoint discovery, compatibility verification, and registration."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import ModelArtifact
from app.ml.inference import load_checkpoint

_BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRETRAINED_CHECKPOINT = _BACKEND_ROOT / "artifacts" / "models" / "tdc_multitask" / "biofusion_moe.pt"
DEFAULT_PRETRAINED_METRICS = _BACKEND_ROOT / "artifacts" / "models" / "tdc_multitask" / "metrics.json"
PREFERRED_HYBRID_CHECKPOINT = _BACKEND_ROOT / "artifacts" / "models" / "tdc_hob_v3" / "biofusion_hybrid_v3.pt"
PREFERRED_HYBRID_REPORT = _BACKEND_ROOT / "artifacts" / "models" / "tdc_hob_v3" / "hybrid_validation_report.json"
V3_NEURAL_CHECKPOINT = _BACKEND_ROOT / "artifacts" / "models" / "tdc_hob_v3" / "biofusion_moe.pt"

_COMPAT_CACHE: dict[str, tuple[float, bool]] = {}
_COMPAT_LOCK = threading.Lock()


def is_compatible_pretrained_checkpoint(checkpoint_path: str | Path) -> bool:
    """Return True if `checkpoint_path` exists and loads cleanly as a BioFusionMoE checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        return False
    resolved = path.resolve()
    mtime = resolved.stat().st_mtime
    with _COMPAT_LOCK:
        cached = _COMPAT_CACHE.get(str(resolved))
        if cached is not None and cached[0] == mtime:
            return cached[1]
    try:
        load_checkpoint(resolved)
        ok = True
    except Exception:
        ok = False
    with _COMPAT_LOCK:
        _COMPAT_CACHE[str(resolved)] = (mtime, ok)
    return ok


def build_tdc_artifact_metadata(summary: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `config_json` and `metrics_json` payloads from a TDC training `metrics.json` or `hybrid_validation_report.json`."""
    summary = summary or {}
    if "seed42" in summary and isinstance(summary["seed42"], dict) and "metrics" in summary["seed42"]:
        s42 = summary["seed42"]
        m42 = s42["metrics"]
        metrics_top = {
            ep: m42[ep].get("test_at_0.5", {})
            for ep in ("hia_binary", "hob_20")
            if ep in m42
        }
        metrics_tuned = {
            ep: m42[ep].get("test_at_tuned", {})
            for ep in ("hia_binary", "hob_20")
            if ep in m42
        }
        thresholds = {
            ep: {"threshold": m42[ep].get("decision_threshold", 0.5)}
            for ep in ("hia_binary", "hob_20")
            if ep in m42
        }
        config_json = {
            "training_dataset": "TDC multitask ADME (4,798 unique InChIKey records, scaffold-split seed=42)",
            "architecture": "BioFusion-MoE v3 + CatBoost + BalancedRandomForest (Hybrid)",
            "weights": {ep: m42[ep].get("weights") for ep in ("hia_binary", "hob_20") if ep in m42},
            "decision_thresholds": thresholds,
            "continuous_hia_supported": False,
            "continuous_hob_supported": False,
            "hob20_label_proxy": (
                "Bioavailability_Ma oral-bioavailability labels are mapped to the "
                "HOB>20% task as a documented proxy, not a direct HOB measurement."
            ),
        }
        metrics_json = {
            **metrics_top,
            "decision_thresholds": thresholds,
            "metrics_at_tuned_threshold": metrics_tuned,
            "conformal": {ep: m42[ep].get("conformal") for ep in ("hia_binary", "hob_20") if ep in m42},
        }
        return config_json, metrics_json

    config_json = {
        "training_dataset": "TDC multitask ADME",
        "split": summary.get("split"),
        "split_after_conformer_filter": summary.get("split_after_conformer_filter"),
        "excluded_conformer_failures": len(summary.get("excluded_smiles", [])),
        "elapsed_seconds": summary.get("elapsed_seconds"),
        "decision_thresholds": summary.get("decision_thresholds", {}),
        "hob20_label_proxy": (
            "Bioavailability_Ma oral-bioavailability labels are mapped to the "
            "HOB>20% task as a documented proxy, not a direct HOB measurement."
        ),
        **summary.get("config", {}),
    }
    metrics_json = {
        **summary.get("metrics", {}),
        "decision_thresholds": summary.get("decision_thresholds", {}),
        "metrics_at_tuned_threshold": summary.get("metrics_tuned", {}),
    }
    return config_json, metrics_json


def _portable_checkpoint_path(checkpoint: Path) -> str:
    """Store paths inside backend/ relative to backend/ for cross-machine portability."""
    resolved = checkpoint.resolve()
    try:
        return resolved.relative_to(_BACKEND_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _same_checkpoint_path(a: str | None, b: Path) -> bool:
    if not a:
        return False
    try:
        pa = Path(a)
        if not pa.is_absolute():
            pa = (_BACKEND_ROOT / pa).resolve()
        else:
            pa = pa.resolve()
        return pa == b.resolve()
    except OSError:
        return False


def ensure_pretrained_production_model(
    db: Session,
    project_id: str,
    checkpoint_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    dataset_id: str | None = None,
    dataset_version: str = "1.0.0",
    version: str | None = None,
    name: str | None = None,
    stage: str = "production",
    force_promote: bool = False,
) -> ModelArtifact | None:
    """Ensure `project_id` has a compatible pretrained `production` BioFusion-MoE artifact.

    When called without explicit `checkpoint_path`, prefers `biofusion_hybrid_v3.pt` (`3.1.0-tdc-hybrid`)
    when available and valid, while preserving `2.0.0-tdc` (`tdc_multitask/biofusion_moe.pt`)
    reversibly in the project registry.
    """
    auto_select = checkpoint_path is None
    if auto_select and PREFERRED_HYBRID_CHECKPOINT.is_file() and is_compatible_pretrained_checkpoint(PREFERRED_HYBRID_CHECKPOINT):
        checkpoint = PREFERRED_HYBRID_CHECKPOINT.resolve()
        resolved_version = version or "3.1.0-tdc-hybrid"
        resolved_name = name or "BioFusion-MoE-Hybrid"
        resolved_metrics = Path(metrics_path or PREFERRED_HYBRID_REPORT)
    else:
        checkpoint = Path(checkpoint_path or DEFAULT_PRETRAINED_CHECKPOINT).resolve()
        resolved_version = version or "2.0.0-tdc"
        resolved_name = name or "BioFusion-MoE"
        resolved_metrics = Path(metrics_path or DEFAULT_PRETRAINED_METRICS)

    if not is_compatible_pretrained_checkpoint(checkpoint):
        return None

    existing = (
        db.query(ModelArtifact)
        .filter(ModelArtifact.project_id == project_id)
        .order_by(ModelArtifact.created_at.desc())
        .all()
    )
    existing_prod = next((m for m in existing if m.stage == "production"), None)
    matching = next(
        (m for m in existing if m.version == resolved_version and _same_checkpoint_path(m.artifact_path, checkpoint)),
        None,
    )

    if matching is not None:
        changed = False
        portable_path = _portable_checkpoint_path(checkpoint)
        if matching.artifact_path != portable_path:
            matching.artifact_path = portable_path
            changed = True
        if dataset_id and matching.dataset_id is None:
            matching.dataset_id = dataset_id
            matching.dataset_version = dataset_version
            changed = True
        if stage == "production" and (existing_prod is None or (force_promote and matching.id != existing_prod.id)):
            for m in existing:
                if m.stage == "production" and m.id != matching.id:
                    m.stage = "archived"
            matching.stage = "production"
            matching.is_validated = True
            changed = True
        if changed:
            db.commit()
            db.refresh(matching)
        return matching

    if stage == "production" and existing_prod is not None and not force_promote:
        return existing_prod

    if stage == "production":
        for m in existing:
            if m.stage == "production":
                m.stage = "archived"

    summary: dict[str, Any] = {}
    if resolved_metrics.is_file():
        try:
            summary = json.loads(resolved_metrics.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    config_json, metrics_json = build_tdc_artifact_metadata(summary)
    cal_report: dict[str, Any] = {}
    if "seed42" in summary and isinstance(summary["seed42"], dict):
        cal_report = summary["seed42"].get("calibration_report", {}) or {}
    else:
        try:
            ckpt_obj = load_checkpoint(checkpoint)
            cal_report = getattr(ckpt_obj, "calibration_report", {}) or {}
        except Exception:
            cal_report = {}

    artifact = ModelArtifact(
        project_id=project_id,
        name=resolved_name,
        version=resolved_version,
        architecture_type=resolved_name,
        stage=stage,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        config_json=config_json,
        metrics_json=metrics_json,
        calibration_json=cal_report,
        artifact_path=_portable_checkpoint_path(checkpoint),
        is_validated=(stage == "production"),
    )
    db.add(artifact)
    db.commit()
    db.refresh(artifact)

    # Also keep legacy 2.0.0-tdc reversibly registered when auto-selecting 3.1.0-tdc-hybrid
    if auto_select and resolved_version != "2.0.0-tdc" and DEFAULT_PRETRAINED_CHECKPOINT.is_file():
        if not any(_same_checkpoint_path(m.artifact_path, DEFAULT_PRETRAINED_CHECKPOINT) for m in existing):
            ensure_pretrained_production_model(
                db=db,
                project_id=project_id,
                checkpoint_path=DEFAULT_PRETRAINED_CHECKPOINT,
                metrics_path=DEFAULT_PRETRAINED_METRICS,
                dataset_id=dataset_id,
                dataset_version=dataset_version,
                version="2.0.0-tdc",
                name="BioFusion-MoE",
                stage="archived",
                force_promote=False,
            )

    return artifact
