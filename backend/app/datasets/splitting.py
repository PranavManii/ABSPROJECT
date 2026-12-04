"""Scientific dataset splitting (stratified, Bemis-Murcko scaffold, nested CV) and leakage guards."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from app.core.exceptions import DataLeakageError, ValidationError
from app.db.models import DatasetRecord


def stratified_random_split(
    records: list[DatasetRecord],
    stratify_field: str = "target_hia_binary",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Split records by unique InChIKey (preventing duplicate leakage) with stratification."""
    if val_ratio + test_ratio >= 0.9:
        raise ValidationError("val_ratio + test_ratio must be < 0.9.")

    # Deduplicate by InChIKey before splitting so duplicates never span splits
    by_ik: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        by_ik[rec.inchikey].append(rec)

    unique_keys = list(by_ik.keys())
    labels = []
    for ik in unique_keys:
        val = getattr(by_ik[ik][0], stratify_field, None)
        labels.append(int(val) if val is not None else -1)

    can_stratify = len(set(labels)) > 1 and all(labels.count(c) >= 2 for c in set(labels))
    strat = labels if can_stratify else None

    train_val_keys, test_keys = train_test_split(
        unique_keys, test_size=test_ratio, random_state=seed, stratify=strat
    )
    rel_val = val_ratio / (1.0 - test_ratio)
    train_val_labels = [labels[unique_keys.index(k)] for k in train_val_keys]
    can_strat_tv = len(set(train_val_labels)) > 1 and all(
        train_val_labels.count(c) >= 2 for c in set(train_val_labels)
    )
    train_keys, val_keys = train_test_split(
        train_val_keys,
        test_size=rel_val,
        random_state=seed,
        stratify=train_val_labels if can_strat_tv else None,
    )

    return {
        "train": [r.id for k in train_keys for r in by_ik[k]],
        "val": [r.id for k in val_keys for r in by_ik[k]],
        "test": [r.id for k in test_keys for r in by_ik[k]],
    }


def scaffold_split(
    records: list[DatasetRecord],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Bemis-Murcko scaffold split ensuring all compounds sharing a scaffold or InChIKey stay in one split."""
    if val_ratio + test_ratio >= 0.9:
        raise ValidationError("val_ratio + test_ratio must be < 0.9.")

    # Group by InChIKey first so duplicate/tautomeric entries share one scaffold assignment.
    by_ik: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        by_ik[rec.inchikey].append(rec)

    scaffold_groups: dict[str, list[DatasetRecord]] = defaultdict(list)
    for ik, ik_recs in by_ik.items():
        scaff = next((r.murcko_scaffold for r in ik_recs if r.murcko_scaffold), "") or ik
        scaffold_groups[scaff].extend(ik_recs)

    # Sort deterministically by group size descending, with tie-breaking seeded shuffle
    rng = np.random.default_rng(seed)
    scaff_items = list(scaffold_groups.items())
    rng.shuffle(scaff_items)
    scaff_items.sort(key=lambda item: len(item[1]), reverse=True)

    total = len(records)
    train_target = total * (1.0 - val_ratio - test_ratio)
    val_target = total * val_ratio

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    for _, group in scaff_items:
        g_ids = [r.id for r in group]
        if len(train_ids) + len(g_ids) <= train_target or (
            len(train_ids) == 0 and len(g_ids) < total
        ):
            train_ids.extend(g_ids)
        elif len(val_ids) + len(g_ids) <= val_target or len(val_ids) == 0:
            val_ids.extend(g_ids)
        else:
            test_ids.extend(g_ids)

    return {"train": train_ids, "val": val_ids, "test": test_ids}


def nested_cv_splits(
    records: list[DatasetRecord],
    outer_folds: int = 5,
    inner_folds: int = 3,
    target_field: str = "target_hia_binary",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate nested cross-validation folds grouped by unique InChIKey."""
    by_ik: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        by_ik[rec.inchikey].append(rec)

    unique_keys = np.array(list(by_ik.keys()))
    y = np.array(
        [
            int(getattr(by_ik[k][0], target_field) or 0)
            for k in unique_keys
        ]
    )
    n_outer = min(outer_folds, max(2, len(unique_keys) // 2))
    outer_skf = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    folds: list[dict[str, Any]] = []

    for outer_idx, (train_idx, test_idx) in enumerate(outer_skf.split(unique_keys, y)):
        outer_train_keys = unique_keys[train_idx]
        outer_test_keys = unique_keys[test_idx]
        outer_train_y = y[train_idx]

        n_inner = min(inner_folds, max(2, len(outer_train_keys) // 2))
        inner_skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed + outer_idx)
        inner_list = []
        for in_tr, in_val in inner_skf.split(outer_train_keys, outer_train_y):
            inner_list.append(
                {
                    "train_ids": [r.id for k in outer_train_keys[in_tr] for r in by_ik[k]],
                    "val_ids": [r.id for k in outer_train_keys[in_val] for r in by_ik[k]],
                }
            )
        folds.append(
            {
                "outer_fold": outer_idx,
                "train_ids": [r.id for k in outer_train_keys for r in by_ik[k]],
                "test_ids": [r.id for k in outer_test_keys for r in by_ik[k]],
                "inner_folds": inner_list,
            }
        )
    return folds


def verify_no_leakage(
    records: list[DatasetRecord],
    assignments: dict[str, list[str]],
    check_scaffolds: bool = False,
    external_inchikeys: set[str] | None = None,
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Verify zero InChIKey / canonical SMILES / optional scaffold overlap across splits."""
    rec_map = {r.id: r for r in records}
    split_iks: dict[str, set[str]] = {}
    split_smiles: dict[str, set[str]] = {}
    split_scaffolds: dict[str, set[str]] = {}

    for split_name, rec_ids in assignments.items():
        iks = {rec_map[rid].inchikey for rid in rec_ids if rid in rec_map}
        smis = {rec_map[rid].canonical_smiles for rid in rec_ids if rid in rec_map}
        scaffs = {
            rec_map[rid].murcko_scaffold
            for rid in rec_ids
            if rid in rec_map and rec_map[rid].murcko_scaffold
        }
        split_iks[split_name] = iks
        split_smiles[split_name] = smis
        split_scaffolds[split_name] = scaffs

    overlaps: dict[str, Any] = {}
    split_names = list(assignments.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            ik_overlap = sorted(split_iks[a] & split_iks[b])
            smi_overlap = sorted(split_smiles[a] & split_smiles[b])
            scaff_overlap = sorted(split_scaffolds[a] & split_scaffolds[b]) if check_scaffolds else []
            if ik_overlap or smi_overlap or scaff_overlap:
                overlaps[f"{a}_vs_{b}"] = {
                    "inchikey_overlap": ik_overlap,
                    "smiles_overlap": smi_overlap,
                    "scaffold_overlap": scaff_overlap,
                }

    if external_inchikeys:
        test_iks = split_iks.get("test", set())
        ext_overlap = sorted(test_iks & external_inchikeys)
        if ext_overlap:
            overlaps["test_vs_external_pretraining"] = {"inchikey_overlap": ext_overlap}

    passed = len(overlaps) == 0
    report = {"passed": passed, "overlaps": overlaps}
    if not passed and raise_on_failure:
        raise DataLeakageError("Data leakage detected across dataset splits.", details=report)
    return report
