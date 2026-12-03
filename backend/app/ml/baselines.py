"""OralAbsPredict Baseline Reproduction & Classical/Deep Standalone Benchmark Suite."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from catboost import CatBoostClassifier

from app.ml.metrics import evaluate_classification
from app.ml.models.graph_encoder import GraphEncoder
from app.ml.models.sequence_encoder import SequenceEncoder
from app.molecular.descriptors import (
    compute_fingerprints,
    compute_mordred_descriptors,
    compute_rdkit_descriptors,
    CORE_PHYSICOCHEMICAL_NAMES,
)
from app.molecular.graph_builder import mol_to_pyg_data
from torch_geometric.data import Batch


def _get_lgbm_classifier():
    """Lazy-import LGBMClassifier, preloading bundled libomp on macOS if available."""
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier
    except OSError:
        import ctypes
        import importlib.util
        from pathlib import Path

        for pkg in ("sklearn", "torch"):
            spec = importlib.util.find_spec(pkg)
            if spec and spec.origin:
                base = Path(spec.origin).parent
                for cand in (base / ".dylibs" / "libomp.dylib", base / "lib" / "libomp.dylib"):
                    if cand.exists():
                        try:
                            ctypes.CDLL(str(cand))
                            from lightgbm import LGBMClassifier

                            return LGBMClassifier
                        except OSError:
                            pass
        return None


BASELINE_MODELS = (
    "logistic_regression",
    "random_forest",
    "balanced_random_forest",
    "svm",
    "lightgbm",
    "catboost",
    "basic_ann",
    "standalone_transformer",
    "standalone_gnn",
)


def extract_oralabspredict_features(
    smiles_list: list[str],
    feature_mode: str = "auto",
    endpoint: str = "target_hia_binary",
) -> np.ndarray:
    """Extract features matching OralAbsPredict (Pore & Roy 2026) conventions:
    - HIA: FCFP2 count vectors
    - HOB 20%: FCFP4 count vectors
    - HOB 50%: Mordred / physicochemical descriptors
    """
    if feature_mode == "auto":
        if "hob_20" in endpoint:
            mode = "fcfp4"
        elif "hob_50" in endpoint:
            mode = "mordred_phys"
        else:
            mode = "fcfp2"
    else:
        mode = feature_mode

    rows: list[np.ndarray] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES in baseline feature extraction: {smi}")
        if mode == "fcfp2":
            vec = compute_fingerprints(mol)["vectors"]["fcfp2"]
        elif mode == "fcfp4":
            vec = compute_fingerprints(mol)["vectors"]["fcfp4"]
        else:
            rd = compute_rdkit_descriptors(mol)
            base_vals = [rd[k] for k in CORE_PHYSICOCHEMICAL_NAMES]
            # Append subset of deterministic Mordred descriptors if available
            mord = compute_mordred_descriptors(mol, max_descriptors=64)
            mord_vals = [mord[k] for k in sorted(mord.keys())]
            vec = np.asarray(base_vals + mord_vals, dtype=np.float32)
        rows.append(vec)

    max_len = max(len(r) for r in rows)
    padded = np.zeros((len(rows), max_len), dtype=np.float32)
    for i, r in enumerate(rows):
        padded[i, : len(r)] = r
    return padded


class BasicANNClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_basic_ann(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int = 42) -> np.ndarray:
    torch.manual_seed(seed)
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(imp.fit_transform(X_tr))
    X_te_s = scaler.transform(imp.transform(X_te))

    model = BasicANNClassifier(X_tr_s.shape[1])
    pos = max(float(np.sum(y_tr == 1)), 1.0)
    neg = max(float(np.sum(y_tr == 0)), 1.0)
    pos_weight = torch.tensor(neg / pos, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    xt = torch.tensor(X_tr_s, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    model.train()
    for _ in range(40):
        opt.zero_grad()
        loss = criterion(model(xt), yt)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X_te_s, dtype=torch.float32))).numpy()
    return probs


def _train_standalone_transformer(
    smiles_tr: list[str], y_tr: np.ndarray, smiles_te: list[str], seed: int = 42
) -> np.ndarray:
    torch.manual_seed(seed)
    enc = SequenceEncoder(out_dim=64, use_pretrained_hf=False)
    head = nn.Linear(64, 1)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    yt = torch.tensor(y_tr, dtype=torch.float32)
    enc.train()
    head.train()
    for _ in range(20):
        opt.zero_grad()
        emb = enc.encode_smiles(smiles_tr, device=torch.device("cpu"))
        loss = criterion(head(emb).squeeze(-1), yt)
        loss.backward()
        opt.step()
    enc.eval()
    head.eval()
    with torch.no_grad():
        emb_te = enc.encode_smiles(smiles_te, device=torch.device("cpu"))
        return torch.sigmoid(head(emb_te).squeeze(-1)).numpy()


def _train_standalone_gnn(
    smiles_tr: list[str], y_tr: np.ndarray, smiles_te: list[str], seed: int = 42
) -> np.ndarray:
    torch.manual_seed(seed)
    tr_batch = Batch.from_data_list([mol_to_pyg_data(Chem.MolFromSmiles(s)) for s in smiles_tr])
    te_batch = Batch.from_data_list([mol_to_pyg_data(Chem.MolFromSmiles(s)) for s in smiles_te])
    enc = GraphEncoder(out_dim=64, hidden_dim=64, num_layers=2, heads=4)
    head = nn.Linear(64, 1)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    yt = torch.tensor(y_tr, dtype=torch.float32)
    enc.train()
    head.train()
    for _ in range(20):
        opt.zero_grad()
        emb = enc(tr_batch.x, tr_batch.edge_index, tr_batch.edge_attr, tr_batch.pe, tr_batch.batch)
        loss = criterion(head(emb).squeeze(-1), yt)
        loss.backward()
        opt.step()
    enc.eval()
    head.eval()
    with torch.no_grad():
        emb_te = enc(te_batch.x, te_batch.edge_index, te_batch.edge_attr, te_batch.pe, te_batch.batch)
        return torch.sigmoid(head(emb_te).squeeze(-1)).numpy()


def run_baseline_benchmark(
    smiles_train: list[str],
    y_train: np.ndarray,
    smiles_test: list[str],
    y_test: np.ndarray,
    endpoint: str = "target_hia_binary",
    model_names: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and evaluate selected baseline models cleanly without test leakage."""
    selected = model_names or list(BASELINE_MODELS)
    X_train = extract_oralabspredict_features(smiles_train, feature_mode="auto", endpoint=endpoint)
    X_test = extract_oralabspredict_features(smiles_test, feature_mode="auto", endpoint=endpoint)
    # Ensure identical column counts if Mordred varied
    min_cols = min(X_train.shape[1], X_test.shape[1])
    X_train = X_train[:, :min_cols]
    X_test = X_test[:, :min_cols]

    results: dict[str, Any] = {}
    fitted_artifacts: dict[str, Any] = {}

    for mname in selected:
        if mname == "logistic_regression":
            clf = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ])
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)[:, 1]
            fitted_artifacts[mname] = clf
        elif mname == "random_forest":
            clf = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=seed)),
            ])
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)[:, 1]
            fitted_artifacts[mname] = clf
        elif mname == "balanced_random_forest":
            clf = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clf", BalancedRandomForestClassifier(n_estimators=150, random_state=seed)),
            ])
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)[:, 1]
            fitted_artifacts[mname] = clf
        elif mname == "svm":
            clf = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", SVC(probability=True, class_weight="balanced", random_state=seed)),
            ])
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)[:, 1]
            fitted_artifacts[mname] = clf
        elif mname == "lightgbm":
            lgbm_cls = _get_lgbm_classifier()
            if lgbm_cls is not None:
                clf = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("clf", lgbm_cls(n_estimators=100, class_weight="balanced", random_state=seed, verbose=-1)),
                ])
            else:
                clf = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("clf", HistGradientBoostingClassifier(max_iter=100, class_weight="balanced", random_state=seed)),
                ])
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)[:, 1]
            fitted_artifacts[mname] = clf
        elif mname == "catboost":
            imp = SimpleImputer(strategy="median")
            X_tr_i = imp.fit_transform(X_train)
            X_te_i = imp.transform(X_test)
            cb = CatBoostClassifier(iterations=120, auto_class_weights="Balanced", random_seed=seed, verbose=0)
            cb.fit(X_tr_i, y_train)
            probs = cb.predict_proba(X_te_i)[:, 1]
            fitted_artifacts[mname] = (imp, cb)
        elif mname == "basic_ann":
            probs = _train_basic_ann(X_train, y_train, X_test, seed=seed)
        elif mname == "standalone_transformer":
            probs = _train_standalone_transformer(smiles_train, y_train, smiles_test, seed=seed)
        elif mname == "standalone_gnn":
            probs = _train_standalone_gnn(smiles_train, y_train, smiles_test, seed=seed)
        else:
            continue

        results[mname] = evaluate_classification(y_test, probs)

    return {"metrics": results, "artifacts": fitted_artifacts}
