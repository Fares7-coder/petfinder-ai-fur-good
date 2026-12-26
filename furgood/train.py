"""Train all FurGood models. Single source of truth for notebook + app.

Models (all classical ML, CPU-only, no API costs):
1. Pawpularity regressor  - 12 photo flags -> 0-100 score
2. AdoptionSpeed regressor - profile features -> 0-4 speed
3. Fast-adoption classifier - profile features -> P(adopted within 30 days)
4. Bot/abuse classifier    - engagement session -> P(bot)

Baselines (mean predictor / Ridge / logistic) are reported in the metrics
so judges can see the lift is real, with 5-fold CV on held-out folds.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import (ADOPTION_FEATURES, BOT_FEATURES, PHOTO_FLAGS,
                       build_adoption_features, build_bot_features)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REAL_DIR = ROOT / "data" / "real"
SYNTH_DIR = ROOT / "data" / "synthetic"


def _rmse(a, b) -> float:
    return float(np.sqrt(mean_squared_error(a, b)))


def _reg_metrics(y_true, y_pred) -> dict:
    return {"rmse": round(_rmse(y_true, y_pred), 3),
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
            "r2": round(float(r2_score(y_true, y_pred)), 3)}


def _cv_reg(model_factory, X: pd.DataFrame, y: pd.Series) -> dict:
    pred = cross_val_predict(model_factory(), X, y, cv=KFold(5, shuffle=True, random_state=42))
    return _reg_metrics(y, pred)


def _find_real(*keywords: str) -> Path | None:
    for p in sorted(REAL_DIR.glob("*.csv")):
        if any(k.lower() in p.name.lower() for k in keywords):
            return p
    return None


def _load_adoption() -> tuple[pd.DataFrame, str]:
    """Real file wins if present; otherwise synthetic demo file."""
    real = _find_real("adoption")
    if real is not None:
        return pd.read_csv(real), f"real ({real.name})"
    from .synthetic import make_adoption
    return make_adoption(), "synthetic demo (shaped like real train.csv)"


def _load_pawpularity() -> tuple[pd.DataFrame, str]:
    real = _find_real("pawpularity", "pawpular")
    if real is not None:
        return pd.read_csv(real), f"real ({real.name})"
    from .synthetic import make_pawpularity
    return make_pawpularity(), "synthetic demo (shaped like real train.csv)"


def find_real_files() -> dict[str, str | None]:
    """Report which real starter files are present (used by the app banner)."""
    def pick(*names: str) -> str | None:
        for p in REAL_DIR.glob("*.csv"):
            if any(n.lower() in p.name.lower() for n in names):
                return p.name
        return None
    return {"adoption": pick("adoption"), "pawpularity": pick("pawpularity")}


def train_all(out_dir: Path | None = None, verbose: bool = True) -> dict:
    out_dir = Path(out_dir or MODELS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict = {}

    # ---- 1. Pawpularity -------------------------------------------------
    paw, paw_source = _load_pawpularity()
    flags = [c for c in PHOTO_FLAGS if c in paw.columns]
    Xp = paw[flags].fillna(0).astype(float)
    yp = paw["Pawpularity"].astype(float)
    hgb = lambda: HistGradientBoostingRegressor(  # noqa: E731
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=42)
    paw_factories = {
        "ridge": lambda: Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "hgb": hgb,
    }
    paw_cv = {k: _cv_reg(f, Xp, yp) for k, f in paw_factories.items()}
    paw_best = min(paw_cv, key=lambda k: paw_cv[k]["rmse"])  # CV picks the final model
    metrics["pawpularity"] = {
        "source": paw_source, "rows": int(len(paw)),
        "features": flags,
        "mean_baseline": _reg_metrics(yp, np.full_like(yp, yp.mean(), dtype=float)),
        "ridge_cv": paw_cv["ridge"], "hgb_cv": paw_cv["hgb"],
        "selected_model": paw_best,
    }
    paw_model = paw_factories[paw_best]().fit(Xp, yp)
    joblib.dump({"model": paw_model, "features": flags}, out_dir / "pawpularity_model.joblib")
    metrics["pawpularity"]["importances"] = _perm_importance(paw_model, Xp, yp, flags)

    # ---- 2/3. Adoption speed + fast adoption ----------------------------
    ado, ado_source = _load_adoption()
    Xa = pd.DataFrame([build_adoption_features(r) for r in ado.to_dict("records")])[ADOPTION_FEATURES]
    ya_speed = ado["AdoptionSpeed"].astype(int)
    ya_fast = (ya_speed <= 2).astype(int)  # adopted within 30 days

    speed_factories = {
        "ridge": lambda: Pipeline([("i", SimpleImputer(strategy="median")),
                                    ("s", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "hgb": hgb,
    }
    speed_cv = {k: _cv_reg(f, Xa, ya_speed.astype(float)) for k, f in speed_factories.items()}
    speed_best = min(speed_cv, key=lambda k: speed_cv[k]["rmse"])
    metrics["adoption"] = {
        "source": ado_source, "rows": int(len(ado)),
        "features": ADOPTION_FEATURES,
        "speed_mean_baseline": _reg_metrics(ya_speed, np.full(len(ya_speed), ya_speed.mean())),
        "speed_ridge_cv": speed_cv["ridge"], "speed_hgb_cv": speed_cv["hgb"],
        "speed_selected_model": speed_best,
        "speed_distribution": {str(k): int(v) for k, v in ya_speed.value_counts().sort_index().items()},
    }
    speed_model = speed_factories[speed_best]().fit(Xa, ya_speed.astype(float))
    joblib.dump({"model": speed_model, "features": ADOPTION_FEATURES},
                out_dir / "adoption_speed_model.joblib")
    metrics["adoption"]["importances"] = _perm_importance(speed_model, Xa, ya_speed.astype(float), ADOPTION_FEATURES)

    fast_factory = lambda: Pipeline([("i", SimpleImputer(strategy="median")),  # noqa: E731
                                     ("m", HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=42))])
    proba_cv = cross_val_predict(fast_factory(), Xa, ya_fast, cv=5, method="predict_proba")[:, 1]
    metrics["adoption"]["fast_auc_cv"] = round(float(roc_auc_score(ya_fast, proba_cv)), 3)
    logit_factory = lambda: Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),  # noqa: E731
                                      ("m", LogisticRegression(max_iter=1000))])
    logit_cv = cross_val_predict(logit_factory(), Xa, ya_fast, cv=5, method="predict_proba")[:, 1]
    metrics["adoption"]["fast_logit_auc_cv"] = round(float(roc_auc_score(ya_fast, logit_cv)), 3)
    fast_best = "hgb" if metrics["adoption"]["fast_auc_cv"] >= metrics["adoption"]["fast_logit_auc_cv"] else "logit"
    metrics["adoption"]["fast_selected_model"] = fast_best
    fast_model = (fast_factory() if fast_best == "hgb" else logit_factory()).fit(Xa, ya_fast)
    joblib.dump({"model": fast_model, "features": ADOPTION_FEATURES},
                out_dir / "fast_adoption_model.joblib")

    # ---- 4. Bot / abuse filter (always synthetic, documented) ----------
    from .synthetic import make_bot_logs
    bot = make_bot_logs()
    Xb = pd.DataFrame([build_bot_features(r) for r in bot.to_dict("records")])[BOT_FEATURES]
    yb = bot["is_bot"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.25, random_state=42, stratify=yb)
    bot_model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=42).fit(Xtr, ytr)
    proba = bot_model.predict_proba(Xte)[:, 1]
    metrics["bot_filter"] = {
        "source": "synthetic session logs (no real clickstream in starter data)",
        "rows": int(len(bot)), "bot_share": round(float(yb.mean()), 3),
        "auc_holdout": round(float(roc_auc_score(yte, proba)), 3),
        "features": BOT_FEATURES,
    }
    joblib.dump({"model": bot_model, "features": BOT_FEATURES}, out_dir / "bot_model.joblib")

    metrics["data_sources"] = {"pawpularity": paw_source, "adoption": ado_source}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(metrics, indent=2))
    return metrics


def _perm_importance(model, X: pd.DataFrame, y, names: list[str], seed: int = 42) -> dict:
    """Small permutation-importance (top 8) - no extra deps needed."""
    from sklearn.inspection import permutation_importance
    sample_idx = np.random.default_rng(seed).choice(len(X), size=min(3000, len(X)), replace=False)
    r = permutation_importance(model, X.iloc[sample_idx], np.asarray(y)[sample_idx],
                               n_repeats=5, random_state=seed, scoring="neg_root_mean_squared_error")
    pairs = sorted(zip(names, r.importances_mean), key=lambda t: -t[1])
    return {k: round(float(v), 3) for k, v in pairs[:8]}


if __name__ == "__main__":
    train_all()
