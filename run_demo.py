"""
Full pipeline demo - runs all 7 stages in-memory (no database, no LightGBM).

Uses:
  - InMemorySource  - synthetic 3000-row dataset with a real churn signal
  - random_forest   - scikit-learn backend (no LightGBM needed)
  - temp registry   - writes artifacts to ./demo_registry/
"""
from __future__ import annotations

import json
import shutil
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from churn_pipeline import schema
from churn_pipeline.config import (
    CalibrationConfig, Config, ModelConfig,
    RegistryConfig, ScoringConfig, SplitConfig, ThresholdConfig,
)
from churn_pipeline.data.sources import InMemorySource
from churn_pipeline.logging_setup import configure_logging
from churn_pipeline.pipeline import run_training
from churn_pipeline.registry.registry import ModelRegistry
from churn_pipeline.scoring import score as score_mod

configure_logging("INFO")

# -- 1. Generate synthetic dataset -----------------------------------------
def make_snapshot(n: int, snapshot_date: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    risk = rng.normal(0, 1, n)
    data = {
        "AGE":                  rng.integers(18, 90, n),
        "ANCIENNETE_MOIS":      rng.integers(1, 360, n),
        "SALARY":               rng.gamma(2.0, 1500, n),
        "SCORE_KYC_NUM":        rng.integers(0, 6, n),
        "KYC_COMPLETE_FLAG":    rng.integers(0, 2, n),
        "NB_COMPTES_TOTAL":     rng.integers(1, 6, n),
        "NB_PRODUITS_LENDING":  rng.integers(0, 4, n),
        "NB_PRODUITS_DEPOSITS": rng.integers(0, 4, n),
        "NB_PRODUITS_ACCOUNTS": rng.integers(1, 5, n),
        "NB_PRODUITS_DISTINCTS":rng.integers(1, 8, n),
        "TOTAL_CREDIT_AMOUNT":  rng.gamma(2.0, 5000, n),
        "SOLDE_TOTAL_DATA":     rng.normal(10000, 5000, n) - risk * 3000,
        "SOLDE_MOYEN_DATA":     rng.normal(8000,  4000, n) - risk * 2000,
        "SOLDE_ATB_MOYEN":      rng.normal(5000,  3000, n),
        "SOLDE_ATB_MIN":        rng.normal(1000,  2000, n),
        "NB_SOLDE_NEG":         rng.integers(0, 12, n) + (risk > 1).astype(int) * 3,
        "NB_TX_6M":             rng.poisson(30, n) - (risk * 5).astype(int),
        "NB_TX_PAR_MOIS":       rng.poisson(5, n),
        "MONTANT_TX_MOY":       rng.gamma(2.0, 200, n),
        "MONTANT_ENTRANT":      rng.gamma(2.0, 3000, n),
        "MONTANT_SORTANT":      rng.gamma(2.0, 3000, n),
        "RATIO_ENT_SORT":       rng.uniform(0.2, 3.0, n),
        "NATURE_CLIENT":        rng.choice(["PPH", "PM", "PRO", "CB"], n),
        "MARITAL_STATUS":       rng.choice(["M", "C", "V", "D"], n),
        "PARTYCLASS":           rng.choice(["Retail", "Corporate", "SME"], n),
        "NATIONALITY":          rng.choice(["TN", "FR", "DZ"], n, p=[0.9, 0.07, 0.03]),
    }
    df = pd.DataFrame(data)
    logit = -1.4 + 1.6 * risk + 0.00004 * (10000 - df["SOLDE_TOTAL_DATA"])
    prob = 1 / (1 + np.exp(-logit))
    df[schema.TARGET]   = (rng.uniform(0, 1, n) < prob).astype(int)
    df[schema.ID_COLUMN]= [f"C{seed}{i:06d}" for i in range(n)]
    df["snapshot_date"] = pd.Timestamp(snapshot_date)
    return df

print("\n" + "="*70)
print("  CHURN-PIPELINE - LIVE DEMO")
print("="*70)
print("\n[Setup] Generating 3,000-row synthetic dataset (2 snapshots)...")

frame_may  = make_snapshot(1500, "2026-05-01", seed=1)
frame_june = make_snapshot(1500, "2026-06-01", seed=2)
full_frame  = pd.concat([frame_may, frame_june], ignore_index=True)

churn_rate = full_frame[schema.TARGET].mean()
print(f"         Rows: {len(full_frame):,}  |  Churn rate: {churn_rate:.1%}")
print(f"         Snapshots: 2026-05-01 ({len(frame_may):,} rows), 2026-06-01 ({len(frame_june):,} rows)")

# -- 2. Config -------------------------------------------------------------
registry_dir = Path("./demo_registry")
if registry_dir.exists():
    shutil.rmtree(registry_dir)

cfg = Config(
    split=SplitConfig(test_size=0.20, calibration_size=0.15, random_state=42),
    model=ModelConfig(backend="random_forest", params={"n_estimators": 200}),
    threshold=ThresholdConfig(strategy="cost", cost_fp=50.0, cost_fn=500.0),
    calibration=CalibrationConfig(enabled=True, method="isotonic"),
    registry=RegistryConfig(base_dir=str(registry_dir)),
    scoring=ScoringConfig(write_to_db=False, write_to_file=True),
)
source = InMemorySource(full_frame)

# -- 3. Run the 7-stage pipeline -------------------------------------------
print("\n[Pipeline] Running all 7 stages on snapshot 2026-06-01...\n")
run = run_training(
    cfg,
    as_of=date(2026, 6, 1),
    source=source,
    score_after=True,
    promote=True,
)

# -- 4. Pretty-print results -----------------------------------------------
m = run.manifest

print("\n" + "="*70)
print("  RUN COMPLETE")
print("="*70)

print(f"\n  Run ID    : {run.run_id}")
print(f"  Snapshot  : {m['data']['as_of']}")
print(f"  Rows      : {m['data']['rows']:,}")
print(f"  Churn rate: {m['data']['churn_rate']:.1%}")
print(f"  Duration  : {m['duration_seconds']}s")

print("\n-- Validation ------------------------------------------------------")
for name, res in m["validation"].items():
    status = "PASS" if res["passed"] else ("FAIL" if res["fatal"] else "WARN")
    detail = f"  ({res['detail']})" if res["detail"] else ""
    print(f"  [{status:4s}] {name}{detail}")

print("\n-- Model -----------------------------------------------------------")
print(f"  Backend           : {m['model']['backend']}")
print(f"  Scale pos weight  : {m['model']['scale_pos_weight']}")

print("\n-- Threshold -------------------------------------------------------")
thr = m["threshold"]
print(f"  Strategy          : {thr['strategy']}  (cost_fp={thr['cost_fp']} TND, cost_fn={thr['cost_fn']} TND)")
print(f"  Optimal threshold : {thr['threshold']}")
print(f"  Expected cost     : {thr['expected_cost']:,.0f} TND")

print("\n-- Performance Metrics (test set) ----------------------------------")
met = m["metrics"]
print(f"  AUC-ROC    : {met['auc_roc']:.4f}")
print(f"  Gini       : {met['gini']:.4f}")
print(f"  KS         : {met['ks']:.4f}")
print(f"  AUC-PR     : {met['auc_pr']:.4f}")
print(f"  F1         : {met['f1']:.4f}")
print(f"  Precision  : {met['precision']:.4f}")
print(f"  Recall     : {met['recall']:.4f}")

print("\n-- Calibration -----------------------------------------------------")
cal = m["calibration"]
print(f"  Method          : {cal.get('method', 'N/A')}")
print(f"  Brier (raw)     : {cal['brier_raw']:.4f}")
print(f"  Brier (calib)   : {cal['brier_calibrated']}")
print(f"  Calibrated      : {cal['calibrated']}")

print("\n-- Registry --------------------------------------------------------")
print(f"  Run directory : demo_registry/runs/{run.run_id}/")
print(f"  Artifacts     : model.joblib, preprocessor.joblib, manifest.json")
print(f"  Production    : demo_registry/latest.json - {run.run_id}")

if "scoring" in m:
    sc = m["scoring"]
    print("\n-- Scoring Output --------------------------------------------------")
    print(f"  Customers scored    : {sc['scored_rows']:,}")
    print(f"  Predicted churn rate: {sc['predicted_churn_rate']:.1%}")

# -- 5. Show sample scored rows --------------------------------------------
print("\n-- Sample Scores (first 10 customers) -----------------------------")
registry = ModelRegistry(cfg.registry)
loaded   = registry.load()
scored   = score_mod.score_frame(loaded, frame_june, date(2026, 6, 1))
print(scored[["CUSTOMER_NO","CHURN_SCORE","CHURN_PRED","RISK_LEVEL"]].head(10).to_string(index=False))

print("\n-- Risk Tier Distribution ------------------------------------------")
dist = scored["RISK_LEVEL"].value_counts()
for tier, count in dist.items():
    bar = "#" * int(count / len(scored) * 40)
    print(f"  {tier:<10} {count:>4}  ({count/len(scored):.1%})  {bar}")

# -- 6. Show registry files ------------------------------------------------
print("\n-- Registry Files Written ------------------------------------------")
for f in sorted(registry_dir.rglob("*")):
    if f.is_file():
        size = f.stat().st_size
        rel  = f.relative_to(registry_dir)
        print(f"  {rel}  ({size:,} bytes)")

print("\n" + "="*70)
print("  DEMO COMPLETE - all 7 stages ran successfully")
print("="*70 + "\n")
