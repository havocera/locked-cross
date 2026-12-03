"""Evaluate the post-confirmation source-only tuned ITENS configuration."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, permutation_test, spearmanr


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from crossdb_drug_response.itens import ITENSRegressor  # noqa: E402
from crossdb_drug_response.metrics import evaluate_predictions  # noqa: E402
from crossdb_drug_response.splits import make_folds  # noqa: E402
from run_feature_baseline import fit_reducer, load_matrix  # noqa: E402


SEEDS = (104729, 130363, 155921, 181081, 205759, 231481, 257053, 282433, 308113, 333667)
REGIMES = ("cold_cell", "cold_drug", "cold_both")
CONFIG = {
    "k_cell": 32, "k_drug": 32, "temperature_cell": 0.2, "temperature_drug": 0.2,
    "ess_shrinkage": 0.0, "theta": (0.25, 0.5, 0.25),
}


def holm_adjust(pvalues: np.ndarray) -> np.ndarray:
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Holm adjustment requires a finite one-dimensional probability vector")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    )
    return adjusted


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".csv")
    os.close(handle)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def per_drug(frame: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    work = frame[["cell_id", "drug_id"]].copy()
    work["y_true"] = frame.sensitivity.to_numpy()
    work["y_pred"] = prediction
    rows = []
    for drug, group in work.groupby("drug_id", sort=True):
        value = np.nan
        if group.cell_id.nunique() >= 5 and group.y_true.nunique() >= 2 and group.y_pred.nunique() >= 2:
            value = float(spearmanr(group.y_true, group.y_pred).statistic)
        rows.append({"drug_id": drug, "n_cells": group.cell_id.nunique(), "spearman": value})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-responses", type=Path, required=True)
    parser.add_argument("--holdout-responses", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--mf-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints = args.output / "source_checkpoints"
    checkpoints.mkdir(exist_ok=True)

    development = pd.read_csv(args.development_responses, dtype={"cell_id": str, "drug_id": str})
    holdout = pd.read_csv(args.holdout_responses, dtype={"cell_id": str, "drug_id": str})
    cell_matrix, cell_ids = load_matrix(args.features, "cell_expression")
    drug_matrix, drug_ids = load_matrix(args.features, "drug_descriptors")
    source = development.loc[
        (development.study == "CTRPv2") & development.cell_id.isin(cell_ids) & development.drug_id.isin(drug_ids)
    ].reset_index(drop=True)
    holdout = holdout.loc[holdout.cell_id.isin(cell_ids) & holdout.drug_id.isin(drug_ids)].reset_index(drop=True)

    for seed in SEEDS:
        path = checkpoints / f"metrics_seed_{seed}.csv"
        if path.is_file() and path.stat().st_size > 0:
            continue
        tables = []
        for regime in REGIMES:
            for split in make_folds(source, regime, folds=5, seed=seed):
                train = source.iloc[split.train_index].reset_index(drop=True)
                test = source.iloc[split.test_index].reset_index(drop=True)
                cell_reduced = fit_reducer(cell_matrix, cell_ids, set(train.cell_id), 64)[0]
                drug_reduced = fit_reducer(drug_matrix, drug_ids, set(train.drug_id), 64)[0]
                model = ITENSRegressor(**CONFIG).fit(train, cell_reduced, cell_ids, drug_reduced, drug_ids)
                prediction = model.predict(test[["cell_id", "drug_id"]])
                evaluation = test[["cell_id", "drug_id"]].copy()
                evaluation["y_true"] = test.sensitivity.to_numpy()
                evaluation["y_pred"] = prediction
                metrics = evaluate_predictions(evaluation)
                for column, value in (("fold", split.fold), ("regime", regime), ("seed", seed)):
                    metrics.insert(0, column, value)
                tables.append(metrics)
        atomic_csv(pd.concat(tables, ignore_index=True), path)
        print(f"SOURCE seed {seed}", flush=True)
    source_metrics = pd.concat(
        [pd.read_csv(checkpoints / f"metrics_seed_{seed}.csv") for seed in SEEDS], ignore_index=True
    )
    per_seed = (
        source_metrics.loc[source_metrics.metric == "spearman_drug_macro_mean"]
        .groupby(["seed", "regime"], as_index=False).value.mean()
        .pivot(index="seed", columns="regime", values="value").reset_index()
    )
    per_seed["selection_score"] = per_seed[list(REGIMES)].mean(axis=1)
    stability = pd.DataFrame([{
        "n_seeds": per_seed.seed.nunique(), "mean_selection_score": per_seed.selection_score.mean(),
        "seed_sd": per_seed.selection_score.std(ddof=1), "seed_min": per_seed.selection_score.min(),
        "seed_max": per_seed.selection_score.max(),
        **{f"mean_{regime}": per_seed[regime].mean() for regime in REGIMES},
    }])
    atomic_csv(source_metrics, args.output / "source_metrics.csv")
    atomic_csv(per_seed, args.output / "source_per_seed.csv")
    atomic_csv(stability, args.output / "source_stability.csv")

    # Deterministic external model is evaluated once, as required by the protocol.
    cell_reduced = fit_reducer(cell_matrix, cell_ids, set(source.cell_id), 64)[0]
    drug_reduced = fit_reducer(drug_matrix, drug_ids, set(source.drug_id), 64)[0]
    model = ITENSRegressor(**CONFIG).fit(source, cell_reduced, cell_ids, drug_reduced, drug_ids)
    source_cells, source_drugs = set(source.cell_id), set(source.drug_id)
    source_pairs = set(zip(source.cell_id, source.drug_id))
    metric_tables, drug_tables = [], []
    for study, target in holdout.groupby("study", sort=True):
        target = target.reset_index(drop=True)
        exact = np.fromiter(((c, d) in source_pairs for c, d in zip(target.cell_id, target.drug_id)), dtype=bool, count=len(target))
        domains = {
            "cross_study": target,
            "cross_study_overlap": target.loc[target.cell_id.isin(source_cells) & target.drug_id.isin(source_drugs)].reset_index(drop=True),
            "cross_study_exact_pair": target.loc[exact].reset_index(drop=True),
        }
        for regime, frame in domains.items():
            prediction = model.predict(frame[["cell_id", "drug_id"]])
            evaluation = frame[["cell_id", "drug_id"]].copy()
            evaluation["y_true"] = frame.sensitivity.to_numpy()
            evaluation["y_pred"] = prediction
            metrics = evaluate_predictions(evaluation)
            drugs = per_drug(frame, prediction)
            for table in (metrics, drugs):
                table.insert(0, "regime", regime)
                table.insert(0, "test_study", study)
            metric_tables.append(metrics)
            drug_tables.append(drugs)
    external_metrics = pd.concat(metric_tables, ignore_index=True)
    external_drugs = pd.concat(drug_tables, ignore_index=True)
    summary = external_drugs.groupby(["test_study", "regime"], as_index=False).agg(
        n_eligible_drugs=("spearman", "count"), macro_spearman=("spearman", "mean"),
        median_spearman=("spearman", "median"),
    )
    atomic_csv(external_metrics, args.output / "external_metrics.csv")
    atomic_csv(external_drugs, args.output / "external_per_drug.csv")
    atomic_csv(summary, args.output / "external_summary.csv")

    mf = pd.read_csv(args.mf_scores, dtype={"drug_id": str})
    comparisons = []
    rng_seed = 20_261_004
    for study in ("GDSCv1", "NCI60"):
        tuned = external_drugs.loc[
            (external_drugs.test_study == study) & (external_drugs.regime == "cross_study_overlap"),
            ["drug_id", "spearman"],
        ].rename(columns={"spearman": "tuned_itens"})
        locked = mf.loc[
            (mf.test_study == study) & (mf.regime == "cross_study_overlap"),
            ["drug_id", "spearman"],
        ].rename(columns={"spearman": "locked_mf"})
        paired = tuned.merge(locked, on="drug_id").dropna()
        difference = (paired.tuned_itens - paired.locked_mf).to_numpy()
        interval = bootstrap(
            (difference,), np.mean, method="BCa", n_resamples=9_999,
            confidence_level=0.95, random_state=rng_seed, batch=256,
        ).confidence_interval
        pvalue = permutation_test(
            (difference,), np.mean, permutation_type="samples", alternative="two-sided",
            n_resamples=9_999, random_state=rng_seed, batch=256,
        ).pvalue
        comparisons.append({
            "test_study": study, "regime": "cross_study_overlap", "n_paired_drugs": len(paired),
            "tuned_itens_minus_locked_mf": difference.mean(), "ci_low": interval.low,
            "ci_high": interval.high, "p_raw": pvalue,
        })
    comparison = pd.DataFrame(comparisons)
    comparison["p_holm"] = holm_adjust(comparison.p_raw.to_numpy())
    atomic_csv(comparison, args.output / "external_comparison_vs_locked_mf.csv")
    print(stability.to_string(index=False))
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
