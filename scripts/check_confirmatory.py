"""Final mechanical checks for the locked confirmation study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path: Path, name: str) -> str:
    hasher = hashlib.new(name)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"PASS: {label}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()

    lock = json.loads((root / "results" / "model_lock.json").read_text(encoding="utf-8"))
    check(lock["status"] == "locked_before_holdout_acquisition", "model locked before acquisition")
    check(lock["holdout_labels_seen"] is False, "lock records unseen holdouts")
    config = lock["selected_configuration"]
    check(
        config["rank"] == 64 and config["regularization"] == 1.0
        and config["iterations"] == 30 and config["projection_alpha"] == 10.0,
        "selected MF configuration",
    )
    protocol_path = (
        root / "docs" / "confirmatory_protocol_v1.md"
        if (root / "docs" / "confirmatory_protocol_v1.md").is_file()
        else root / "confirmatory_protocol_v1.md"
    )
    locked_inputs = {
        "grid_sha256": root / "results" / "tuning_inductive_mf" / "selected_config.csv",
        "ten_seed_summary_sha256": root / "results" / "internal_seeds" / "selection_summary.csv",
        "confirmatory_protocol_sha256": protocol_path,
    }
    for key, path in locked_inputs.items():
        check(path.is_file() and digest(path, "sha256") == lock[key], f"lock hash {key}")

    manifest_root = root / "data" / "raw" / "holdouts_coderdata_2.2.1"
    manifest = pd.read_csv(manifest_root / "holdout_manifest.csv")
    check(len(manifest) == 8, "eight locked holdout files")
    for row in manifest.itertuples(index=False):
        path = manifest_root / row.filename
        check(path.is_file() and path.stat().st_size == row.size_bytes, f"size {row.filename}")
        check(digest(path, "md5") == row.figshare_md5 == row.local_md5, f"MD5 {row.filename}")
        check(digest(path, "sha256") == row.local_sha256, f"SHA-256 {row.filename}")

    seed_files = sorted((root / "results" / "selected_mf_seeds").glob("selected_mf_seed_*.csv"))
    check(len(seed_files) == 10, "ten selected-configuration seed files")
    seed_summary = pd.read_csv(root / "results" / "selected_mf_seeds" / "selected_mf_summary.csv")
    check(len(seed_summary) == 1 and int(seed_summary.iloc[0].n_seeds) == 10, "ten-seed summary")
    check(0.330 < float(seed_summary.iloc[0].mean_selection_score) < 0.336, "source-only score range")

    responses = pd.read_csv(
        root / "data" / "holdout_processed" / "responses.csv",
        dtype={"cell_id": str, "drug_id": str},
    )
    counts = responses.groupby("study").size().to_dict()
    check(counts == {"GDSCv1": 243_190, "NCI60": 2_847_804}, "holdout retained row counts")
    check(not responses.duplicated(["study", "cell_id", "drug_id"]).any(), "unique holdout response keys")
    check(np.isfinite(responses[["sensitivity", "fit_auc", "fit_r2"]]).all().all(), "finite holdout fits")
    check(np.allclose(responses.sensitivity, -responses.fit_auc), "holdout response orientation")

    coverage = pd.read_csv(root / "data" / "holdout_features" / "holdout_feature_coverage.csv")
    expected_coverage = {"GDSCv1": 157_574, "NCI60": 2_167_361}
    check(
        dict(zip(coverage.study, coverage.feature_complete_pairs)) == expected_coverage,
        "feature-complete holdout counts",
    )

    metrics = pd.read_csv(root / "results" / "holdout_confirmation" / "metrics.csv")
    check(
        not metrics.duplicated(["test_study", "regime", "model", "metric"]).any(),
        "unique holdout metric keys",
    )
    check(set(metrics.test_study) == {"GDSCv1", "NCI60"}, "both confirmation screens evaluated")
    comparisons = pd.read_csv(root / "results" / "holdout_confirmation" / "holdout_comparisons.csv")
    primary = comparisons.loc[
        (comparisons.test_study == "GDSCv1")
        & (comparisons.comparison == "itens_k16_minus_selected_inductive_mf")
    ]
    check(len(primary) == 2, "GDSCv1 comparison appears in both frozen families")
    check((primary.effect < 0).all() and (primary.p_adjusted >= 0.05).all(), "C2 primary endpoint unsupported")

    gap = pd.read_csv(root / "results" / "holdout_confirmation" / "matched_gap.csv")
    check(len(gap) == 4, "four matched gap estimates")
    check(gap.supports_C1.astype(bool).all(), "C1 supported in both domains and screens")
    check((gap.ci_low > 0.10).all(), "all C1 intervals exceed material threshold")

    check(protocol_path.is_file() and protocol_path.stat().st_size > 0, "confirmatory protocol exists")
    print("PASS: all confirmatory checks completed")


if __name__ == "__main__":
    main()
