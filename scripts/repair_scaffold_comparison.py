"""Matched expanded-source cold-drug and scaffold split evaluation with biological CIs.

Run from project root:
    python scripts/repair_scaffold_comparison.py
    python scripts/repair_scaffold_comparison.py --check
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from run_scaffold_sensitivity import SEEDS, murcko, scaffold_folds, per_drug, atomic_csv
from run_feature_baseline import fit_reducer, load_matrix
from crossdb_drug_response.inductive_mf import InductiveMatrixFactorization
from crossdb_drug_response.splits import make_folds
from crossdb_drug_response.metrics import evaluate_predictions

OUT = ROOT / 'results/repair_scaffold_comparison'
CONFIG = dict(rank=64, regularization=1.0, iterations=30, projection_alpha=10.0)
REGIMES = ('cold_drug', 'scaffold')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def keyhash(frame):
    return hashlib.sha256(frame[['cell_id', 'drug_id']].sort_values(['cell_id', 'drug_id']).to_csv(index=False).encode()).hexdigest()


def jsonwrite(obj, name):
    path = OUT / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def inputs():
    responses = pd.read_csv(ROOT / 'data/processed_multistudy/responses.csv', dtype={'cell_id': str, 'drug_id': str})
    features = ROOT / 'data/holdout_features'
    cm, ci = load_matrix(features, 'cell_expression')
    dm, di = load_matrix(features, 'drug_descriptors')
    source = responses.loc[(responses.study == 'CTRPv2') & responses.cell_id.isin(ci) & responses.drug_id.isin(di)].reset_index(drop=True)
    assert (len(source), source.cell_id.nunique(), source.drug_id.nunique()) == (300507, 822, 459)
    assert not source.duplicated(['cell_id', 'drug_id']).any()
    assert np.isfinite(source.sensitivity).all()
    mapping = pd.read_csv(ROOT / 'data/processed_multistudy/drug_mapping.csv', dtype=str)
    mapping = mapping.loc[(mapping.study == 'CTRPv2') & mapping.drug_id.isin(source.drug_id), ['drug_id', 'canSMILES']].dropna()
    assert mapping.groupby('drug_id').canSMILES.nunique().max() == 1
    scaffolds = {r.drug_id: murcko(r.canSMILES) for r in mapping.drop_duplicates('drug_id').itertuples()}
    assert set(scaffolds) == set(source.drug_id) and None not in scaffolds.values()
    assert len(set(scaffolds.values())) == 420
    selected = pd.read_csv(ROOT / 'results/tuning_inductive_mf/selected_config.csv').iloc[0]
    assert all(float(selected[k]) == v for k, v in CONFIG.items())
    return source, cm, ci, dm, di, scaffolds


def manifest(source):
    files = ['data/processed_multistudy/responses.csv', 'data/processed_multistudy/drug_mapping.csv',
             'results/tuning_inductive_mf/selected_config.csv', 'scripts/run_scaffold_sensitivity.py',
             'scripts/run_feature_baseline.py', 'src/crossdb_drug_response/inductive_mf.py',
             'src/crossdb_drug_response/metrics.py', 'src/crossdb_drug_response/splits.py',
             'scripts/repair_scaffold_comparison.py']
    files += [f'data/holdout_features/{n}{s}' for n in ('cell_expression', 'drug_descriptors') for s in ('.npz', '_entities.csv')]
    return dict(config=CONFIG, reducer_components=64, reducer_seed=104729, seeds=list(SEEDS), folds=5,
                source=dict(study='CTRPv2', pairs=300507, cells=822, drugs=459, key_sha256=keyhash(source)),
                file_sha256={p: sha(ROOT / p) for p in files}, threads=2,
                scaffold_policy='Murcko includeChirality=False; empty grouped as ACYCLIC',
                comparison='cold_drug minus scaffold', bootstrap_replicates=9999, bootstrap_seed=20261004,
                historical_provenance='No historical execution input/config hashes; scaffold rerun required.',
                python=sys.version, platform=platform.platform())


def splits(source, scaffolds, regime, seed):
    if regime == 'cold_drug':
        for f in make_folds(source, 'cold_drug', folds=5, seed=seed):
            yield f.fold, source.iloc[f.train_index].reset_index(drop=True), source.iloc[f.test_index].reset_index(drop=True)
    else:
        for fold, tr, te, _ in scaffold_folds(source, scaffolds, seed):
            yield fold, source.loc[source.drug_id.isin(tr)].reset_index(drop=True), source.loc[source.drug_id.isin(te)].reset_index(drop=True)


def bca(sums, counts):
    """Uniform unit resampling; ratio of drug-score sum to drug count."""
    rng = np.random.default_rng(20261004)
    n = len(sums)
    point = float(sums.sum() / counts.sum())
    boot = np.empty(9999)
    for start in range(0, 9999, 256):
        idx = rng.integers(0, n, size=(min(256, 9999-start), n))
        boot[start:start+len(idx)] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    jack = (sums.sum()-sums)/(counts.sum()-counts)
    u = jack.mean()-jack
    acc = float(np.sum(u**3)/(6*np.sum(u*u)**1.5))
    probability = float(((boot < point).sum() + 0.5*(boot == point).sum()) / len(boot))
    z0 = norm.ppf(np.clip(probability, 0.5/len(boot), 1-0.5/len(boot)))
    z = norm.ppf([0.025, 0.975])
    q = norm.cdf(z0+(z0+z)/(1-acc*(z0+z)))
    lo, hi = np.quantile(boot, q)
    return dict(estimate=point, ci95_bca=[float(lo), float(hi)], units=n, acceleration=acc,
                bias_correction=float(z0), adjusted_quantiles=q.tolist())


def aggregate(scaffolds):
    for name in ('metrics', 'per_drug_scores', 'assignments', 'audit'):
        frames = [pd.read_csv(OUT / f'{r}_{name}_seed_{s}.csv', dtype={'drug_id': str}) for r in REGIMES for s in SEEDS]
        atomic_csv(pd.concat(frames, ignore_index=True), OUT / f'all_{name}.csv')
    scores = pd.read_csv(OUT / 'all_per_drug_scores.csv', dtype={'drug_id': str})
    perseed = scores.groupby(['regime', 'seed'], as_index=False).agg(macro_spearman=('spearman', 'mean'), n_eligible_drugs=('spearman', 'count'))
    atomic_csv(perseed, OUT / 'per_seed_macro.csv')
    pairedseed = perseed.pivot(index='seed', columns='regime', values='macro_spearman')
    pairedseed['difference_cold_minus_scaffold'] = pairedseed.cold_drug-pairedseed.scaffold
    atomic_csv(pairedseed.reset_index(), OUT / 'paired_seed_macro.csv')
    paired = scores.pivot(index=['seed', 'drug_id'], columns='regime', values='spearman').reset_index()
    paired['difference'] = paired.cold_drug-paired.scaffold
    atomic_csv(paired, OUT / 'paired_drug_seed_scores.csv')
    drug = paired.groupby('drug_id', as_index=False)[['cold_drug', 'scaffold', 'difference']].mean()
    drug['murcko_scaffold'] = drug.drug_id.map(scaffolds)
    atomic_csv(drug, OUT / 'paired_drug_seed_average.csv')
    cluster = drug.groupby('murcko_scaffold', as_index=False).agg(difference_sum=('difference', 'sum'), n_drugs=('drug_id', 'size'))
    atomic_csv(cluster, OUT / 'scaffold_cluster_scores.csv')
    result = dict(source_pairs=300507, source_cells=822, source_drugs=459, n_seeds=10, n_scaffolds=420,
                  config=CONFIG, eligible_drugs_each_seed=459,
                  bootstrap=dict(replicates=9999, seed=20261004, seed_averaging='per-drug before bootstrap',
                                 cluster_weighting='uniform scaffold sampling; sum differences / sum sampled drug counts'),
                  drug_bca=bca(drug.difference.to_numpy(), np.ones(len(drug))),
                  scaffold_cluster_bca=bca(cluster.difference_sum.to_numpy(), cluster.n_drugs.to_numpy()),
                  regimes={r: dict(mean=float(perseed.loc[perseed.regime == r, 'macro_spearman'].mean()),
                                  descriptive_seed_sd=float(perseed.loc[perseed.regime == r, 'macro_spearman'].std(ddof=1))) for r in REGIMES},
                  difference_descriptive_seed_sd=float(pairedseed.difference_cold_minus_scaffold.std(ddof=1)),
                  interpretation='Close means cannot establish zero effect or equivalence; assess the biological-unit CIs. Seed SD is descriptive; no seed-level t tests.',
                  historical_scaffold_used_for_inference=False)
    old = pd.read_csv(ROOT / 'results/scaffold_sensitivity/all_per_drug_scores.csv', dtype={'drug_id': str})
    new = scores.loc[scores.regime == 'scaffold']
    joined = old.merge(new, on=['seed', 'fold', 'drug_id'], suffixes=('_historical', '_rerun'), validate='one_to_one')
    result['historical_scaffold_audit'] = dict(matched_keys=len(joined), max_abs_score_difference=float((joined.spearman_historical-joined.spearman_rerun).abs().max()))
    jsonwrite(result, 'summary.json')
    print(json.dumps(result, indent=2), flush=True)


def check():
    source, _, _, _, _, scaffolds = inputs()
    params = json.loads((OUT / 'params.json').read_text())
    current = manifest(source)
    assert params == current, 'Manifest/config/source mismatch'
    scores = pd.read_csv(OUT / 'all_per_drug_scores.csv', dtype={'drug_id': str})
    assignments = pd.read_csv(OUT / 'all_assignments.csv', dtype={'drug_id': str})
    audit = pd.read_csv(OUT / 'all_audit.csv')
    metrics = pd.read_csv(OUT / 'all_metrics.csv')
    assert len(scores) == len(assignments) == 9180
    assert set(scores.seed) == set(assignments.seed) == set(SEEDS)
    assert not scores.duplicated(['regime', 'seed', 'drug_id']).any()
    assert np.isfinite(scores.spearman).all()
    assert len(audit) == 100
    assert set(metrics[['regime', 'seed', 'fold']].itertuples(index=False, name=None)) == set(audit[['regime', 'seed', 'fold']].itertuples(index=False, name=None))
    fullkeys = []
    for r in REGIMES:
        for seed in SEEDS:
            expected = []
            for fold, train, test in splits(source, scaffolds, r, seed):
                a = audit.loc[(audit.regime == r) & (audit.seed == seed) & (audit.fold == fold)].iloc[0]
                assert a.train_key_sha256 == keyhash(train) and a.test_key_sha256 == keyhash(test)
                assert a.n_train_pairs == len(train) and a.n_test_pairs == len(test)
                assert a.drug_overlap == 0 and a.response_overlap == 0
                assert a.reducer_drug_entities == train.drug_id.nunique()
                assert a.reducer_cell_entities == train.cell_id.nunique()
                assert set(train.drug_id).isdisjoint(test.drug_id)
                if r == 'scaffold':
                    assert {scaffolds[d] for d in train.drug_id}.isdisjoint({scaffolds[d] for d in test.drug_id})
                expected.extend((fold, d) for d in sorted(test.drug_id.unique()))
                fullkeys.append(dict(regime=r, seed=seed, fold=fold, test_keys=len(test), test_key_sha256=keyhash(test)))
            subset = scores.loc[(scores.regime == r) & (scores.seed == seed)]
            assigned = assignments.loc[(assignments.regime == r) & (assignments.seed == seed)]
            assert set(subset.drug_id) == set(source.drug_id) and len(subset) == 459
            assert set(subset[['fold', 'drug_id']].itertuples(index=False, name=None)) == set(expected)
            assert set(assigned[['fold', 'drug_id']].itertuples(index=False, name=None)) == set(expected)
            assert all(assigned.murcko_scaffold == assigned.drug_id.map(scaffolds))
    paired = scores.pivot(index=['seed','drug_id'], columns='regime', values='spearman')
    drugdelta = (paired.cold_drug-paired.scaffold).groupby('drug_id').mean()
    summary = json.loads((OUT / 'summary.json').read_text())
    independently = bca(drugdelta.to_numpy(), np.ones(459))
    assert summary['drug_bca'] == independently
    avg = pd.DataFrame({'difference': drugdelta, 'scaffold': [scaffolds[d] for d in drugdelta.index]})
    g = avg.groupby('scaffold').difference.agg(['sum', 'count'])
    assert summary['scaffold_cluster_bca'] == bca(g['sum'].to_numpy(), g['count'].to_numpy())
    for r in REGIMES:
        assert np.isclose(summary['regimes'][r]['mean'], scores.loc[scores.regime == r].spearman.mean(), atol=1e-14)
    atomic_csv(pd.DataFrame(fullkeys), OUT / 'full_key_check.csv')
    jsonwrite(dict(passed=True, score_rows=9180, folds=100, seeds=list(SEEDS),
                   every_drug_once_each_seed=True, source_config_equality=True,
                   fold_local_reducers=True, no_drug_or_response_leakage=True,
                   scaffold_no_cluster_leakage=True, all_source_pair_keys_once_each_seed=True,
                   biological_ci_recomputed=True), 'verification.json')
    print('CHECK PASSED: 9180 scores; 100 folds; 459 drugs once per regime/seed; source keys, config, reducers, leakage and CIs verified.', flush=True)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    source, cm, ci, dm, di, scaffolds = inputs()
    params = manifest(source)
    if (OUT / 'params.json').exists():
        assert json.loads((OUT / 'params.json').read_text()) == params, 'Refuse resume changed inputs/config/code'
    else:
        jsonwrite(params, 'params.json')
    for regime in REGIMES:
        for seed in SEEDS:
            paths = {n: OUT / f'{regime}_{n}_seed_{seed}.csv' for n in ('metrics', 'per_drug_scores', 'assignments', 'audit')}
            if all(p.exists() for p in paths.values()):
                print(f'SKIP {regime} {seed}', flush=True)
                continue
            tables = {n: [] for n in paths}
            for fold, train, test in splits(source, scaffolds, regime, seed):
                overlap = set(train.drug_id) & set(test.drug_id)
                assert not overlap
                cr, _, ca = fit_reducer(cm, ci, set(train.cell_id), 64)
                dr, _, da = fit_reducer(dm, di, set(train.drug_id), 64)
                model = InductiveMatrixFactorization(**CONFIG, seed=seed).fit(train, cr, ci, dr, di)
                assert set(model.source_drug_ids_) == set(train.drug_id)
                prediction = model.predict(test[['cell_id', 'drug_id']])
                assert np.isfinite(prediction).all()
                evaluation = test[['cell_id', 'drug_id']].copy()
                evaluation['y_true'], evaluation['y_pred'] = test.sensitivity.to_numpy(), prediction
                m, d = evaluate_predictions(evaluation), per_drug(test, prediction)
                for frame in (m, d):
                    frame.insert(0, 'fold', fold); frame.insert(0, 'seed', seed); frame.insert(0, 'regime', regime)
                tables['metrics'].append(m); tables['per_drug_scores'].append(d)
                tables['assignments'].append(pd.DataFrame([dict(regime=regime, seed=seed, fold=fold, drug_id=drug, murcko_scaffold=scaffolds[drug]) for drug in sorted(test.drug_id.unique())]))
                tables['audit'].append(pd.DataFrame([dict(regime=regime, seed=seed, fold=fold,
                    n_train_pairs=len(train), n_test_pairs=len(test), n_train_drugs=train.drug_id.nunique(), n_test_drugs=test.drug_id.nunique(),
                    train_key_sha256=keyhash(train), test_key_sha256=keyhash(test), drug_overlap=0, response_overlap=0,
                    reducer_cell_entities=ca['source_entities'], reducer_drug_entities=da['source_entities'],
                    cell_pca_components=ca['pca_components'], drug_pca_components=da['pca_components'],
                    **CONFIG)]))
                print(f'END {regime} seed={seed} fold={fold}', flush=True)
            for name, path in paths.items():
                atomic_csv(pd.concat(tables[name], ignore_index=True), path)
    aggregate(scaffolds)
    check()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        check() if args.check else run()
