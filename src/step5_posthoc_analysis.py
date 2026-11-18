"""Local validation threshold selection and exploratory paired test comparisons.

No retraining or calibration. Patient-level predictions stay on disk.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.step5_evaluation import _binary_arrays, _test_predictions, compute_metrics

VARIANTS = ('trag', 'static_rag', 'no_kg', 'xgboost')
METRICS = ('auroc', 'auprc', 'brier_score', 'f1', 'sensitivity', 'specificity', 'precision')


def operating_metrics(labels, scores, threshold):
    result = compute_metrics(labels, scores, threshold)
    tp, fp, fn = (result[k] for k in ('true_positives', 'false_positives', 'false_negatives'))
    result['precision'] = tp / (tp + fp) if tp + fp else 0.0
    result['f1'] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return result


def select_threshold(labels, scores):
    """Validation-only maximum F1; select the highest threshold on ties."""
    y, p = _binary_arrays(labels, scores)
    if len(np.unique(y)) != 2:
        raise ValueError('Threshold selection requires both validation classes')
    precision, recall, thresholds = precision_recall_curve(y, p)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    threshold = float(thresholds[best])
    return {'threshold': threshold, 'policy': 'validation_max_f1_highest_threshold_tie',
            'metrics': operating_metrics(y, p, threshold)}


def paired_comparisons(predictions, thresholds, n_resamples=2000, seed=42):
    if not isinstance(n_resamples, int) or isinstance(n_resamples, bool) or n_resamples < 1:
        raise ValueError('Resamples must be a positive integer')
    if set(predictions) != set(thresholds) or len(predictions) < 2:
        raise ValueError('Provide at least two models and one fixed threshold per model')
    data = {name: _test_predictions(frame) for name, frame in predictions.items()}
    reference = next(iter(data.values()))
    for frame in data.values():
        if not frame.index.equals(reference.index) or not frame[['subject_id', 'label']].eq(reference[['subject_id', 'label']]).all().all():
            raise ValueError('Paired comparisons require identical test metadata')
    codes, subjects = pd.factorize(reference.subject_id, sort=False)
    if len(subjects) < 2:
        raise ValueError('Paired bootstrap requires at least two subjects')
    groups = [np.flatnonzero(codes == i) for i in range(len(subjects))]
    y = reference.label.to_numpy()
    scores = {name: frame.sepsis_probability.to_numpy() for name, frame in data.items()}
    point = {name: operating_metrics(y, p, thresholds[name]) for name, p in scores.items()}
    pairs = list(itertools.combinations(data, 2))
    samples = {(a, b): {metric: [] for metric in METRICS} for a, b in pairs}
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        draw = {name: operating_metrics(y[indices], p[indices], thresholds[name]) for name, p in scores.items()}
        for a, b in pairs:
            for metric in METRICS:
                if draw[a][metric] is not None and draw[b][metric] is not None:
                    samples[a, b][metric].append(draw[a][metric] - draw[b][metric])
    rows = []
    for a, b in pairs:
        for metric in METRICS:
            values = samples[a, b][metric]
            limits = np.quantile(values, [.025, .975]) if values else (None, None)
            difference = point[a][metric] - point[b][metric] if point[a][metric] is not None and point[b][metric] is not None else None
            rows.append(dict(model_a=a, model_b=b, metric=metric, difference_a_minus_b=difference,
                             lower=float(limits[0]) if values else None,
                             upper=float(limits[1]) if values else None,
                             valid_resamples=len(values), higher_is_better=metric != 'brier_score'))
    return rows


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validation_scores(suite, variant, output, manifest):
    cache = output / f'{variant}_validation.parquet'
    provenance = output / f'{variant}_validation_source.json'
    source = manifest['models'][variant]
    if cache.exists() and provenance.exists() and json.loads(provenance.read_text()) == source:
        return pd.read_parquet(cache)
    if variant == 'xgboost':
        frame = pd.read_parquet(suite / 'runs' / variant / 'predictions.parquet')
        frame = frame.loc[frame.split == 'val'].copy()
    else:
        import torch
        from datasets import load_from_disk
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from src.step5_training import get_quantization_config, predict_sepsis
        settings = json.loads((suite / 'runs' / variant / 'run_config.json').read_text())
        torch.set_num_threads(8)
        loading = dict(revision=settings['model_revision'], local_files_only=True)
        processor = AutoProcessor.from_pretrained(settings['model'], **loading)
        processor.image_processor.max_pixels = settings['max_image_pixels']
        if isinstance(getattr(processor.image_processor, 'size', None), dict):
            processor.image_processor.size['longest_edge'] = settings['max_image_pixels']
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        model = AutoModelForImageTextToText.from_pretrained(
            settings['model'], dtype=torch.bfloat16,
            quantization_config=get_quantization_config(bnb_4bit_compute_dtype=torch.bfloat16),
            device_map={'': 0}, attn_implementation='sdpa', **loading)
        model = PeftModel.from_pretrained(model, str(suite / 'runs' / variant / 'adapter'))
        model.eval()
        dataset = load_from_disk(str(suite / 'datasets' / variant))['validation']
        rows = []
        for i, record in enumerate(dataset):
            prediction = predict_sepsis(model, processor, record,
                max_seq_length=settings['max_seq_length'], generate_rationale=False,
                allow_graph_reduction=settings['allow_kg_reduction'])
            rows.append({key: record[key] for key in ('stay_id', 'subject_id', 'label')} |
                        {'split': 'val', 'sepsis_probability': prediction['sepsis_probability']})
            if (i + 1) % 100 == 0:
                print(f'{variant}: validation scored {i + 1}/{len(dataset)}', flush=True)
        frame = pd.DataFrame(rows)
        del model, processor
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    if frame.empty:
        raise ValueError('Missing validation predictions')
    temporary = cache.with_suffix('.tmp.parquet')
    frame.to_parquet(temporary, index=False)
    temporary.replace(cache)
    write_json(provenance, source)
    return frame


def run(suite, n_resamples, wandb_online=False):
    suite = suite.resolve()
    output = suite / 'posthoc_analysis'
    output.mkdir(exist_ok=True)
    write_json(output / 'status.json', {'stage': 'verifying_sources'})
    manifest = {'suite': suite.name, 'models': {}}
    tests = {}
    for variant in VARIANTS:
        run_dir = suite / 'runs' / variant
        files = [run_dir / 'predictions.parquet']
        if variant != 'xgboost':
            files += [run_dir / name for name in ('run_config.json', 'checkpoint_selection.json')]
            files += sorted((run_dir / 'adapter').glob('*'))
            files += sorted((suite / 'datasets' / variant).rglob('*'))
            if not any(p.suffix == '.safetensors' for p in files):
                raise ValueError('Selected adapter weights missing')
        manifest['models'][variant] = {str(p.relative_to(suite)): digest(p) for p in files if p.is_file()}
        tests[variant] = pd.read_parquet(run_dir / 'predictions.parquet')
    # Validate paired coverage before expensive GPU inference.
    paired_comparisons(tests, {v: .5 for v in VARIANTS}, n_resamples=1)
    write_json(output / 'manifest.json', manifest)
    from datasets import load_from_disk
    expected_validation = {}
    for variant in VARIANTS[:-1]:
        dataset = load_from_disk(str(suite / 'datasets' / variant))
        subject_sets = {split: set(dataset[split]['subject_id']) for split in ('train', 'validation', 'test')}
        for a, b in itertools.combinations(subject_sets, 2):
            if subject_sets[a] & subject_sets[b]:
                raise ValueError('Source dataset patient splits overlap')
        expected = dataset['test'].select_columns(['stay_id', 'subject_id', 'label']).to_pandas().set_index('stay_id').sort_index()
        observed = _test_predictions(tests[variant])
        if not observed.index.equals(expected.index) or not observed[['subject_id', 'label']].eq(expected).all().all():
            raise ValueError('Saved test predictions differ from source dataset')
        expected_validation[variant] = dataset['validation'].select_columns(['stay_id', 'subject_id', 'label']).to_pandas().set_index('stay_id').sort_index()
    thresholds = {}
    validation_reference = None
    validation_subjects = set()
    test_subjects = set(_test_predictions(tests['trag']).subject_id)
    for variant in VARIANTS:
        write_json(output / 'status.json', {'stage': 'validation_scoring', 'variant': variant})
        frame = validation_scores(suite, variant, output, manifest)
        if frame.stay_id.duplicated().any() or frame[['stay_id', 'subject_id', 'label']].isna().any().any() or not (frame.split == 'val').all():
            raise ValueError('Invalid validation metadata')
        aligned = frame.set_index('stay_id').sort_index()[['subject_id', 'label']]
        if variant in expected_validation:
            expected = expected_validation[variant]
            if not aligned.index.equals(expected.index) or not aligned.eq(expected).all().all():
                raise ValueError('Validation predictions differ from source dataset')
        if validation_reference is None:
            validation_reference = aligned
        elif not aligned.index.equals(validation_reference.index) or not aligned.eq(validation_reference).all().all():
            raise ValueError('Models must use identical validation cohorts')
        validation_subjects.update(frame.subject_id)
        if validation_subjects & test_subjects:
            raise ValueError('Validation/test patients overlap')
        thresholds[variant] = select_threshold(frame.label, frame.sepsis_probability)
        print(f'{variant}: validation threshold selected', flush=True)
    write_json(output / 'frozen_thresholds.json', thresholds)
    selected = {v: thresholds[v]['threshold'] for v in VARIANTS}
    rows = []
    for variant, frame in tests.items():
        test = _test_predictions(frame)
        for policy, threshold in [('fixed_0.5', .5), ('validation_max_f1', selected[variant])]:
            rows.append({'variant': variant, 'policy': policy, **operating_metrics(test.label, test.sepsis_probability, threshold)})
    pd.DataFrame(rows).to_csv(output / 'operating_points.csv', index=False)
    write_json(output / 'status.json', {'stage': 'paired_bootstrap'})
    pairs = paired_comparisons(tests, selected, n_resamples=n_resamples)
    report = {'exploratory': True, 'calibration': 'none', 'seed': 42, 'n_resamples': n_resamples,
              'method': 'paired_subject_cluster_percentile', 'confidence_level': .95,
              'threshold_uncertainty_included': False, 'training_uncertainty_included': False,
              'multiplicity_adjusted': False, 'primary_metric': 'auprc', 'comparisons': pairs}
    write_json(output / 'paired_comparisons.json', report)
    pd.DataFrame(pairs).to_csv(output / 'paired_comparisons.csv', index=False)
    if wandb_online:
        import config
        import wandb
        payload = {}
        for row in rows:
            for key, value in row.items():
                if isinstance(value, (int, float)) and value is not None:
                    payload[f"{row['policy']}/{row['variant']}/{key}"] = value
        for pair in pairs:
            for key in ('difference_a_minus_b', 'lower', 'upper', 'valid_resamples'):
                if pair[key] is not None:
                    payload[f"paired/{pair['model_a']}_vs_{pair['model_b']}/{pair['metric']}/{key}"] = pair[key]
        with wandb.init(entity=config.WANDB_ENTITY, project=config.WANDB_PROJECT, mode='online',
                        job_type='posthoc_analysis', name=f'{suite.name}-threshold-paired',
                        config={'n_resamples': n_resamples, 'threshold_policy': 'validation_max_f1', 'exploratory': True},
                        settings=wandb.Settings(console='off', disable_git=True, disable_code=True,
                            x_disable_stats=True, x_disable_meta=True)) as tracking:
            tracking.log(payload)
    write_json(output / 'status.json', {'stage': 'completed', 'variants': list(VARIANTS)})
    print('Threshold and paired analysis complete. Aggregate reports saved locally.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--wandb-online', action='store_true')
    args = parser.parse_args()
    try:
        run(args.suite, args.resamples, args.wandb_online)
    except Exception as exc:
        # Detailed exceptions may contain private file paths; keep them local.
        import traceback
        output = args.suite / 'posthoc_analysis'
        output.mkdir(parents=True, exist_ok=True)
        (output / 'error.log').write_text(traceback.format_exc())
        write_json(output / 'status.json', {'stage': 'failed', 'error_type': type(exc).__name__})
        raise SystemExit(f'Analysis failed ({type(exc).__name__}); details saved locally.')
