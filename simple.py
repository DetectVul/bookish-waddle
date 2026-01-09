#!/usr/bin/env python3

import gc
import time
import warnings
from datetime import datetime

import numpy as np
from scipy.sparse import csr_matrix, hstack
from joblib import Parallel, delayed
from tqdm import tqdm

from utils import (
    get_split_data, calc_class_weight, get_classifiers,
    preprocessors, FeatureExtractor,
    dataset_list, compute_metrics, write_log, set_seed,
)
from utils.helpers import (
    extract_trivial_features,
    sparse_to_dense, sparse_to_gpu, find_threshold
)

warnings.filterwarnings('ignore')

set_seed()

feature_ablation = {
    'trivial_only': ['trivial'],
    'char_only': ['char_ngrams'],
    'word_only': ['word_ngrams'],
    'combined': ['trivial', 'char_ngrams', 'word_ngrams'],
}


def extract_features_in_memory(
    codes: list[str],
    extractor: FeatureExtractor,
) -> dict[str, csr_matrix]:
    trivial_std = extractor._get_trivial_std()
    trivial_raw = np.array(Parallel(n_jobs=-1, prefer='threads')(
        delayed(extract_trivial_features)(c) for c in codes
    ))
    trivial = np.nan_to_num((trivial_raw - extractor.trivial_mean_) / trivial_std, nan=0.0, posinf=0.0, neginf=0.0)

    char_ngrams, word_ngrams = extractor.transform_ngrams(codes)

    features = {
        'trivial': csr_matrix(trivial),
        'char_ngrams': char_ngrams,
        'word_ngrams': word_ngrams,
    }
    features['combined'] = hstack([
        features['trivial'], features['char_ngrams'],
        features['word_ngrams']
    ], format='csr')

    return features


def predict_only(clf, dev: str, X_test: csr_matrix, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    import cupy as cp

    if dev == 'gpu':
        X_test_gpu = sparse_to_gpu(X_test)
        if hasattr(clf, 'predict_proba'):
            y_prob = cp.asnumpy(clf.predict_proba(X_test_gpu))[:, 1]
            y_pred = (y_prob >= threshold).astype(int)
        else:
            y_pred = cp.asnumpy(clf.predict(X_test_gpu))
            y_prob = y_pred.astype(float)
        del X_test_gpu
        cp.get_default_memory_pool().free_all_blocks()

    elif dev == 'pytorch':
        X_test_d = sparse_to_dense(X_test)
        y_prob = clf.predict_proba(X_test_d)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

    else:
        X_test_d = sparse_to_dense(X_test)
        if hasattr(clf, 'predict_proba'):
            y_prob = clf.predict_proba(X_test_d)[:, 1]
            y_pred = (y_prob >= threshold).astype(int)
        else:
            y_pred = clf.predict(X_test_d)
            y_prob = y_pred.astype(float)

    return y_pred, y_prob


def train_predict(clf, dev: str, X_train: csr_matrix, X_val: csr_matrix,
                  X_test: csr_matrix, y_train: np.ndarray,
                  y_val: np.ndarray, threshold_strategy: str = 'f2') -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray | None]:
    import cupy as cp

    threshold = 0.5
    feature_importance = None
    train_start = time.time()

    if dev == 'gpu':
        X_train_gpu = sparse_to_gpu(X_train)
        y_train_gpu = cp.asarray(y_train)
        clf.fit(X_train_gpu, y_train_gpu)
        del X_train_gpu, y_train_gpu
        cp.get_default_memory_pool().free_all_blocks()

        train_time = time.time() - train_start

        if hasattr(clf, 'feature_importances_'):
            feature_importance = cp.asnumpy(clf.feature_importances_)

        X_val_gpu = sparse_to_gpu(X_val)
        if hasattr(clf, 'predict_proba'):
            y_prob_val = cp.asnumpy(clf.predict_proba(X_val_gpu))[:, 1]
            threshold = find_threshold(y_val, y_prob_val, threshold_strategy)
        del X_val_gpu
        cp.get_default_memory_pool().free_all_blocks()

        X_test_gpu = sparse_to_gpu(X_test)
        if hasattr(clf, 'predict_proba'):
            y_prob = cp.asnumpy(clf.predict_proba(X_test_gpu))[:, 1]
            y_pred = (y_prob >= threshold).astype(int)
        else:
            y_pred = cp.asnumpy(clf.predict(X_test_gpu))
            y_prob = y_pred.astype(float)
        del X_test_gpu
        cp.get_default_memory_pool().free_all_blocks()

    elif dev == 'pytorch':
        X_train_d = sparse_to_dense(X_train)
        X_val_d = sparse_to_dense(X_val)
        clf.fit(X_train_d, y_train, x_val=X_val_d, y_val=y_val)

        train_time = time.time() - train_start

        y_prob_val = clf.predict_proba(X_val_d)[:, 1]
        threshold = find_threshold(y_val, y_prob_val, threshold_strategy)
        del X_train_d, X_val_d

        X_test_d = sparse_to_dense(X_test)
        y_prob = clf.predict_proba(X_test_d)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

    else:
        X_train_d = sparse_to_dense(X_train)
        clf.fit(X_train_d, y_train)
        del X_train_d

        train_time = time.time() - train_start

        if hasattr(clf, 'feature_importances_'):
            feature_importance = clf.feature_importances_

        X_val_d = sparse_to_dense(X_val)
        if hasattr(clf, 'predict_proba'):
            y_prob_val = clf.predict_proba(X_val_d)[:, 1]
            threshold = find_threshold(y_val, y_prob_val, threshold_strategy)
        del X_val_d

        X_test_d = sparse_to_dense(X_test)
        if hasattr(clf, 'predict_proba'):
            y_prob = clf.predict_proba(X_test_d)[:, 1]
            y_pred = (y_prob >= threshold).astype(int)
        else:
            y_pred = clf.predict(X_test_d)
            y_prob = y_pred.astype(float)

    return y_pred, y_prob, train_time, threshold, feature_importance


class SimpleLoader:
    def __init__(self, codes, labels, batch_size=2048):
        self.codes = codes
        self.labels = labels
        self.batch_size = batch_size

    def __iter__(self):
        for i in range(0, len(self.codes), self.batch_size):
            yield (self.codes[i:i+self.batch_size],
                   self.labels[i:i+self.batch_size])


def run_train(train_ds: str, all_datasets: list[str], limit: int | None = None,
              ablation: bool = False, threshold_strategy: str = 'f2') -> None:
    X_train, y_train, X_val, y_val, X_test, y_test = get_split_data(train_ds, limit=limit)

    dataset_stats = {
        'n_train': len(X_train),
        'n_val': len(X_val),
        'n_test': len(X_test),
        'class_dist_train': np.bincount(y_train).tolist(),
        'class_dist_val': np.bincount(y_val).tolist(),
        'class_dist_test': np.bincount(y_test).tolist(),
        'imbalance_ratio': float(np.bincount(y_train)[0] / np.bincount(y_train)[1]) if np.bincount(y_train)[1] > 0 else float('inf'),
    }

    class_weight = calc_class_weight(y_train.tolist())
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    preprocessed_train = {}
    for prep_name, prep_fn in preprocessors.items():
        preprocessed_train[prep_name] = {
            'train': Parallel(n_jobs=-1, prefer='threads')(
                delayed(prep_fn)(c) for c in X_train
            ),
            'val': Parallel(n_jobs=-1, prefer='threads')(
                delayed(prep_fn)(c) for c in X_val
            ),
        }

    all_results = []
    feature_importances = {}

    feature_sets = feature_ablation if ablation else {'combined': ['trivial', 'char_ngrams', 'word_ngrams']}

    for prep_name in preprocessors.keys():
        X_train_prep = preprocessed_train[prep_name]['train']
        X_val_prep = preprocessed_train[prep_name]['val']

        extractor = FeatureExtractor()
        train_loader = SimpleLoader(X_train_prep, y_train.tolist())
        extractor.fit(train_loader, prep_fn=None)

        train_features = extract_features_in_memory(X_train_prep, extractor)
        val_features = extract_features_in_memory(X_val_prep, extractor)

        for feat_set_name, feat_list in feature_sets.items():
            if len(feat_list) == 1:
                train_X = train_features[feat_list[0]]
                val_X = val_features[feat_list[0]]
            else:
                train_X = hstack([train_features[f] for f in feat_list], format='csr')
                val_X = hstack([val_features[f] for f in feat_list], format='csr')

            classifiers = get_classifiers(feat_list[0] if len(feat_list) == 1 else 'combined',
                                          class_weight=class_weight,
                                          scale_pos_weight=scale_pos_weight)

            for clf_name, (dev, clf) in classifiers.items():
                try:
                    y_pred, y_prob, train_time, thresh, feat_imp = train_predict(
                        clf, dev, train_X, val_X, train_X, y_train, y_val, threshold_strategy
                    )

                    cross_dataset_results = {}
                    for eval_ds in all_datasets:
                        if eval_ds == train_ds:
                            eval_X_test, eval_y_test = X_test, y_test
                            eval_X_test_prep = Parallel(n_jobs=-1, prefer='threads')(
                                delayed(preprocessors[prep_name])(c) for c in eval_X_test
                            )
                        else:
                            _, _, _, _, eval_X_test, eval_y_test = get_split_data(eval_ds, limit=limit)
                            eval_X_test_prep = Parallel(n_jobs=-1, prefer='threads')(
                                delayed(preprocessors[prep_name])(c) for c in eval_X_test
                            )

                        eval_test_features = extract_features_in_memory(eval_X_test_prep, extractor)

                        if len(feat_list) == 1:
                            eval_test_X = eval_test_features[feat_list[0]]
                        else:
                            eval_test_X = hstack([eval_test_features[f] for f in feat_list], format='csr')

                        eval_y_pred, eval_y_prob = predict_only(clf, dev, eval_test_X, thresh)

                        cross_dataset_results[eval_ds] = compute_metrics(eval_y_test, eval_y_pred, eval_y_prob)

                        del eval_test_features
                        gc.collect()

                    metrics = {
                        'prep': prep_name,
                        'feat': feat_set_name,
                        'clf': clf_name,
                        'train_time': train_time,
                        'threshold': thresh,
                        'cross_dataset_results': cross_dataset_results,
                    }
                    all_results.append(metrics)

                    if feat_imp is not None and clf_name in ['RandomForest', 'XGBoost', 'DecisionTree']:
                        imp_key = f"{prep_name}/{feat_set_name}/{clf_name}"
                        feature_importances[imp_key] = feat_imp

                except Exception as e:
                    tqdm.write(f"Error: {train_ds}/{prep_name}/{feat_set_name}/{clf_name}: {e}")

        del train_features, val_features
        gc.collect()

    if not all_results:
        return

    best = max(all_results, key=lambda x: x['cross_dataset_results'][train_ds]['f1'])

    avg_feature_importances = {}
    for imp_key, imp in feature_importances.items():
        top_k = min(20, len(imp))
        top_indices = np.argsort(imp)[-top_k:][::-1]
        avg_feature_importances[imp_key] = {
            'top_indices': top_indices.tolist(),
            'top_importances': imp[top_indices].tolist(),
        }

    log_entry = {
        'train_dataset': train_ds,
        'timestamp': datetime.now().isoformat(),
        'ablation_mode': ablation,
        'threshold_strategy': threshold_strategy,
        'dataset_stats': dataset_stats,
        'best_model': {
            'preprocessing': best['prep'],
            'features': best['feat'],
            'classifier': best['clf'],
            'threshold': best['threshold'],
        },
        'best_model_cross_results': best['cross_dataset_results'],
        'all_results': [
            {
                'prep': r['prep'],
                'feat': r['feat'],
                'clf': r['clf'],
                'train_time': r['train_time'],
                'threshold': r['threshold'],
                'cross_dataset_results': r['cross_dataset_results'],
            }
            for r in sorted(all_results, key=lambda x: -x['cross_dataset_results'][train_ds]['f1'])
        ],
        'feature_importances': avg_feature_importances,
    }

    write_log(log_entry, 'simple-result.json')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Vulnerability detection with ML')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit samples for quick testing (e.g., --limit 500)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='Run only on specific dataset (e.g., DetectVul/devign)')
    parser.add_argument('--ablation', action='store_true',
                        help='Run feature ablation study (test each feature group separately)')
    parser.add_argument('--threshold-strategy', type=str, default='f2',
                        choices=['f1', 'f2'],
                        help='Threshold optimization strategy (default: f2, weights recall 2x)')
    args = parser.parse_args()

    train_datasets = [args.dataset] if args.dataset else dataset_list

    for train_ds in tqdm(train_datasets, desc="Training datasets"):
        run_train(train_ds, dataset_list, limit=args.limit, ablation=args.ablation,
                  threshold_strategy=args.threshold_strategy)
