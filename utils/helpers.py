import json
import math
import random
import re
from collections import Counter
from typing import Callable, Any

import cupy as cp
import numpy as np
import torch
from sklearn.metrics import (
    precision_recall_curve, confusion_matrix, f1_score, fbeta_score,
    matthews_corrcoef, average_precision_score,
    accuracy_score, precision_score, recall_score
)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix

dataset_list = [
    "DetectVul/devign",
    "colin/PrimeVul",
    "claudios/ReVeal",
]

default_seed = 42


def set_seed(seed: int = default_seed) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        'acc': accuracy_score(y_true, y_pred),
        'prec': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        'rec': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f1': f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f2': fbeta_score(y_true, y_pred, beta=2, pos_label=1, zero_division=0),
        'mcc': matthews_corrcoef(y_true, y_pred),
        'pr_auc': average_precision_score(y_true, y_prob),
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'n_samples': len(y_true),
        'n_pos': int(np.sum(y_true == 1)),
        'n_neg': int(np.sum(y_true == 0)),
    }


def write_log(log_entry: dict, log_file: str) -> None:
    def round_floats(obj):
        if isinstance(obj, dict):
            return {k: round_floats(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [round_floats(v) for v in obj]
        elif isinstance(obj, (float, np.floating)):
            return round(float(obj), 4)
        elif isinstance(obj, (int, np.integer)):
            return int(obj)
        return obj

    with open(log_file, 'a') as f:
        f.write(json.dumps(round_floats(log_entry)) + '\n')

keyword_map = {
    'if': '2', 'int': '3', 'case': '4', 'return': '5',
    'break': '6', 'struct': '7', 'char': '8', 'else': '9'
}


def preprocess_raw(code: str) -> str:
    return code


def preprocess_symbols(code: str) -> str:
    return re.sub(r'[a-zA-Z0-9]', '', code)


def preprocess_keywords(code: str) -> str:
    # Step 1: Replace keywords with placeholder tokens to protect them
    for kw, digit in keyword_map.items():
        code = re.sub(rf'\b{kw}\b', f'__KW{digit}__', code)
    # Step 2: Remove digits 2-9 (keep 0 and 1 per paper)
    code = re.sub(r'[2-9]', '', code)
    # Step 3: Restore keyword placeholders to their digit values
    for digit in keyword_map.values():
        code = code.replace(f'__KW{digit}__', digit)
    # Step 4: Remove all alphabetic characters
    code = re.sub(r'[a-zA-Z]', '', code)
    return code


preprocessors = {
    'Method0_Raw': preprocess_raw,
    'Method1_Symbols': preprocess_symbols,
    'Method2_Keywords': preprocess_keywords,
}


def entropy(text: str) -> float:
    if not text:
        return 0.0
    cnt = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


def calc_nesting_depth(code: str) -> int:
    depth = max_depth = 0
    for char in code:
        if char == '{':
            depth += 1
            max_depth = max(max_depth, depth)
        elif char == '}':
            depth -= 1
    return max_depth


def extract_operator_features(code: str) -> list[int]:
    bitwise = sum(code.count(op) for op in ['<<', '>>', '&', '|', '^', '~'])
    arith = sum(code.count(op) for op in ['%', '+', '-', '/'])
    compare = sum(len(re.findall(p, code)) for p in [
        r'==', r'!=', r'<=', r'>=',
        r'(?<![=!<>])<(?!=)', r'(?<![=<>])>(?!=)'
    ])
    return [
        bitwise, arith, compare,
        code.count('<<'), code.count('>>'),
        code.count('%'),
        code.count('&'), code.count('|'), code.count('^'),
    ]


c_operators = {
    '+', '-', '*', '/', '%', '++', '--',
    '==', '!=', '<', '>', '<=', '>=',
    '&&', '||', '!',
    '&', '|', '^', '~', '<<', '>>',
    '=', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<=', '>>=',
    '->', '.', ',', ';', ':', '?',
    '(', ')', '[', ']', '{', '}',
    'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'break', 'continue',
    'return', 'goto', 'sizeof', 'typedef', 'struct', 'union', 'enum',
    'int', 'char', 'float', 'double', 'void', 'long', 'short', 'unsigned', 'signed',
    'const', 'static', 'extern', 'register', 'volatile', 'auto',
}


def extract_halstead_features(code: str) -> list[float]:
    operator_pattern = r'(\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[+\-*/%<>=!&|^~;,:.?\[\]{}()])'
    operand_pattern = r'\b([a-zA-Z_]\w*|\d+\.?\d*)\b'

    ops = re.findall(operator_pattern, code)
    operands = [m for m in re.findall(operand_pattern, code) if m not in c_operators]

    unique_ops = len(set(ops))
    unique_operands = len(set(operands))
    total_ops = len(ops)
    total_operands = len(operands)

    vocab = unique_ops + unique_operands
    length = total_ops + total_operands
    volume = length * math.log2(vocab) if vocab > 1 else 0
    difficulty = (unique_ops / 2) * (total_operands / unique_operands) if unique_operands > 0 else 0
    effort = difficulty * volume

    return [vocab, length, volume, difficulty, effort]


def extract_type_features(code: str) -> list[int]:
    casts = len(re.findall(r'\(\s*\w+\s*\*?\s*\)', code))
    void_ptr = len(re.findall(r'\bvoid\s*\*', code))
    sizeof_cnt = len(re.findall(r'\bsizeof\b', code))
    cpp_cast = len(re.findall(r'\b(static_cast|dynamic_cast|reinterpret_cast|const_cast)\b', code))
    return [casts, void_ptr, sizeof_cnt, cpp_cast]


def extract_magic_features(code: str) -> list[int]:
    hex_nums = len(re.findall(r'0x[0-9a-fA-F]+', code))
    large_ints = len(re.findall(r'\b[1-9]\d{2,}\b', code))
    string_lits = len(re.findall(r'"[^"]*"', code))
    return [hex_nums, large_ints, string_lits]


def extract_style_features(code: str) -> list[float]:
    lines = code.split('\n')
    n_lines = len(lines)
    comment_lines = sum(1 for line in lines if '//' in line or '/*' in line)
    comment_density = comment_lines / max(n_lines, 1)
    line_lens = [len(line) for line in lines]
    avg_line_len = float(np.mean(line_lens)) if line_lens else 0.0
    max_line_len = max(line_lens) if line_lens else 0
    indents = [len(line) - len(line.lstrip()) for line in lines]
    indent_var = float(np.var(indents)) if len(indents) > 1 else 0.0
    return [comment_density, avg_line_len, max_line_len, indent_var, n_lines]


def extract_trivial_features(code: str) -> list[float]:
    if not code:
        return [0.0] * 37

    if_count = len(re.findall(r'\bif\b', code))
    else_count = len(re.findall(r'\belse\b', code))
    else_if_count = len(re.findall(r'\belse\s+if\b', code))
    if_complexity = (else_count + else_if_count) / max(if_count, 1)

    base = [
        len(code),
        len(set(code)),
        entropy(code),
        calc_nesting_depth(code),
        code.count('->'),
        if_count,
        if_complexity,
        len(re.findall(r'\bwhile\b', code)),
        len(re.findall(r'\bfor\b', code)),
        code.count('*'),
        code.count('['),
    ]
    return (base + extract_operator_features(code) + extract_halstead_features(code) +
            extract_type_features(code) + extract_magic_features(code) + extract_style_features(code))


def find_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                   strategy: str = 'f2') -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5

    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    if len(thresh) == 0:
        return 0.5

    if strategy == 'f1':
        score = 2 * (prec * rec) / (prec + rec + 1e-8)
    elif strategy == 'f2':
        score = 5 * (prec * rec) / (4 * prec + rec + 1e-8)
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'f1' or 'f2'.")

    idx = np.argmax(score[:-1]) if len(score) > 1 else 0
    if idx < len(thresh):
        return float(thresh[idx])

    return 0.5


class FeatureExtractor:
    def __init__(self, use_info_gain: bool = True,
                 char_ngram_range: tuple[int, int] = (1, 5),
                 word_ngram_range: tuple[int, int] = (1, 4),
                 max_char_features: int = 500,
                 max_word_features: int = 300) -> None:
        self.use_info_gain = use_info_gain
        self.char_ngram_range = char_ngram_range
        self.word_ngram_range = word_ngram_range
        self.max_char_features = max_char_features
        self.max_word_features = max_word_features

        self.char_vectorizer_: CountVectorizer | None = None
        self.word_vectorizer_: CountVectorizer | None = None
        self.char_feature_indices_: np.ndarray | None = None
        self.word_feature_indices_: np.ndarray | None = None
        self.trivial_mean_: np.ndarray | None = None
        self.trivial_m2_: np.ndarray | None = None
        self.n_samples_seen_: int = 0

    def _get_trivial_std(self) -> np.ndarray:
        variance = self.trivial_m2_ / self.n_samples_seen_
        return np.sqrt(variance + 1e-8)

    def _select_by_chi2(self, X: csr_matrix, y: np.ndarray, k: int) -> np.ndarray:
        chi2_scores, _ = chi2(X, y)
        chi2_scores = np.nan_to_num(chi2_scores, nan=0.0)
        top_k_indices = np.argsort(chi2_scores)[-k:]
        return np.sort(top_k_indices)

    def fit(self, train_loader: Any,
            prep_fn: Callable[[str], str] | None = None) -> 'FeatureExtractor':
        train_texts = []
        train_labels = []

        for batch_codes, batch_labels in train_loader:
            codes = [prep_fn(c) if prep_fn else c for c in batch_codes]
            train_texts.extend(codes)
            train_labels.extend(batch_labels)

        trivial_all = np.array(Parallel(n_jobs=-1, prefer='threads')(
            delayed(extract_trivial_features)(c) for c in train_texts
        ))

        self.trivial_mean_ = np.mean(trivial_all, axis=0)
        self.trivial_m2_ = np.var(trivial_all, axis=0) * len(trivial_all)
        self.n_samples_seen_ = len(train_texts)

        train_labels = np.array(train_labels)

        self.char_vectorizer_ = CountVectorizer(
            analyzer='char',
            ngram_range=self.char_ngram_range,
            max_features=5000
        )
        self.word_vectorizer_ = CountVectorizer(
            analyzer='word',
            ngram_range=self.word_ngram_range,
            max_features=3000
        )

        # Fit vectorizers
        char_features = self.char_vectorizer_.fit_transform(train_texts)
        word_features = self.word_vectorizer_.fit_transform(train_texts)

        if self.use_info_gain:
            n_char = min(self.max_char_features, char_features.shape[1])
            n_word = min(self.max_word_features, word_features.shape[1])

            self.char_feature_indices_ = self._select_by_chi2(
                char_features, train_labels, n_char
            )
            self.word_feature_indices_ = self._select_by_chi2(
                word_features, train_labels, n_word
            )
        else:
            self.char_feature_indices_ = np.arange(char_features.shape[1])
            self.word_feature_indices_ = np.arange(word_features.shape[1])

        del train_texts, char_features, word_features

        return self

    def transform_ngrams(self, texts: list[str]) -> tuple[csr_matrix, csr_matrix]:
        char_all = self.char_vectorizer_.transform(texts)
        word_all = self.word_vectorizer_.transform(texts)

        char_selected = char_all[:, self.char_feature_indices_]
        word_selected = word_all[:, self.word_feature_indices_]

        return char_selected, word_selected


def sparse_to_dense(sparse_mat: csr_matrix, batch_size: int = 5000) -> np.ndarray:
    n_samples, n_features = sparse_mat.shape
    dense = np.empty((n_samples, n_features), dtype=np.float32)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        dense[start:end] = sparse_mat[start:end].toarray()

    return dense


def sparse_to_gpu(sparse_mat: csr_matrix, batch_size: int = 5000) -> cp.ndarray:
    n_samples, n_features = sparse_mat.shape
    gpu_arr = cp.empty((n_samples, n_features), dtype=cp.float32)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_dense = sparse_mat[start:end].toarray().astype(np.float32)
        gpu_arr[start:end] = cp.asarray(batch_dense)
        del batch_dense

    return gpu_arr


