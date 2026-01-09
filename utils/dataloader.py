import numpy as np
from datasets import load_dataset

dataset_config = {
    "DetectVul/devign": {"code": "func", "label": "target"},
    "colin/PrimeVul": {"code": "func", "label": "target"},
    "claudios/ReVeal": {"code": "functionSource", "label": "label"},
}


def calc_class_weight(y: list[int]) -> np.ndarray:
    counts = np.bincount(y)
    return len(y) / (2 * counts)


def get_split_data(name: str, limit: int | None = None) -> tuple[
    list[str], np.ndarray, list[str], np.ndarray, list[str], np.ndarray
]:
    ds = load_dataset(name)
    cfg = dataset_config[name]

    train_ds = ds['train']
    val_ds = ds['validation']
    test_ds = ds['test']

    if limit is not None:
        train_ds = train_ds.select(range(min(limit, len(train_ds))))
        val_ds = val_ds.select(range(min(limit // 5, len(val_ds))))
        test_ds = test_ds.select(range(min(limit // 5, len(test_ds))))

    X_train = [item[cfg['code']] for item in train_ds]
    y_train = np.array([int(item[cfg['label']]) for item in train_ds])

    X_val = [item[cfg['code']] for item in val_ds]
    y_val = np.array([int(item[cfg['label']]) for item in val_ds])

    X_test = [item[cfg['code']] for item in test_ds]
    y_test = np.array([int(item[cfg['label']]) for item in test_ds])

    return X_train, y_train, X_val, y_val, X_test, y_test
