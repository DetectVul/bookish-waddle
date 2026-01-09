#!/usr/bin/env python3

import gc
import warnings
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_curve, fbeta_score
from tqdm import tqdm
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup, PreTrainedTokenizerBase,
    logging as transformers_logging
)

transformers_logging.set_verbosity_error()

from utils import (
    get_split_data, calc_class_weight,
    dataset_list, default_seed, compute_metrics, write_log, set_seed,
)

warnings.filterwarnings('ignore')

bert_config = {
    'model_name': 'microsoft/codebert-base',
    'max_length': 512,
    'batch_size': 32,
    'warmup_ratio': 0.1,
    'patience': 3,
    'max_epochs': 15,
    'num_workers': 4,
    'gradient_clip': 1.0,
    'head_ratio': 0.25,
    'use_amp': True,
}

dataset_configs = {
    'DetectVul/devign': {
        'learning_rate': 1.5e-5,
        'weight_decay': 0.1,
        'effective_batch_size': 64,
        'llrd_decay': 0.95,
    },
    'claudios/ReVeal': {
        'learning_rate': 3e-5,
        'weight_decay': 0.01,
        'effective_batch_size': 64,
        'llrd_decay': 0.95,
    },
    'colin/PrimeVul': {
        'learning_rate': 3e-5,
        'weight_decay': 0.01,
        'effective_batch_size': 64,
        'llrd_decay': 0.95,
    },
}

set_seed(default_seed)


def get_optimizer_with_llrd(model: nn.Module, lr: float, weight_decay: float,
                            llrd_decay: float = 0.95) -> torch.optim.AdamW:
    no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias']
    num_layers = 12

    optimizer_grouped_parameters = []

    classifier_params = [(n, p) for n, p in model.named_parameters() if 'classifier' in n]
    if classifier_params:
        optimizer_grouped_parameters.extend([
            {'params': [p for n, p in classifier_params if not any(nd in n for nd in no_decay)],
             'lr': lr, 'weight_decay': weight_decay},
            {'params': [p for n, p in classifier_params if any(nd in n for nd in no_decay)],
             'lr': lr, 'weight_decay': 0.0},
        ])

    embeddings_params = [(n, p) for n, p in model.named_parameters() if 'embeddings' in n]
    embed_lr = lr * (llrd_decay ** (num_layers + 1))
    if embeddings_params:
        optimizer_grouped_parameters.extend([
            {'params': [p for n, p in embeddings_params if not any(nd in n for nd in no_decay)],
             'lr': embed_lr, 'weight_decay': weight_decay},
            {'params': [p for n, p in embeddings_params if any(nd in n for nd in no_decay)],
             'lr': embed_lr, 'weight_decay': 0.0},
        ])

    for layer_idx in range(num_layers):
        layer_params = [(n, p) for n, p in model.named_parameters()
                        if f'encoder.layer.{layer_idx}.' in n]
        layer_lr = lr * (llrd_decay ** (num_layers - layer_idx))

        if layer_params:
            optimizer_grouped_parameters.extend([
                {'params': [p for n, p in layer_params if not any(nd in n for nd in no_decay)],
                 'lr': layer_lr, 'weight_decay': weight_decay},
                {'params': [p for n, p in layer_params if any(nd in n for nd in no_decay)],
                 'lr': layer_lr, 'weight_decay': 0.0},
            ])

    pooler_params = [(n, p) for n, p in model.named_parameters() if 'pooler' in n]
    if pooler_params:
        optimizer_grouped_parameters.extend([
            {'params': [p for n, p in pooler_params if not any(nd in n for nd in no_decay)],
             'lr': lr, 'weight_decay': weight_decay},
            {'params': [p for n, p in pooler_params if any(nd in n for nd in no_decay)],
             'lr': lr, 'weight_decay': 0.0},
        ])

    return torch.optim.AdamW(optimizer_grouped_parameters)


class TokenizedCodeDataset(Dataset):
    def __init__(self, codes: list[str], labels: list[int],
                 tokenizer: PreTrainedTokenizerBase, max_length: int = 512,
                 head_ratio: float = 0.25) -> None:
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.head_ratio = head_ratio

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.codes[idx],
            truncation=False,
            padding=False,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)

        if len(input_ids) > self.max_length:
            head_len = int(self.max_length * self.head_ratio)
            tail_len = self.max_length - head_len

            head_ids = input_ids[:head_len]
            tail_ids = input_ids[-tail_len:]
            input_ids = torch.cat([head_ids, tail_ids])

            head_mask = attention_mask[:head_len]
            tail_mask = attention_mask[-tail_len:]
            attention_mask = torch.cat([head_mask, tail_mask])
        else:
            pad_len = self.max_length - len(input_ids)
            if pad_len > 0:
                input_ids = torch.cat([input_ids, torch.zeros(pad_len, dtype=torch.long)])
                attention_mask = torch.cat([attention_mask, torch.zeros(pad_len, dtype=torch.long)])

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }


class CodeBERTClassifier:
    def __init__(self, config: dict = None, class_weight: np.ndarray | None = None) -> None:
        cfg = {**bert_config, **(config or {})}
        self.model_name = cfg['model_name']
        self.max_length = cfg['max_length']
        self.batch_size = cfg['batch_size']
        self.learning_rate = cfg.get('learning_rate', 2e-5)
        self.warmup_ratio = cfg['warmup_ratio']
        self.weight_decay = cfg.get('weight_decay', 0.01)
        self.max_epochs = cfg['max_epochs']
        self.patience = cfg['patience']
        self.num_workers = cfg['num_workers']
        self.gradient_clip = cfg.get('gradient_clip', 1.0)
        self.effective_batch_size = cfg.get('effective_batch_size', self.batch_size)
        self.llrd_decay = cfg.get('llrd_decay', None)
        self.head_ratio = cfg.get('head_ratio', 0.25)
        self.use_amp = cfg.get('use_amp', False)
        self.class_weight = class_weight

        self.accumulation_steps = max(1, self.effective_batch_size // self.batch_size)

        self.tokenizer_: PreTrainedTokenizerBase | None = None
        self.model_: nn.Module | None = None
        self.device_: torch.device | None = None
        self.best_threshold_: float = 0.5
        self.scaler_: GradScaler | None = None

    def fit(self, x_train: list[str], y_train: list[int],
            x_val: list[str] | None = None,
            y_val: list[int] | None = None) -> 'CodeBERTClassifier':
        self.device_ = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.tokenizer_ = AutoTokenizer.from_pretrained(self.model_name)
        self.model_ = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2,
            problem_type='single_label_classification'
        )
        self.model_.to(self.device_)

        train_dataset = TokenizedCodeDataset(
            x_train, y_train, self.tokenizer_, self.max_length, self.head_ratio
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                  num_workers=self.num_workers, pin_memory=True)

        has_val = x_val is not None and y_val is not None
        if has_val:
            val_dataset = TokenizedCodeDataset(
                x_val, y_val, self.tokenizer_, self.max_length, self.head_ratio
            )
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False,
                                    num_workers=self.num_workers, pin_memory=True)
            y_val_arr = np.array(y_val)

        if self.llrd_decay is not None:
            optimizer = get_optimizer_with_llrd(
                self.model_, self.learning_rate, self.weight_decay, self.llrd_decay
            )
        else:
            optimizer = torch.optim.AdamW(
                self.model_.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )

        total_steps = (len(train_loader) // self.accumulation_steps) * self.max_epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        if self.class_weight is not None:
            weights = torch.FloatTensor(self.class_weight).to(self.device_)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss()

        if self.use_amp:
            self.scaler_ = GradScaler()

        best_val_f2 = 0.0
        patience_counter = 0
        best_state = None

        for epoch in range(self.max_epochs):
            self.model_.train()
            train_loss = 0.0
            optimizer.zero_grad()

            progress = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{self.max_epochs}', leave=False)
            for step, batch in enumerate(progress):
                input_ids = batch['input_ids'].to(self.device_)
                attention_mask = batch['attention_mask'].to(self.device_)
                labels = batch['labels'].to(self.device_)

                with autocast(device_type='cuda', enabled=self.use_amp):
                    outputs = self.model_(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs.logits, labels) / self.accumulation_steps

                if self.use_amp:
                    self.scaler_.scale(loss).backward()
                else:
                    loss.backward()

                train_loss += loss.item() * self.accumulation_steps

                if (step + 1) % self.accumulation_steps == 0:
                    if self.use_amp:
                        self.scaler_.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=self.gradient_clip)
                        self.scaler_.step(optimizer)
                        self.scaler_.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=self.gradient_clip)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                progress.set_postfix(loss=f'{loss.item() * self.accumulation_steps:.4f}')

            if (step + 1) % self.accumulation_steps != 0:
                if self.use_amp:
                    self.scaler_.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=self.gradient_clip)
                    self.scaler_.step(optimizer)
                    self.scaler_.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=self.gradient_clip)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            avg_train_loss = train_loss / len(train_loader)

            if has_val:
                val_f2 = self._evaluate_f2(val_loader, y_val_arr)
                tqdm.write(f'Epoch {epoch + 1}: train_loss={avg_train_loss:.4f}, val_f2={val_f2:.4f}')

                if val_f2 > best_val_f2:
                    best_val_f2 = val_f2
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model_.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        tqdm.write(f'Early stopping at epoch {epoch + 1}')
                        break
            else:
                tqdm.write(f'Epoch {epoch + 1}: train_loss={avg_train_loss:.4f}')

        if best_state is not None:
            self.model_.load_state_dict({k: v.to(self.device_) for k, v in best_state.items()})

        if has_val:
            self.best_threshold_ = self._find_best_threshold(x_val, y_val)

        return self

    def _evaluate_f2(self, data_loader: DataLoader, y_true: np.ndarray) -> float:
        self.model_.eval()
        all_preds = []

        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device_)
                attention_mask = batch['attention_mask'].to(self.device_)

                with autocast(device_type='cuda', enabled=self.use_amp):
                    outputs = self.model_(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())

        y_pred = np.array(all_preds)
        return fbeta_score(y_true, y_pred, beta=2, pos_label=1, zero_division=0)

    def _find_best_threshold(self, x: list[str], y: list[int]) -> float:
        y_prob = self.predict_proba(x)
        prec, rec, thresholds = precision_recall_curve(y, y_prob)
        if len(thresholds) == 0:
            return 0.5
        f2 = 5 * (prec * rec) / (4 * prec + rec + 1e-8)
        idx = np.argmax(f2[:-1]) if len(f2) > 1 else 0
        return thresholds[idx] if idx < len(thresholds) else 0.5

    def _predict_raw(self, x: list[str]) -> np.ndarray:
        self.model_.eval()
        all_probs = []

        dataset = TokenizedCodeDataset(
            x, [0] * len(x), self.tokenizer_, self.max_length, self.head_ratio
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                            num_workers=self.num_workers, pin_memory=True)

        with torch.no_grad():
            for batch in tqdm(loader, desc='Predicting', leave=False):
                input_ids = batch['input_ids'].to(self.device_)
                attention_mask = batch['attention_mask'].to(self.device_)

                with autocast(device_type='cuda', enabled=self.use_amp):
                    outputs = self.model_(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=1)
                all_probs.append(probs.cpu().numpy())

        return np.vstack(all_probs)

    def predict(self, x: list[str]) -> np.ndarray:
        probs = self._predict_raw(x)
        return (probs[:, 1] >= self.best_threshold_).astype(int)

    def predict_proba(self, x: list[str]) -> np.ndarray:
        probs = self._predict_raw(x)
        return probs[:, 1]


def run_train(train_ds: str, all_datasets: list[str]) -> None:
    x_train, y_train, x_val, y_val, _, _ = get_split_data(train_ds)

    dataset_stats = {
        'n_train': len(x_train),
        'n_val': len(x_val),
        'class_dist_train': np.bincount(y_train).tolist(),
        'class_dist_val': np.bincount(y_val).tolist(),
        'imbalance_ratio': float(np.bincount(y_train)[0] / np.bincount(y_train)[1]) if np.bincount(y_train)[1] > 0 else float('inf'),
    }

    class_weight = calc_class_weight(y_train.tolist())

    ds_config = dataset_configs.get(train_ds, {})
    config = {**bert_config, **ds_config}

    clf = CodeBERTClassifier(config=config, class_weight=class_weight)

    clf.fit(x_train, y_train.tolist(), x_val=x_val, y_val=y_val.tolist())

    del x_train, y_train, x_val, y_val
    gc.collect()
    torch.cuda.empty_cache()

    cross_dataset_results = {}
    for eval_ds in all_datasets:
        _, _, _, _, eval_x_test, eval_y_test = get_split_data(eval_ds)

        y_pred = clf.predict(eval_x_test)
        y_prob = clf.predict_proba(eval_x_test)

        cross_dataset_results[eval_ds] = compute_metrics(eval_y_test, y_pred, y_prob)

        del eval_x_test, eval_y_test
        gc.collect()

    log_entry = {
        'train_dataset': train_ds,
        'timestamp': datetime.now().isoformat(),
        'model': 'CodeBERT',
        'config': config,
        'threshold': clf.best_threshold_,
        'dataset_stats': dataset_stats,
        'cross_dataset_results': cross_dataset_results,
    }

    write_log(log_entry, 'bert-result.json')


if __name__ == '__main__':
    for train_ds in tqdm(dataset_list, desc="Training datasets"):
        run_train(train_ds, dataset_list)
