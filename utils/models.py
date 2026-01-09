from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from cuml.naive_bayes import GaussianNB as cuGaussianNB, MultinomialNB as cuMultinomialNB
from cuml.svm import SVC as cuSVC
from cuml.neighbors import KNeighborsClassifier as cuKNN
from cuml.cluster import KMeans as cuKMeans
from cuml.ensemble import RandomForestClassifier as cuRF

default_random_state = 42


class KMeansClassifier:
    def __init__(self, n_clusters: int = 2, random_state: int = default_random_state):
        self.kmeans = cuKMeans(n_clusters=n_clusters, random_state=random_state)
        self.cluster_to_class: dict[int, int] = {}

    def fit(self, X, y) -> 'KMeansClassifier':
        import cupy as cp
        self.kmeans.fit(X)
        labels = cp.asnumpy(self.kmeans.labels_)
        if hasattr(y, 'get'):
            y = y.get()

        for cluster in range(self.kmeans.n_clusters):
            mask = labels == cluster
            if mask.sum() > 0:
                self.cluster_to_class[cluster] = int(np.round(y[mask].mean()))
            else:
                self.cluster_to_class[cluster] = 0
        return self

    def predict(self, X) -> np.ndarray:
        import cupy as cp
        clusters = cp.asnumpy(self.kmeans.predict(X))
        return np.array([self.cluster_to_class[c] for c in clusters])


class MLP(nn.Module):
    def __init__(self, input_size: int, hidden: tuple[int, ...] = (100, 50),
                 n_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        layers = []
        prev_size = input_size
        for hidden_size in hidden:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPClassifier:
    def __init__(self, hidden: tuple[int, ...] = (100, 50), max_iter: int = 500,
                 learning_rate: float = 0.001, batch_size: int = 256,
                 dropout: float = 0.3, weight_decay: float = 1e-4,
                 patience: int = 20, class_weight: np.ndarray | None = None) -> None:
        self.hidden = hidden
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.patience = patience
        self.class_weight = class_weight
        self.model = None
        self.device_ = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def fit(self, X: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> 'MLPClassifier':
        if hasattr(X, 'get'):
            X = X.get()
        if hasattr(y, 'get'):
            y = y.get()

        X_tensor = torch.FloatTensor(X).to(self.device_)
        y_tensor = torch.LongTensor(y).to(self.device_)

        has_val = x_val is not None and y_val is not None
        if has_val:
            if hasattr(x_val, 'get'):
                x_val = x_val.get()
            if hasattr(y_val, 'get'):
                y_val = y_val.get()
            X_val_tensor = torch.FloatTensor(x_val).to(self.device_)
            y_val_tensor = torch.LongTensor(y_val).to(self.device_)

        self.model = MLP(X.shape[1], self.hidden, 2, self.dropout).to(self.device_)
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate,
                               weight_decay=self.weight_decay)

        if self.class_weight is not None:
            weights = torch.FloatTensor(self.class_weight).to(self.device_)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss()

        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size,
                                             shuffle=True)

        best_loss = float('inf')
        wait = 0
        best_state = None

        progress = tqdm(range(self.max_iter), desc="MLP", leave=False)
        for _ in progress:
            self.model.train()
            loss_sum = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                out = self.model(batch_X)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()

            train_loss = loss_sum / len(loader)

            if has_val:
                self.model.eval()
                with torch.no_grad():
                    val_out = self.model(X_val_tensor)
                    val_loss = criterion(val_out, y_val_tensor).item()
                progress.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")
                monitor = val_loss
            else:
                progress.set_postfix(loss=f"{train_loss:.4f}")
                monitor = train_loss

            if monitor < best_loss:
                best_loss = monitor
                wait = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device_) for k, v in best_state.items()})

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if hasattr(X, 'get'):
            X = X.get()

        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device_)
            out = self.model(X_tensor)
            _, pred = torch.max(out, 1)
            return pred.cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(X, 'get'):
            X = X.get()

        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device_)
            out = self.model(X_tensor)
            prob = torch.softmax(out, dim=1)
            return prob.cpu().numpy()


def get_classifiers(feature_type: str,
                    class_weight: np.ndarray | None = None,
                    scale_pos_weight: float | None = None) -> dict[str, tuple[str, Any]]:
    if feature_type in ['char_ngrams', 'word_ngrams']:
        naive_bayes = cuMultinomialNB()
    else:
        naive_bayes = cuGaussianNB()

    xgb_scale = scale_pos_weight if scale_pos_weight is not None else 1.0

    return {
        'NaiveBayes': ('gpu', naive_bayes),
        'KNN': ('gpu', cuKNN(n_neighbors=5)),
        'KMeans': ('gpu', KMeansClassifier(n_clusters=2)),
        'SVM': ('gpu', cuSVC(kernel='rbf', probability=True, class_weight='balanced')),
        'DecisionTree': ('cpu', DecisionTreeClassifier(random_state=default_random_state,
                                                       class_weight='balanced')),
        'RandomForest': ('gpu', cuRF(n_estimators=100, random_state=default_random_state)),
        'XGBoost': ('cpu', XGBClassifier(n_estimators=100, max_depth=6, n_jobs=-1,
                                         random_state=default_random_state,
                                         eval_metric='logloss',
                                         scale_pos_weight=xgb_scale)),
        'MLP': ('pytorch', MLPClassifier(hidden=(512, 128, 32), max_iter=1000,
                                         patience=100, class_weight=class_weight)),
    }
