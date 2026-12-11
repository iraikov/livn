"""Static baselines: models that map the stimulus ``x`` straight to ``z``.

They ignore any activity before the stimulus, so they show what a surrogate
gets from the stimulus alone.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..dataset import ResponseDataset
from .base import FitResult, register


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


@register
class RidgeStatic:
    """Standardized ``x``, then ridge regression to ``z``.

    Configuration: ``alpha``, the ridge penalty.
    """

    name = "RidgeStatic"
    kind = "static"

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self._scaler: StandardScaler | None = None
        self._model: Ridge | None = None

    @classmethod
    def grid(cls) -> list[dict]:
        return [{"alpha": float(a)} for a in np.logspace(-3, 3, 7)]

    @classmethod
    def with_length(cls, config: dict, length: int) -> dict:
        return dict(config)

    def fit(
        self,
        dataset: ResponseDataset,
        rows: np.ndarray,
        config: dict,
        validate_rows: np.ndarray | None = None,
    ) -> FitResult:
        self._scaler = StandardScaler().fit(dataset.X[rows])
        self._model = Ridge(alpha=float(config["alpha"]))
        self._model.fit(self._scaler.transform(dataset.X[rows]), dataset.z_gt[rows])
        train_loss = _mse(self.response(dataset, rows), dataset.z_gt[rows])
        loss = float("nan")
        if validate_rows is not None:
            loss = _mse(
                self.response(dataset, validate_rows), dataset.z_gt[validate_rows]
            )
        return FitResult(
            best_step=0, best_loss=loss, curve=[loss], train_loss=train_loss
        )

    def response(self, dataset: ResponseDataset, rows: np.ndarray) -> np.ndarray:
        if self._model is None or self._scaler is None:
            raise RuntimeError("RidgeStatic is not fitted")
        return self._model.predict(self._scaler.transform(dataset.X[rows]))


@register
class MLPStatic:
    """Standardized ``x``, then a two-layer perceptron (64, 64) to standardized ``z``.

    Training runs one epoch per step with ``partial_fit``. With validation
    rows, the model is scored after every epoch, the best epoch is reported,
    and the weights of the best epoch are kept. Without validation rows it
    trains for ``epochs`` epochs. The initial weights depend only on the seed.

    Configuration: ``alpha`` (L2 penalty), ``max_epochs`` (cap when
    validating) and ``epochs`` (length without validation).
    """

    name = "MLPStatic"
    kind = "static"
    hidden = (64, 64)

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self._x_scaler: StandardScaler | None = None
        self._z_scaler: StandardScaler | None = None
        self._model: MLPRegressor | None = None

    @classmethod
    def grid(cls) -> list[dict]:
        return [{"alpha": 1e-4, "max_epochs": 200}]

    @classmethod
    def with_length(cls, config: dict, length: int) -> dict:
        return {**config, "epochs": max(1, int(length))}

    def _new_model(self, config: dict) -> MLPRegressor:
        return MLPRegressor(
            hidden_layer_sizes=self.hidden,
            alpha=float(config.get("alpha", 1e-4)),
            random_state=self.seed,
            early_stopping=False,
        )

    def fit(
        self,
        dataset: ResponseDataset,
        rows: np.ndarray,
        config: dict,
        validate_rows: np.ndarray | None = None,
    ) -> FitResult:
        X, Z = dataset.X, dataset.z_gt
        self._x_scaler = StandardScaler().fit(X[rows])
        self._z_scaler = StandardScaler().fit(Z[rows])
        xs = self._x_scaler.transform(X[rows])
        zs = self._z_scaler.transform(Z[rows])
        self._model = self._new_model(config)
        validating = validate_rows is not None
        n_epochs = int(config["max_epochs"] if validating else config["epochs"])
        curve: list[float] = []
        best = (np.inf, 0, None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for epoch in range(1, n_epochs + 1):
                self._model.partial_fit(xs, zs)
                if not np.all(np.isfinite(self._model.coefs_[-1])):
                    return FitResult(epoch, float("nan"), curve, failed=True)
                if validating:
                    loss = _mse(self.response(dataset, validate_rows), Z[validate_rows])
                    curve.append(loss)
                    if loss < best[0]:
                        state = (
                            [w.copy() for w in self._model.coefs_],
                            [b.copy() for b in self._model.intercepts_],
                        )
                        best = (loss, epoch, state)
        if validating:
            self._model.coefs_, self._model.intercepts_ = best[2]
            best_loss, best_step = best[0], best[1]
        else:
            best_loss, best_step = float("nan"), n_epochs
        train_loss = _mse(self.response(dataset, rows), Z[rows])
        return FitResult(best_step, float(best_loss), curve, train_loss=train_loss)

    def response(self, dataset: ResponseDataset, rows: np.ndarray) -> np.ndarray:
        if self._model is None or self._x_scaler is None or self._z_scaler is None:
            raise RuntimeError("MLPStatic is not fitted")
        zs = self._model.predict(self._x_scaler.transform(dataset.X[rows]))
        return self._z_scaler.inverse_transform(zs.reshape(len(rows), -1))
