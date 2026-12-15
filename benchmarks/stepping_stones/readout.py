"""
Linear readouts from responses to targets, with block cross-validated ridge.

Responses and targets are standardized on the training rows; the ridge
penalty is chosen on block-grouped folds of the training rows, separately for
each representation; R^2 is measured on the test rows.
"""

from dataclasses import dataclass

import numpy as np

from .validation import BlockKFold

DEFAULT_ALPHAS = tuple(float(a) for a in np.logspace(-3, 3, 13))


def _as_2d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return y[:, None] if y.ndim == 1 else y


def _standardizer(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = a.mean(axis=0)
    scale = a.std(axis=0)
    return mean, np.where(scale > 0.0, scale, 1.0)


def r2(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """
    Coefficient of determination of ``pred`` against ``y``, one value per
    output column.
    """
    y, pred = _as_2d(y), _as_2d(pred)
    ss_res = ((y - pred) ** 2).sum(axis=0)
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - ss_res / np.where(ss_tot > 0.0, ss_tot, np.finfo(float).tiny)


@dataclass
class LinearFit:
    """
    A fitted readout ``y = z W + c`` in the original units of ``z`` and ``y``.

    Attributes:
        alpha: Chosen ridge penalty.
        coef: Weights ``W``, shape ``(C, K)``.
        intercept: Offsets ``c``, shape ``(K,)``.
        cv_loss: Mean validation loss over the block folds for each penalty.
    """

    alpha: float
    coef: np.ndarray
    intercept: np.ndarray
    cv_loss: dict[float, float]

    def predict(self, z: np.ndarray) -> np.ndarray:
        """
        Readout prediction for responses ``z``, shape ``(N, K)``.
        """
        return np.asarray(z, dtype=float) @ self.coef + self.intercept


@dataclass
class ReadoutResult:
    """
    Ground-truth and surrogate readouts of one target.

    Arrays have one entry per target output.

    Attributes:
        r2_gt: Test R^2 of the readout from the ground-truth responses.
        r2_sur: Test R^2 of the readout from the surrogate responses.
        retention: ``r2_sur / r2_gt``; NaN where ``r2_gt <= 0``.
        retention_capped: ``retention`` limited to at most 1, so a surrogate
            gets no credit for a readout better than the ground truth's.
        feasible: ``r2_gt`` reaches the feasibility cut-off.
        alpha_gt, alpha_sur: Chosen ridge penalties.
        y_gt, y_sur: Readout predictions on every row, shape ``(N, K)``.
    """

    r2_gt: np.ndarray
    r2_sur: np.ndarray
    retention: np.ndarray
    retention_capped: np.ndarray
    feasible: np.ndarray
    alpha_gt: float
    alpha_sur: float
    y_gt: np.ndarray
    y_sur: np.ndarray


class Readout:
    """
    Ridge readout with standardization and a block cross-validated penalty.

    Responses and targets are standardized with the mean and standard
    deviation of the training rows. The penalty is the one with the lowest
    mean squared error over block folds of the training rows; the readout is
    then refitted on all training rows.

    Args:
        alphas: Candidate ridge penalties (on standardized data).
        n_folds: Number of block folds over the training rows.
        feasibility_cutoff: Minimum ground-truth R^2 for a feasible target.
    """

    def __init__(
        self,
        alphas: tuple[float, ...] = DEFAULT_ALPHAS,
        n_folds: int = 3,
        feasibility_cutoff: float = 0.1,
    ) -> None:
        self.alphas = tuple(float(a) for a in alphas)
        self.n_folds = int(n_folds)
        self.feasibility_cutoff = float(feasibility_cutoff)

    def _solve(self, zs: np.ndarray, ys: np.ndarray, alpha: float) -> tuple:
        """
        Ridge solution on centered copies of the standardized ``zs`` and
        ``ys``. Returns the weights ``B`` and the column means ``z0``, ``y0``
        that were removed.
        """
        z0, y0 = zs.mean(axis=0), ys.mean(axis=0)
        zc, yc = zs - z0, ys - y0
        gram = zc.T @ zc + alpha * np.eye(zc.shape[1])
        return np.linalg.solve(gram, zc.T @ yc), z0, y0

    def _fit_standardized(self, zs: np.ndarray, ys: np.ndarray, alpha: float) -> tuple:
        """
        Weights and centering of the readout on standardized data; a
        subclass may constrain the weights.
        """
        return self._solve(zs, ys, alpha)

    def fit(
        self, z: np.ndarray, y: np.ndarray, block: np.ndarray, train_indices: np.ndarray
    ) -> LinearFit:
        """
        Choose the penalty on block folds of ``train_indices`` and fit on all of
        them.

        Args:
            z: Responses, shape ``(N, C)``.
            y: Targets, shape ``(N,)`` or ``(N, K)``.
            block: Block index of every row.
            train_indices: Indices of the rows used for fitting and for
                choosing the penalty.

        Returns:
            The fitted readout, in the original units of ``z`` and ``y``.
        """
        z, y = np.asarray(z, dtype=float), _as_2d(y)
        zm, zsd = _standardizer(z[train_indices])
        ym, ysd = _standardizer(y[train_indices])
        zs, ys = (z - zm) / zsd, (y - ym) / ysd
        folds = BlockKFold(block, train_indices, self.n_folds)
        cv_loss = {}
        for alpha in self.alphas:
            losses = []
            for fit_rows, val_rows in folds:
                B, z0, y0 = self._fit_standardized(zs[fit_rows], ys[fit_rows], alpha)
                pred = (zs[val_rows] - z0) @ B + y0
                losses.append(float(np.mean((ys[val_rows] - pred) ** 2)))
            cv_loss[alpha] = float(np.mean(losses))
        alpha = min(cv_loss, key=lambda a: (cv_loss[a], a))
        B, z0, y0 = self._fit_standardized(zs[train_indices], ys[train_indices], alpha)
        coef = (B / zsd[:, None]) * ysd[None, :]
        intercept = ym + (y0 - (z0 + zm / zsd) @ B) * ysd
        return LinearFit(alpha=alpha, coef=coef, intercept=intercept, cv_loss=cv_loss)

    def fit_pair(
        self,
        z_gt: np.ndarray,
        z_sur: np.ndarray,
        y: np.ndarray,
        block: np.ndarray,
        train_indices: np.ndarray,
        test_indices: np.ndarray,
    ) -> ReadoutResult:
        """
        Fit and score the ground-truth and surrogate readouts of ``y``.

        Each representation gets its own standardization and penalty. Both
        readouts are fitted on ``train_indices`` and scored on ``test_indices``.

        Args:
            z_gt: Ground-truth responses for every row.
            z_sur: Surrogate responses for every row.
            y: Targets, shape ``(N,)`` or ``(N, K)``.
            block: Block index of every row.
            train_indices: Indices of the rows for fitting and for choosing
                the penalties.
            test_indices: Indices of the rows for scoring.
        """
        y2 = _as_2d(y)
        fit_gt = self.fit(z_gt, y2, block, train_indices)
        fit_sur = self.fit(z_sur, y2, block, train_indices)
        y_gt, y_sur = fit_gt.predict(z_gt), fit_sur.predict(z_sur)
        r2_gt = r2(y2[test_indices], y_gt[test_indices])
        r2_sur = r2(y2[test_indices], y_sur[test_indices])
        with np.errstate(divide="ignore", invalid="ignore"):
            retention = np.where(r2_gt > 0.0, r2_sur / r2_gt, np.nan)
        return ReadoutResult(
            r2_gt=r2_gt,
            r2_sur=r2_sur,
            retention=retention,
            retention_capped=np.minimum(retention, 1.0),
            feasible=r2_gt >= self.feasibility_cutoff,
            alpha_gt=fit_gt.alpha,
            alpha_sur=fit_sur.alpha,
            y_gt=y_gt,
            y_sur=y_sur,
        )


class ReducedRankReadout(Readout):
    """
    Reduced-rank ridge readout shared across the K outputs of one task.

    The ridge solution ``B`` (one shared penalty) is projected onto the ``rank``
    leading right singular vectors ``V_r`` of the fitted values of the
    ridge-augmented design ``[Z; sqrt(alpha) I] B``, giving ``B V_r V_r^T``
    (Mukherjee and Zhu, 2011). With ``rank = K`` the projection is the
    identity and the readout equals K independent ridge readouts with that
    penalty. Outputs are standardized first, so each weighs equally.

    Args:
        rank: Rank of the shared readout.
        alphas, n_folds, feasibility_cutoff: As for :class:`Readout`.
    """

    def __init__(self, rank: int = 3, **kwargs) -> None:
        super().__init__(**kwargs)
        self.rank = int(rank)

    def _fit_standardized(self, zs: np.ndarray, ys: np.ndarray, alpha: float) -> tuple:
        B, z0, y0 = self._solve(zs, ys, alpha)
        if self.rank >= B.shape[1]:
            return B, z0, y0
        augmented = np.vstack([zs - z0, np.sqrt(alpha) * np.eye(zs.shape[1])]) @ B
        _, _, vt = np.linalg.svd(augmented, full_matrices=False)
        v = vt[: self.rank].T
        return B @ v @ v.T, z0, y0
