"""Residual policy learning (RPL) evaluation of a surrogate on one target.

The surrogate's readout gives a base prediction of the target. A small
residual network, trained a few iterations per episode, corrects the base
prediction; a Lagrange multiplier ``lambda`` rises when the corrected
prediction meets a threshold with small corrections. The area under the
``lambda`` curve (the offloading integral) measures how little residual work
the surrogate leaves.

How the evaluation is set up:

- The residual network of each output reads only that output's base
  prediction, never the stimulus, the surrogate response or the other
  outputs' predictions. Several predictions, or the response, can together
  determine the stimulus, and a residual reading them could rebuild the
  target from information the surrogate's readout does not carry.
- Every task also runs two controls, a zero base and a shuffled base.
- Targets are standardized on the training rows, and the integral is divided
  by that of a perfect base policy, so it lies in [0, 1] and does not depend
  on the scale of the target.
- Tasks whose ground-truth readout R^2 is below a cut-off are flagged as
  infeasible.
- Tasks with several outputs share one reduced-rank readout; each output
  keeps its own residual network.
"""

import math
import warnings
from dataclasses import asdict, dataclass, field, fields

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from . import seeds
from .dataset import ResponseDataset
from .readout import Readout, ReducedRankReadout, r2
from .targets import TargetSpec


class LambdaTracker:
    """Dual-ascent update of the Lagrange multiplier over episodes.

    After each episode, with reward ``P_t`` and mean squared correction
    ``KL_t``::

        KL_ema  <- (1 - beta) KL_ema + beta KL_t       (KL_ema = KL_0 at first)
        lambda* =  max(0, P_t - threshold) / max(KL_ema, kl_floor)
        lambda  <- (1 - alpha) lambda + alpha lambda*

    The floor keeps ``lambda*`` finite and bounded when corrections vanish.

    Args:
        threshold: Reward the policy must exceed.
        kl_ema_beta: Smoothing factor of the correction size.
        lambda_alpha: Step size of the multiplier update.
        kl_floor: Lower bound on the correction size in the update.
    """

    def __init__(
        self,
        threshold: float = 0.0,
        kl_ema_beta: float = 0.05,
        lambda_alpha: float = 0.1,
        kl_floor: float = 1e-2,
    ) -> None:
        self.threshold = float(threshold)
        self.kl_ema_beta = float(kl_ema_beta)
        self.lambda_alpha = float(lambda_alpha)
        self.kl_floor = float(kl_floor)
        self.lambda_t = 0.0
        self.kl_ema: float | None = None
        self.history: list[dict] = []

    def step(self, episode: int, reward: float, kl: float) -> float:
        """Update after one episode and return the new ``lambda``."""
        kl = float(kl)
        if self.kl_ema is None:
            self.kl_ema = kl
        else:
            self.kl_ema = (1.0 - self.kl_ema_beta) * self.kl_ema + self.kl_ema_beta * kl
        target = max(0.0, float(reward) - self.threshold) / max(
            self.kl_ema, self.kl_floor
        )
        self.lambda_t = (
            1.0 - self.lambda_alpha
        ) * self.lambda_t + self.lambda_alpha * target
        self.history.append(
            {
                "episode": int(episode),
                "lambda_t": self.lambda_t,
                "kl": kl,
                "reward": float(reward),
            }
        )
        return self.lambda_t

    @property
    def lambdas(self) -> np.ndarray:
        return np.array([h["lambda_t"] for h in self.history])

    def summary(self) -> dict:
        """Offloading integral, final and largest ``lambda``, and first positive episode."""
        values = self.lambdas
        if len(values) == 0:
            return {
                "integral": 0.0,
                "final_lambda": 0.0,
                "lambda_max": 0.0,
                "episodes_to_positive_lambda": 0,
            }
        episodes = np.array([h["episode"] for h in self.history], dtype=float)
        integral = float(np.trapezoid(values, episodes)) if len(values) > 1 else 0.0
        positive = values > 0.0
        return {
            "integral": integral,
            "final_lambda": float(values[-1]),
            "lambda_max": float(values.max()),
            "episodes_to_positive_lambda": int(np.argmax(positive))
            if positive.any()
            else len(values),
        }


def perfect_integral(
    n_episodes: int,
    reward: float,
    kl_floor: float,
    lambda_alpha: float,
    kl_ema_beta: float,
) -> float:
    """Offloading integral of a perfect base policy: reward ``reward`` and no correction."""
    tracker = LambdaTracker(0.0, kl_ema_beta, lambda_alpha, kl_floor)
    for episode in range(n_episodes):
        tracker.step(episode, reward, 0.0)
    return tracker.summary()["integral"]


class ResidualPolicy:
    """Small perceptron that learns a correction of the base prediction.

    Each episode runs ``iterations_per_episode`` more training iterations,
    continuing from the previous weights. The input is the base prediction
    and the target is the residual ``y - y_base``.

    Args:
        hidden: Hidden layer widths.
        iterations_per_episode: Training iterations per episode.
        seed: Seed of the initial weights and of the batch order.
    """

    def __init__(
        self,
        hidden: tuple[int, ...] = (32,),
        iterations_per_episode: int = 50,
        seed: int = 0,
    ) -> None:
        self._model = MLPRegressor(
            hidden_layer_sizes=tuple(hidden),
            max_iter=int(iterations_per_episode),
            warm_start=True,
            random_state=int(seed),
            early_stopping=False,
        )
        self._scaler: StandardScaler | None = None
        self._n_outputs = 1

    def fit_episode(self, base: np.ndarray, residuals: np.ndarray) -> None:
        """Run one episode of training on ``(base, residuals)``."""
        base = np.asarray(base, dtype=float).reshape(len(base), -1)
        residuals = np.asarray(residuals, dtype=float)
        if self._scaler is None:
            self._scaler = StandardScaler().fit(base)
        self._n_outputs = 1 if residuals.ndim == 1 else residuals.shape[1]
        y = residuals.ravel() if self._n_outputs == 1 else residuals
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self._model.fit(self._scaler.transform(base), y)

    def predict(self, base: np.ndarray) -> np.ndarray:
        """Correction for each row, shape ``(N, K)``; zeros before any training."""
        base = np.asarray(base, dtype=float).reshape(len(base), -1)
        if self._scaler is None:
            return np.zeros((len(base), self._n_outputs))
        return self._model.predict(self._scaler.transform(base)).reshape(len(base), -1)

    def kl_cost(self, base: np.ndarray) -> float:
        """Mean squared correction over ``base``."""
        return float(np.mean(self.predict(base) ** 2))


@dataclass
class RPLRecord:
    """Result of one RPL task: one target, one surrogate, one response variant.

    List-valued fields have one entry per target output. The base R^2 of the
    RPL loop is the surrogate readout's R^2, ``r2_sur``.
    """

    dataset: str
    surrogate: str
    variant: str
    level: str
    family: str
    target: str
    outputs: list[str]
    r2_gt: list[float]
    r2_sur: list[float]
    retention: list[float]
    feasible: bool
    feasible_outputs: list[bool]
    alpha_gt: float
    alpha_sur: float
    threshold: list[float]
    r2_final: list[float]
    integral_raw: float
    integral_norm: float
    episodes_to_positive_lambda: int
    final_lambda: float
    lambda_max: float
    control_zero_integral_norm: float
    control_zero_r2_final: list[float]
    control_shuffled_integral_norm: float
    control_shuffled_r2_final: list[float]
    n_episodes: int
    seed: int
    lambda_history: list[float] = field(default_factory=list)
    reward_history: list[float] = field(default_factory=list)

    @property
    def key(self) -> tuple[str, str, str, str, str]:
        return (self.dataset, self.surrogate, self.variant, self.family, self.target)

    @property
    def r2_base(self) -> list[float]:
        return self.r2_sur

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RPLRecord":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def _floats(a) -> list[float]:
    return [float(v) for v in np.ravel(a)]


class RPLEvaluator:
    """Runs the readouts and the RPL loop, with both controls, for one target.

    Args:
        residual_hidden: Hidden widths of the residual network.
        n_episodes: Number of episodes.
        iterations_per_episode: Residual training iterations per episode.
        threshold_fraction: Threshold as a fraction of the ground-truth R^2.
        lambda_alpha: Step size of the multiplier update.
        kl_ema_beta: Smoothing of the correction size.
        kl_floor: Lower bound on the correction size (standardized units).
        feasibility_cutoff: Minimum ground-truth R^2 of a feasible target.
        alphas: Ridge penalties the readouts choose from.
        n_folds: Block folds for choosing the readout penalty.
    """

    def __init__(
        self,
        residual_hidden: tuple[int, ...] = (32,),
        n_episodes: int = 30,
        iterations_per_episode: int = 50,
        threshold_fraction: float = 0.85,
        lambda_alpha: float = 0.1,
        kl_ema_beta: float = 0.05,
        kl_floor: float = 1e-2,
        feasibility_cutoff: float = 0.1,
        alphas: tuple[float, ...] | None = None,
        n_folds: int = 3,
    ) -> None:
        self.residual_hidden = tuple(residual_hidden)
        self.n_episodes = int(n_episodes)
        self.iterations_per_episode = int(iterations_per_episode)
        self.threshold_fraction = float(threshold_fraction)
        self.lambda_alpha = float(lambda_alpha)
        self.kl_ema_beta = float(kl_ema_beta)
        self.kl_floor = float(kl_floor)
        self.feasibility_cutoff = float(feasibility_cutoff)
        self.readout_kwargs = {
            "n_folds": int(n_folds),
            "feasibility_cutoff": feasibility_cutoff,
        }
        if alphas is not None:
            self.readout_kwargs["alphas"] = tuple(alphas)

    def readout_for(self, spec: TargetSpec) -> Readout:
        """The readout of ``spec``: shared reduced-rank for several outputs."""
        if spec.n_outputs > 1:
            return ReducedRankReadout(
                rank=int(spec.param("rank")), **self.readout_kwargs
            )
        return Readout(**self.readout_kwargs)

    def _episodes(
        self,
        ys: np.ndarray,
        base: np.ndarray,
        thresholds: np.ndarray,
        train: np.ndarray,
        test: np.ndarray,
        seed: int,
    ) -> dict:
        n_outputs = ys.shape[1]
        policies = [
            ResidualPolicy(
                self.residual_hidden,
                self.iterations_per_episode,
                seeds.int_seed(seed, k),
            )
            for k in range(n_outputs)
        ]
        tracker = LambdaTracker(0.0, self.kl_ema_beta, self.lambda_alpha, self.kl_floor)
        residuals = ys[train] - base[train]
        combined = base[test]
        correction = np.zeros_like(combined)
        for episode in range(self.n_episodes):
            for k, policy in enumerate(policies):
                policy.fit_episode(base[train, k : k + 1], residuals[:, k])
                correction[:, k] = policy.predict(base[test, k : k + 1])[:, 0]
            combined = base[test] + correction
            reward = float(np.min(r2(ys[test], combined) - thresholds))
            tracker.step(episode, reward, float(np.mean(correction**2)))
        summary = tracker.summary()
        perfect = perfect_integral(
            self.n_episodes,
            float(np.min(1.0 - thresholds)),
            self.kl_floor,
            self.lambda_alpha,
            self.kl_ema_beta,
        )
        norm = summary["integral"] / perfect if perfect > 0.0 else math.nan
        if not math.isnan(norm):
            assert -1e-12 <= norm <= 1.0 + 1e-9, norm
            norm = min(max(norm, 0.0), 1.0)
        return {
            **summary,
            "integral_norm": norm,
            "r2_final": r2(ys[test], combined),
            "lambda_history": _floats(tracker.lambdas),
            "reward_history": [h["reward"] for h in tracker.history],
        }

    def run(
        self,
        spec: TargetSpec,
        dataset: ResponseDataset,
        z_sur: np.ndarray,
        *,
        surrogate: str = "",
        variant: str = "",
        seed: int = 0,
    ) -> RPLRecord:
        """Evaluate one surrogate's responses ``z_sur`` (all rows) on target ``spec``.

        Args:
            spec: Target.
            dataset: Stimuli, blocks, split and ground-truth responses.
            z_sur: Surrogate responses for every row of the dataset.
            surrogate: Name stored in the record.
            variant: Response variant stored in the record.
            seed: Dataset seed; the residual and shuffle seeds derive from it
                and the target, so they do not depend on run order.
        """
        train, test = dataset.train_rows, dataset.test_rows
        y = spec.values(dataset.X)
        y = y[:, None] if y.ndim == 1 else y
        mean, sd = y[train].mean(axis=0), y[train].std(axis=0)
        ys = (y - mean) / np.where(sd > 0.0, sd, 1.0)

        result = self.readout_for(spec).fit_pair(
            dataset.z_gt, z_sur, ys, dataset.block, train, test
        )
        thresholds = self.threshold_fraction * np.maximum(result.r2_gt, 0.0)
        code = seeds.name_code(spec.level)
        target_code = seeds.name_code(spec.name)
        residual_seed = seeds.int_seed(seed, seeds.RESIDUAL, code, target_code)

        base = result.y_sur
        main = self._episodes(ys, base, thresholds, train, test, residual_seed)
        zero = self._episodes(
            ys, np.zeros_like(base), thresholds, train, test, residual_seed
        )
        rng = seeds.stream(seed, seeds.CONTROL, code, target_code)
        shuffled = base.copy()
        shuffled[train] = base[rng.permutation(train)]
        shuffled[test] = base[rng.permutation(test)]
        shuf = self._episodes(ys, shuffled, thresholds, train, test, residual_seed)

        return RPLRecord(
            dataset=dataset.dataset_id,
            surrogate=surrogate,
            variant=variant,
            level=spec.level,
            family=spec.family,
            target=spec.name,
            outputs=list(spec.output_names()),
            r2_gt=_floats(result.r2_gt),
            r2_sur=_floats(result.r2_sur),
            retention=_floats(result.retention),
            feasible=bool(np.all(result.feasible)),
            feasible_outputs=[bool(v) for v in result.feasible],
            alpha_gt=float(result.alpha_gt),
            alpha_sur=float(result.alpha_sur),
            threshold=_floats(thresholds),
            r2_final=_floats(main["r2_final"]),
            integral_raw=float(main["integral"]),
            integral_norm=float(main["integral_norm"]),
            episodes_to_positive_lambda=int(main["episodes_to_positive_lambda"]),
            final_lambda=float(main["final_lambda"]),
            lambda_max=float(main["lambda_max"]),
            control_zero_integral_norm=float(zero["integral_norm"]),
            control_zero_r2_final=_floats(zero["r2_final"]),
            control_shuffled_integral_norm=float(shuf["integral_norm"]),
            control_shuffled_r2_final=_floats(shuf["r2_final"]),
            n_episodes=self.n_episodes,
            seed=int(seed),
            lambda_history=main["lambda_history"],
            reward_history=main["reward_history"],
        )
