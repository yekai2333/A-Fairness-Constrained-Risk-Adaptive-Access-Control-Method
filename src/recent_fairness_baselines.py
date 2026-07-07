"""Recent in-processing fairness baselines adapted to the risk pipeline.

The implementations preserve the mechanisms of the corresponding papers:
fairness-aware AdaBoost reweighting (FAB), fairness gain in tree splitting
(Fair-C4.5), and decision-tree proxy rule generation followed by an LP with
disparate-mistreatment-per-class constraints (RUG-DMC).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit
from scipy.sparse import lil_matrix
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier


def _as_arrays(x, y, groups):
    return (
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=int),
        np.asarray(groups).astype(str),
    )


def _balanced_subsample(y, groups, maximum, seed):
    if len(y) <= maximum:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    strata = np.char.add(np.char.add(groups.astype(str), "|"), y.astype(str))
    selected = []
    for stratum in np.unique(strata):
        indices = np.flatnonzero(strata == stratum)
        quota = max(1, int(round(maximum * len(indices) / len(y))))
        selected.extend(rng.choice(indices, min(quota, len(indices)), replace=False))
    if len(selected) > maximum:
        selected = rng.choice(selected, maximum, replace=False)
    return np.sort(np.asarray(selected, dtype=int))


def equalized_odds_gap(y, prediction, groups):
    """Maximum pairwise FPR/FNR gap, ignoring unsupported rates."""
    rates = []
    for group in np.unique(groups):
        mask = groups == group
        positives = mask & (y == 1)
        negatives = mask & (y == 0)
        fnr = np.mean(prediction[positives] == 0) if positives.any() else np.nan
        fpr = np.mean(prediction[negatives] == 1) if negatives.any() else np.nan
        rates.append((fnr, fpr))
    rates = np.asarray(rates, dtype=float)
    gaps = []
    for column in range(2):
        values = rates[:, column]
        values = values[np.isfinite(values)]
        gaps.append(float(values.max() - values.min()) if len(values) > 1 else 0.0)
    return max(gaps)


class FairAdaBoostClassifier:
    """FAB-style AdaBoost with group FPR/FNR-aware reweighting."""

    def __init__(self, n_estimators=60, fairness_weight=0.5, max_depth=2, seed=42):
        self.n_estimators = n_estimators
        self.fairness_weight = fairness_weight
        self.max_depth = max_depth
        self.seed = seed

    def fit(self, x, y, groups):
        x, y, groups = _as_arrays(x, y, groups)
        signed_y = 2 * y - 1
        weights = np.full(len(y), 1.0 / len(y))
        self.estimators_ = []
        self.estimator_weights_ = []
        for iteration in range(self.n_estimators):
            stump = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=max(10, len(y) // 2000),
                random_state=self.seed + iteration,
            )
            stump.fit(x, y, sample_weight=weights)
            prediction = stump.predict(x).astype(int)
            signed_prediction = 2 * prediction - 1
            error = float(np.sum(weights[prediction != y]))
            if error >= 0.5:
                break
            alpha = 0.5 * np.log((1.0 - max(error, 1e-12)) / max(error, 1e-12))
            self.estimators_.append(stump)
            self.estimator_weights_.append(alpha)

            fairness_pressure = np.zeros(len(y), dtype=float)
            for label in (0, 1):
                group_errors = {}
                for group in np.unique(groups):
                    mask = (groups == group) & (y == label)
                    if mask.any():
                        group_errors[group] = np.average(
                            prediction[mask] != y[mask], weights=weights[mask]
                        )
                target = np.mean(list(group_errors.values())) if group_errors else 0.0
                for group, rate in group_errors.items():
                    mask = (groups == group) & (y == label)
                    fairness_pressure[mask & (prediction != y)] = rate - target

            weights *= np.exp(-alpha * signed_y * signed_prediction)
            weights *= np.exp(self.fairness_weight * fairness_pressure)
            weights /= weights.sum()
        return self

    def decision_function(self, x):
        x = np.asarray(x, dtype=float)
        if not self.estimators_:
            return np.zeros(len(x))
        score = sum(
            alpha * (2 * estimator.predict(x) - 1)
            for estimator, alpha in zip(self.estimators_, self.estimator_weights_)
        )
        return score / max(np.sum(np.abs(self.estimator_weights_)), 1e-12)

    def predict_proba(self, x):
        probability = expit(2.0 * self.decision_function(x))
        return np.column_stack([1.0 - probability, probability])


def _entropy(labels):
    if len(labels) == 0:
        return 0.0
    probabilities = np.bincount(labels, minlength=2) / len(labels)
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


@dataclass
class _FairTreeNode:
    probability: float
    feature: int = -1
    threshold: float = np.nan
    left: object = None
    right: object = None


class FairC45Classifier:
    """Fair-C4.5 adaptation using information and multiple fairness gains."""

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=100,
        fairness_weight=0.5,
        n_thresholds=12,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.fairness_weight = fairness_weight
        self.n_thresholds = n_thresholds

    @staticmethod
    def _fairness_cost(y, prediction, groups):
        positive_rates = []
        accuracies = []
        for group in np.unique(groups):
            mask = groups == group
            positive_rates.append(np.mean(prediction[mask] == 1))
            accuracies.append(np.mean(prediction[mask] == y[mask]))
        parity_gap = max(positive_rates) - min(positive_rates)
        accuracy_gap = max(accuracies) - min(accuracies)
        return 0.5 * (parity_gap + accuracy_gap)

    def fit(self, x, y, groups):
        x, y, groups = _as_arrays(x, y, groups)

        def grow(indices, depth):
            labels = y[indices]
            node = _FairTreeNode(probability=(labels.sum() + 1.0) / (len(labels) + 2.0))
            if depth >= self.max_depth or len(np.unique(labels)) == 1:
                return node
            parent_entropy = _entropy(labels)
            parent_prediction = np.full(len(indices), int(node.probability >= 0.5))
            parent_fairness = self._fairness_cost(
                labels, parent_prediction, groups[indices]
            )
            best = None
            for feature in range(x.shape[1]):
                values = x[indices, feature]
                thresholds = np.unique(
                    np.quantile(values, np.linspace(0.08, 0.92, self.n_thresholds))
                )
                for threshold in thresholds:
                    left_mask = values <= threshold
                    right_mask = ~left_mask
                    if (
                        left_mask.sum() < self.min_samples_leaf
                        or right_mask.sum() < self.min_samples_leaf
                    ):
                        continue
                    left_y, right_y = labels[left_mask], labels[right_mask]
                    information_gain = parent_entropy - (
                        len(left_y) * _entropy(left_y)
                        + len(right_y) * _entropy(right_y)
                    ) / len(labels)
                    split_prediction = np.empty(len(labels), dtype=int)
                    split_prediction[left_mask] = int(np.mean(left_y) >= 0.5)
                    split_prediction[right_mask] = int(np.mean(right_y) >= 0.5)
                    fairness_gain = parent_fairness - self._fairness_cost(
                        labels, split_prediction, groups[indices]
                    )
                    score = information_gain + self.fairness_weight * fairness_gain
                    if best is None or score > best[0]:
                        best = (score, feature, float(threshold), left_mask, right_mask)
            if best is None or best[0] <= 1e-10:
                return node
            _, node.feature, node.threshold, left_mask, right_mask = best
            node.left = grow(indices[left_mask], depth + 1)
            node.right = grow(indices[right_mask], depth + 1)
            return node

        self.root_ = grow(np.arange(len(y)), 0)
        return self

    def predict_proba(self, x):
        x = np.asarray(x, dtype=float)
        probabilities = np.empty(len(x), dtype=float)
        for row_index, row in enumerate(x):
            node = self.root_
            while node.feature >= 0:
                node = node.left if row[node.feature] <= node.threshold else node.right
            probabilities[row_index] = node.probability
        return np.column_stack([1.0 - probabilities, probabilities])


class RUGDMCClassifier:
    """RUG adaptation: proxy tree rules and LP DMC fairness constraints."""

    def __init__(
        self,
        max_rules=80,
        max_depth=4,
        penalty=0.02,
        epsilon=0.05,
        maximum_samples=12000,
        seed=42,
    ):
        self.max_rules = max_rules
        self.max_depth = max_depth
        self.penalty = penalty
        self.epsilon = epsilon
        self.maximum_samples = maximum_samples
        self.seed = seed

    @staticmethod
    def _leaf_rules(tree, x):
        leaves = tree.apply(x)
        rules = []
        for leaf in np.unique(leaves):
            covered = leaves == leaf
            rules.append(covered.astype(float))
        return rules

    def fit(self, x, y, groups):
        x, y, groups = _as_arrays(x, y, groups)
        selected = _balanced_subsample(y, groups, self.maximum_samples, self.seed)
        x_fit, y_fit, groups_fit = x[selected], y[selected], groups[selected]
        generated = []
        rng = np.random.default_rng(self.seed)
        sample_weight = np.ones(len(y_fit))
        for iteration in range(6):
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=max(20, len(y_fit) // 500),
                class_weight="balanced",
                random_state=self.seed + iteration,
                max_features=None if iteration == 0 else "sqrt",
            )
            tree.fit(x_fit, y_fit, sample_weight=sample_weight)
            leaf_ids = tree.apply(x_fit)
            for leaf in np.unique(leaf_ids):
                covered = leaf_ids == leaf
                label = 1 if np.mean(y_fit[covered]) >= 0.5 else -1
                generated.append((tree, leaf, label))
            errors = tree.predict(x_fit) != y_fit
            sample_weight *= np.where(errors, 1.6, 0.9)
            sample_weight *= rng.uniform(0.98, 1.02, len(sample_weight))
            sample_weight /= sample_weight.mean()
        self.rules_ = generated[: self.max_rules]
        rule_matrix = np.column_stack(
            [
                label * (tree.apply(x_fit) == leaf)
                for tree, leaf, label in self.rules_
            ]
        ).astype(float)
        # Constant positive and negative rules guarantee feasible margins.
        rule_matrix = np.column_stack(
            [rule_matrix, np.ones(len(y_fit)), -np.ones(len(y_fit))]
        )
        signed_y = 2 * y_fit - 1
        n, r = rule_matrix.shape
        # Variables are nonnegative rule weights followed by nonnegative slacks.
        c = np.r_[np.full(r, self.penalty), np.full(n, 1.0 / n)]
        fairness_rows = []
        fairness_bounds = []
        for label in (0, 1):
            group_indices = {
                group: np.flatnonzero((y_fit == label) & (groups_fit == group))
                for group in np.unique(groups_fit)
            }
            group_indices = {g: idx for g, idx in group_indices.items() if len(idx)}
            names = list(group_indices)
            for first_index, first in enumerate(names):
                for second in names[first_index + 1:]:
                    fairness_rows.append(
                        (
                            group_indices[first],
                            group_indices[second],
                        )
                    )
                    fairness_bounds.extend([self.epsilon, self.epsilon])
        a_ub = lil_matrix((n + 2 * len(fairness_rows), r + n), dtype=float)
        a_ub[:n, :r] = -signed_y[:, None] * rule_matrix
        a_ub[np.arange(n), r + np.arange(n)] = -1.0
        row_index = n
        for first, second in fairness_rows:
            a_ub[row_index, r + first] = 1.0 / len(first)
            a_ub[row_index, r + second] = -1.0 / len(second)
            a_ub[row_index + 1] = -a_ub[row_index]
            row_index += 2
        b_ub = np.r_[np.full(n, -1.0), fairness_bounds]
        result = linprog(
            c,
            A_ub=a_ub.tocsr(),
            b_ub=b_ub,
            bounds=(0, None),
            method="highs",
            options={"time_limit": 120.0},
        )
        if not result.success:
            raise RuntimeError(f"RUG-DMC linear program failed: {result.message}")
        self.rule_weights_ = result.x[:r]
        return self

    def decision_function(self, x):
        x = np.asarray(x, dtype=float)
        matrix = np.column_stack(
            [
                label * (tree.apply(x) == leaf)
                for tree, leaf, label in self.rules_
            ]
        ).astype(float)
        matrix = np.column_stack([matrix, np.ones(len(x)), -np.ones(len(x))])
        return matrix @ self.rule_weights_

    def predict_proba(self, x):
        scores = self.decision_function(x)
        scale = max(np.std(scores), 1e-6)
        probability = expit(scores / scale)
        return np.column_stack([1.0 - probability, probability])


def select_recent_fair_model(
    constructors,
    train_x,
    train_y,
    train_groups,
    validation_x,
    validation_y,
    validation_groups,
):
    """Select a paper hyperparameter on validation using F1/EO utility."""
    best = None
    records = []
    for name, constructor in constructors:
        model = constructor()
        model.fit(train_x, train_y, train_groups)
        probabilities = model.predict_proba(validation_x)[:, 1]
        prediction = probabilities >= 0.5
        f1 = f1_score(validation_y, prediction, zero_division=0)
        eod = equalized_odds_gap(
            np.asarray(validation_y), prediction, np.asarray(validation_groups)
        )
        objective = f1 - 0.5 * eod
        records.append(
            {"candidate": name, "binary_f1": f1, "eod": eod, "objective": objective}
        )
        if best is None or objective > best[0]:
            best = (objective, name, model)
    return best[2], best[1], records
