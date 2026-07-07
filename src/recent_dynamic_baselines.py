"""Transparent adaptations of recent dynamic access-control baselines.

The source papers target different environments. These implementations preserve
their main decision ideas while mapping them onto this project's seven normalized
risk indicators. See ``src/RECENT_DYNAMIC_BASELINES.md`` for the reproduction
boundary.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import BaselinePrediction
from src.config import load_config
from src.data_generator import INDICATOR_COLUMNS
from src.models import access_decisions, classify_risk_scores


RBACE_NAME = "RBACE-IoT-style (2025)"
SCRBAC_NAME = "SC-RBAC adapted (2023)"
DRTBAC_NAME = "DR-TBAC adapted (2025)"
IFTAC_NAME = "IFT-AC adapted (2024)"


@dataclass(frozen=True)
class FittedRecentBaseline:
    method: str
    thresholds: dict
    settings: dict
    cluster_centers: np.ndarray = None
    initial_states: dict = None
    policy_model: object = None


def _chronological_positions(df):
    ordering = pd.DataFrame(
        {
            "position": np.arange(len(df)),
            "user_id": df["user_id"].astype(str).to_numpy(),
            "timestamp": pd.to_datetime(df["timestamp"], errors="coerce").to_numpy(),
        }
    )
    return ordering.sort_values(["user_id", "timestamp", "position"])["position"].to_numpy()


def _quantile_thresholds(risk_scores, labels):
    labels = pd.Series(labels)
    low_ratio = float(labels.eq("low").mean())
    high_ratio = float(labels.eq("high").mean())
    medium = float(np.quantile(risk_scores, low_ratio))
    high = float(np.quantile(risk_scores, 1.0 - high_ratio))
    if medium >= high:
        high = min(1.0, medium + 1e-6)
    return {"medium": medium, "high": high}


def _prediction(risk_scores, thresholds):
    risk_score = pd.Series(risk_scores, name="risk_score")
    risk_level = classify_risk_scores(risk_score, thresholds=thresholds)
    return BaselinePrediction(risk_score, risk_level, access_decisions(risk_level))


def _mean_risk(df):
    return df[INDICATOR_COLUMNS].mean(axis=1).clip(0.0, 1.0).to_numpy()


def _predict_rbace_scores(df, settings):
    instantaneous_risk = _mean_risk(df)
    risk_scores = np.zeros(len(df), dtype=float)
    trust_by_user = {}
    threshold = settings["trust_threshold"]

    for position in _chronological_positions(df):
        user_id = str(df.iloc[position]["user_id"])
        previous_trust = trust_by_user.get(user_id, settings["initial_trust"])
        current_trust = 1.0 - instantaneous_risk[position]
        if current_trust < threshold:
            current_weight = settings["malicious_current_weight"]
        elif previous_trust < threshold:
            current_weight = settings["historical_penalty_current_weight"]
        else:
            current_weight = settings["normal_current_weight"]
        final_trust = (1.0 - current_weight) * previous_trust + current_weight * current_trust
        final_trust = float(np.clip(final_trust, 0.0, 1.0))
        trust_by_user[user_id] = final_trust
        risk_scores[position] = 1.0 - final_trust
    return risk_scores


def _entropy(matrix):
    matrix = np.asarray(matrix, dtype=float)
    probabilities = matrix + 1e-8
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    return -(probabilities * np.log(probabilities)).sum(axis=1) / np.log(matrix.shape[1])


def _assign_clusters(matrix, centers):
    distances = ((matrix[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def _fit_scrbac_centers(train_df, settings, random_seed):
    user_profiles = train_df.groupby("user_id")[INDICATOR_COLUMNS].mean()
    maximum_profiles = int(settings.get("maximum_spectral_profiles", 2000))
    if len(user_profiles) > maximum_profiles:
        user_profiles = user_profiles.sample(
            maximum_profiles,
            random_state=random_seed,
        )
    clusterer = SpectralClustering(
        n_clusters=settings["n_clusters"],
        affinity="rbf",
        assign_labels="kmeans",
        random_state=random_seed,
    )
    cluster_labels = clusterer.fit_predict(user_profiles)
    centers = []
    for cluster_index in range(settings["n_clusters"]):
        centers.append(user_profiles.iloc[cluster_labels == cluster_index].mean().to_numpy())
    return np.asarray(centers)


def _intuitionistic_components(df, settings):
    reliability = 1.0 - _mean_risk(df)
    yager_power = float(settings["yager_power"])
    unreliability = np.power(
        np.maximum(1.0 - np.power(reliability, yager_power), 0.0),
        1.0 / yager_power,
    )
    uncertainty = np.maximum(1.0 - reliability - unreliability, 0.0)
    return np.column_stack([reliability, unreliability, uncertainty])


def _symmetric_relative_entropy(left, right):
    epsilon = 1e-10
    left = np.clip(np.asarray(left, dtype=float), epsilon, 1.0)
    right = np.clip(np.asarray(right, dtype=float), epsilon, 1.0)
    midpoint = (left + right) / 2.0
    return np.sum(
        left * np.log(left / midpoint) + right * np.log(right / midpoint),
        axis=-1,
    )


def _fit_ift_centers(train_df, settings, random_seed):
    components = _intuitionistic_components(train_df, settings)
    profile_frame = pd.DataFrame(
        components,
        index=train_df.index,
        columns=["reliability", "unreliability", "uncertainty"],
    )
    profile_frame["user_id"] = train_df["user_id"].astype(str).to_numpy()
    profiles = profile_frame.groupby("user_id").mean()
    maximum_profiles = int(settings.get("maximum_cluster_profiles", 2000))
    if len(profiles) > maximum_profiles:
        profiles = profiles.sample(maximum_profiles, random_state=random_seed)
    matrix = profiles.to_numpy(dtype=float)
    cluster_count = min(int(settings["n_trust_levels"]), len(matrix))
    if cluster_count <= 1:
        return np.asarray([matrix.mean(axis=0)])
    distance = _symmetric_relative_entropy(
        matrix[:, None, :],
        matrix[None, :, :],
    )
    try:
        clusterer = AgglomerativeClustering(
            n_clusters=cluster_count,
            metric="precomputed",
            linkage="average",
        )
    except TypeError:
        clusterer = AgglomerativeClustering(
            n_clusters=cluster_count,
            affinity="precomputed",
            linkage="average",
        )
    labels = clusterer.fit_predict(distance)
    return np.asarray(
        [matrix[labels == index].mean(axis=0) for index in range(cluster_count)]
    )


def _ift_sequence(df, settings, centers, initial_states=None):
    components = _intuitionistic_components(df, settings)
    scores = np.zeros(len(df), dtype=float)
    states = dict(initial_states or {})
    users = df["user_id"].astype(str).to_numpy()
    recent_weight = float(settings["recent_weight"])
    direct_weight = float(settings["direct_risk_weight"])

    center_scores = centers[:, 0] - centers[:, 1]
    safest_to_riskiest = np.argsort(center_scores)[::-1]
    rank = np.empty(len(centers), dtype=float)
    rank[safest_to_riskiest] = np.linspace(0.0, 1.0, len(centers))

    for position in _chronological_positions(df):
        user_id = users[position]
        previous = states.get(user_id, components[position])
        aggregate = (
            recent_weight * components[position]
            + (1.0 - recent_weight) * np.asarray(previous)
        )
        aggregate = np.clip(aggregate, 0.0, 1.0)
        distances = _symmetric_relative_entropy(centers, aggregate)
        cluster_risk = rank[int(np.argmin(distances))]
        direct_risk = (1.0 - (aggregate[0] - aggregate[1])) / 2.0
        scores[position] = (
            direct_weight * direct_risk
            + (1.0 - direct_weight) * cluster_risk
        )
        states[user_id] = aggregate
    return np.clip(scores, 0.0, 1.0), states


def _predict_scrbac_scores(df, centers, settings):
    matrix = df[INDICATOR_COLUMNS].to_numpy(dtype=float)
    clusters = _assign_clusters(matrix, centers)
    cluster_entropy = _entropy(centers)
    entropy_excess = np.maximum(_entropy(matrix) - cluster_entropy[clusters], 0.0)
    cluster_risk = centers.mean(axis=1)[clusters]
    risk_scores = (
        settings["indicator_risk_weight"] * matrix.mean(axis=1)
        + settings["entropy_excess_weight"] * entropy_excess
        + settings["cluster_risk_weight"] * cluster_risk
    )
    return np.clip(risk_scores, 0.0, 1.0)


def _drtbac_state_vectors(df, settings, initial_states=None):
    """Build the five-dimensional DR-TBAC state from common risk indicators."""
    instantaneous_risk = _mean_risk(df)
    states = np.zeros((len(df), 5), dtype=float)
    trust_by_user = dict(initial_states or {})
    historical_weight = float(settings["historical_trust_weight"])
    users = df["user_id"].astype(str).to_numpy()
    matrix = df[INDICATOR_COLUMNS].to_numpy(dtype=float)
    role_index = INDICATOR_COLUMNS.index("role_privilege_level")
    history_index = INDICATOR_COLUMNS.index("risk_history_decay")
    compliance_index = INDICATOR_COLUMNS.index("api_call_compliance")
    abnormal_index = INDICATOR_COLUMNS.index("abnormal_request_ratio")

    for position in _chronological_positions(df):
        user_id = users[position]
        previous_trust = trust_by_user.get(
            user_id,
            float(settings["initial_trust"]),
        )
        trust = (
            historical_weight * previous_trust
            + (1.0 - historical_weight) * (1.0 - instantaneous_risk[position])
        )
        trust = float(np.clip(trust, 0.0, 1.0))
        states[position] = [
            trust,
            matrix[position, compliance_index],
            matrix[position, role_index],
            matrix[position, abnormal_index],
            matrix[position, history_index],
        ]
        trust_by_user[user_id] = trust
    return states, trust_by_user


def _fit_drtbac_policy(train_df, settings, random_seed):
    states, trust_states = _drtbac_state_vectors(train_df, settings)
    labels = train_df["true_risk_label"].astype(str).to_numpy()
    maximum_samples = int(settings["maximum_training_samples"])
    if len(states) > maximum_samples:
        rng = np.random.default_rng(random_seed)
        indexes = np.sort(rng.choice(len(states), maximum_samples, replace=False))
        states_for_fit = states[indexes]
        labels_for_fit = labels[indexes]
    else:
        states_for_fit = states
        labels_for_fit = labels

    step = float(settings["threshold_step"])
    action_deltas = np.asarray([-step, 0.0, step], dtype=float)
    default_threshold = float(settings["default_trust_threshold"])
    trust = states_for_fit[:, 0]
    expected_allow = labels_for_fit != "high"
    features = []
    targets = []
    for action_index, delta in enumerate(action_deltas):
        threshold = np.clip(default_threshold + delta, 0.0, 1.0)
        predicted_allow = trust >= threshold
        correct = predicted_allow == expected_allow
        feedback = np.where(
            correct,
            float(settings["positive_feedback"]),
            float(settings["negative_feedback"]),
        )
        reward = (
            float(settings["trust_reward_weight"]) * trust
            + float(settings["feedback_reward_weight"]) * feedback
        )
        action_column = np.full((len(states_for_fit), 1), action_index)
        features.append(np.column_stack([states_for_fit, action_column]))
        targets.append(reward)

    x_train = np.vstack(features)
    y_train = np.concatenate(targets)
    policy = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=tuple(settings["q_hidden_layers"]),
            activation="relu",
            solver="adam",
            learning_rate_init=float(settings["q_learning_rate"]),
            max_iter=int(settings["q_max_iter"]),
            early_stopping=True,
            random_state=random_seed,
        ),
    )
    policy.fit(x_train, y_train)
    return policy, trust_states


def _predict_drtbac_adapted_scores(df, settings, policy, initial_states=None):
    states, _ = _drtbac_state_vectors(df, settings, initial_states)
    users = df["user_id"].astype(str).to_numpy()
    thresholds = {}
    scores = np.zeros(len(df), dtype=float)
    step = float(settings["threshold_step"])
    deltas = np.asarray([-step, 0.0, step], dtype=float)
    default_threshold = float(settings["default_trust_threshold"])
    q_values = np.column_stack(
        [
            policy.predict(
                np.column_stack(
                    [states, np.full(len(states), action_index)]
                )
            )
            for action_index in range(3)
        ]
    )
    actions = np.argmax(q_values, axis=1)

    for position in _chronological_positions(df):
        state = states[position]
        action = int(actions[position])
        user_id = users[position]
        threshold = thresholds.get(user_id, default_threshold)
        threshold = float(np.clip(threshold + deltas[action], 0.0, 1.0))
        thresholds[user_id] = threshold
        trust_risk = 1.0 - state[0]
        policy_risk = np.clip(0.5 + threshold - state[0], 0.0, 1.0)
        scores[position] = (
            float(settings["trust_risk_weight"]) * trust_risk
            + (1.0 - float(settings["trust_risk_weight"])) * policy_risk
        )
    return np.clip(scores, 0.0, 1.0)


def fit_recent_dynamic_baselines(train_df, config=None, selected_methods=None):
    config = config or load_config()
    settings = config["recent_dynamic_baselines"]
    models = {}
    selected = set(selected_methods) if selected_methods is not None else None

    if selected is None or RBACE_NAME in selected:
        rbace_settings = settings["rbace_iot_style"]
        rbace_scores = _predict_rbace_scores(train_df, rbace_settings)
        models[RBACE_NAME] = FittedRecentBaseline(
            method="rbace_iot_style",
            thresholds=_quantile_thresholds(
                rbace_scores,
                train_df["true_risk_label"],
            ),
            settings=rbace_settings,
        )

    if selected is None or SCRBAC_NAME in selected:
        scrbac_settings = settings["scrbac_style"]
        centers = _fit_scrbac_centers(
            train_df,
            scrbac_settings,
            config["random_seed"],
        )
        scrbac_scores = _predict_scrbac_scores(
            train_df,
            centers,
            scrbac_settings,
        )
        models[SCRBAC_NAME] = FittedRecentBaseline(
            method="scrbac_style",
            thresholds=_quantile_thresholds(
                scrbac_scores,
                train_df["true_risk_label"],
            ),
            settings=scrbac_settings,
            cluster_centers=centers,
        )

    if selected is None or DRTBAC_NAME in selected:
        drtbac_settings = settings["drtbac_adapted"]
        drtbac_policy, drtbac_states = _fit_drtbac_policy(
            train_df,
            drtbac_settings,
            config["random_seed"],
        )
        drtbac_scores = _predict_drtbac_adapted_scores(
            train_df,
            drtbac_settings,
            drtbac_policy,
        )
        models[DRTBAC_NAME] = FittedRecentBaseline(
            method="drtbac_adapted",
            thresholds=_quantile_thresholds(
                drtbac_scores,
                train_df["true_risk_label"],
            ),
            settings=drtbac_settings,
            initial_states=drtbac_states,
            policy_model=drtbac_policy,
        )

    if selected is None or IFTAC_NAME in selected:
        ift_settings = settings["ift_access_control"]
        ift_centers = _fit_ift_centers(
            train_df,
            ift_settings,
            config["random_seed"],
        )
        ift_scores, ift_states = _ift_sequence(
            train_df,
            ift_settings,
            ift_centers,
        )
        models[IFTAC_NAME] = FittedRecentBaseline(
            method="ift_access_control",
            thresholds=_quantile_thresholds(
                ift_scores,
                train_df["true_risk_label"],
            ),
            settings=ift_settings,
            cluster_centers=ift_centers,
            initial_states=ift_states,
        )
    return models


def predict_recent_dynamic_baseline(model, test_df):
    if model.method == "rbace_iot_style":
        scores = _predict_rbace_scores(test_df, model.settings)
    elif model.method == "scrbac_style":
        scores = _predict_scrbac_scores(test_df, model.cluster_centers, model.settings)
    elif model.method == "drtbac_adapted":
        scores = _predict_drtbac_adapted_scores(
            test_df,
            model.settings,
            model.policy_model,
            model.initial_states,
        )
    elif model.method == "ift_access_control":
        scores, _ = _ift_sequence(
            test_df,
            model.settings,
            model.cluster_centers,
            model.initial_states,
        )
    else:
        raise ValueError(f"Unsupported recent baseline: {model.method}")
    risk_score = pd.Series(scores, index=test_df.index, name="risk_score")
    risk_level = classify_risk_scores(risk_score, thresholds=model.thresholds)
    return BaselinePrediction(risk_score, risk_level, access_decisions(risk_level))
