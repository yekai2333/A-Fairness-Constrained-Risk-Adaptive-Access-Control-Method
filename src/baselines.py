from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data_generator import INDICATOR_COLUMNS
from src.models import (
    access_decisions,
    classify_risk_scores,
    fit_topsis_model,
    predict_topsis_model,
)


@dataclass(frozen=True)
class BaselinePrediction:
    risk_score: pd.Series
    risk_level: pd.Series
    access_decision: pd.Series
    class_probabilities: pd.DataFrame = None


@dataclass(frozen=True)
class FittedOursSupervisedCalibration:
    ours_model: object
    calibrator: object
    feature_columns: tuple


def traditional_riskbac(df, config=None):
    config = config or load_config()
    configured_weights = config["baseline_comparison"]["traditional_riskbac_weights"]
    weights = pd.Series(configured_weights).reindex(INDICATOR_COLUMNS)
    weights = weights / weights.sum()
    risk_score = (df[INDICATOR_COLUMNS] * weights).sum(axis=1)
    risk_score.name = "risk_score"
    risk_level = classify_risk_scores(risk_score, config)
    return BaselinePrediction(risk_score, risk_level, access_decisions(risk_level))


def fit_ml_baselines(train_df, config=None):
    config = config or load_config()
    random_seed = config["random_seed"]
    rf_config = config["baseline_comparison"]["random_forest"]
    x_train = train_df[INDICATOR_COLUMNS]
    y_train = train_df["true_risk_label"]

    logistic_regression = LogisticRegression(
        max_iter=1000,
        random_state=random_seed,
        class_weight="balanced",
    )
    random_forest = RandomForestClassifier(
        n_estimators=rf_config["n_estimators"],
        max_depth=rf_config["max_depth"],
        random_state=random_seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    logistic_regression.fit(x_train, y_train)
    random_forest.fit(x_train, y_train)
    return {
        "Logistic Regression": logistic_regression,
        "Random Forest": random_forest,
    }


def predict_ml_baseline(model, test_df):
    x_test = test_df[INDICATOR_COLUMNS]
    labels = pd.Series(model.predict(x_test), index=test_df.index, name="predicted_risk_label")
    probabilities = model.predict_proba(x_test)
    high_risk_index = list(model.classes_).index("high")
    high_risk_score = pd.Series(probabilities[:, high_risk_index], index=test_df.index)
    decisions = access_decisions(labels)
    class_probabilities = pd.DataFrame(
        probabilities,
        index=test_df.index,
        columns=model.classes_,
    )
    return BaselinePrediction(high_risk_score, labels, decisions, class_probabilities)


def _ours_calibration_features(df, ours_prediction):
    features = df[INDICATOR_COLUMNS].copy()
    features["ours_risk_score"] = ours_prediction.risk_score
    return features


def fit_ours_supervised_calibration(
    train_df,
    config=None,
    model_specification=None,
):
    """Fit Ours plus a train-only supervised calibration layer.

    The IT2FS-CRITIC-TOPSIS score remains part of the feature space, while the
    calibration layer learns class boundaries from the training labels.
    """
    config = config or load_config()
    ours_config = config["baseline_comparison"]["ours"]
    thresholds = {
        "medium": ours_config["medium_threshold"],
        "high": ours_config["high_threshold"],
    }
    ours_model = fit_ours_model(
        train_df,
        config,
        model_specification=model_specification,
    )
    ours_prediction = predict_rule_based_model(ours_model, train_df, config, thresholds)
    features = _ours_calibration_features(train_df, ours_prediction)
    calibration_settings = config.get("supervised_calibration", {})
    calibration_type = calibration_settings.get("type", "logistic_regression")
    if calibration_type == "logistic_regression":
        calibrator = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=config["random_seed"],
                class_weight="balanced",
            ),
        )
    elif calibration_type == "hist_gradient_boosting":
        calibrator = make_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=float(calibration_settings.get("learning_rate", 0.08)),
                max_iter=int(calibration_settings.get("max_iter", 200)),
                max_leaf_nodes=int(
                    calibration_settings.get("max_leaf_nodes", 31)
                ),
                l2_regularization=float(
                    calibration_settings.get("l2_regularization", 0.1)
                ),
                class_weight="balanced",
                random_state=config["random_seed"],
            )
        )
    else:
        raise ValueError(
            f"Unsupported supervised calibration type: {calibration_type}"
        )
    calibrator.fit(features, train_df["true_risk_label"])
    return FittedOursSupervisedCalibration(
        ours_model=ours_model,
        calibrator=calibrator,
        feature_columns=tuple(features.columns),
    )


def predict_ours_supervised_calibration(model, test_df, config=None):
    config = config or load_config()
    ours_config = config["baseline_comparison"]["ours"]
    thresholds = {
        "medium": ours_config["medium_threshold"],
        "high": ours_config["high_threshold"],
    }
    ours_prediction = predict_rule_based_model(model.ours_model, test_df, config, thresholds)
    features = _ours_calibration_features(test_df, ours_prediction)
    labels = pd.Series(
        model.calibrator.predict(features),
        index=test_df.index,
        name="predicted_risk_label",
    )
    probabilities = model.calibrator.predict_proba(features)
    classes = list(model.calibrator[-1].classes_)
    high_risk_index = classes.index("high")
    high_risk_score = pd.Series(probabilities[:, high_risk_index], index=test_df.index)
    class_probabilities = pd.DataFrame(
        probabilities,
        index=test_df.index,
        columns=classes,
    )
    return BaselinePrediction(
        high_risk_score,
        labels,
        access_decisions(labels),
        class_probabilities,
    )


def fit_rule_based_models(train_df, config=None):
    config = config or load_config()
    specifications = {
        "Equal-weight TOPSIS": {
            "fuzzy_mode": "none",
            "use_critic": False,
            "use_time_decay": False,
        },
        "T1FS-TOPSIS": {
            "fuzzy_mode": "t1fs",
            "use_critic": False,
            "use_time_decay": False,
        },
        "CRITIC-TOPSIS without time decay": {
            "fuzzy_mode": "none",
            "use_critic": True,
            "use_time_decay": False,
        },
        "Ours (Raw CRITIC)": {
            "fuzzy_mode": "it2fs",
            "use_critic": True,
            "use_time_decay": True,
        },
    }
    return {
        name: fit_topsis_model(train_df, config=config, **specification)
        for name, specification in specifications.items()
    }


def fit_ours_model(train_df, config=None, model_specification=None):
    config = config or load_config()
    ours_config = config["baseline_comparison"]["ours"]
    specification = {
        "fuzzy_mode": "it2fs",
        "use_critic": True,
        "use_time_decay": True,
        "weight_strategy": ours_config["weight_strategy"],
    }
    if model_specification:
        specification.update(model_specification)
    return fit_topsis_model(
        train_df,
        config=config,
        **specification,
    )


def predict_rule_based_model(model, test_df, config=None, thresholds=None):
    result = predict_topsis_model(test_df, model, config)
    if thresholds is None:
        return BaselinePrediction(result.risk_score, result.risk_level, result.access_decision)
    risk_level = classify_risk_scores(result.risk_score, config=config, thresholds=thresholds)
    return BaselinePrediction(result.risk_score, risk_level, access_decisions(risk_level))
