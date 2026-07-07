from pathlib import Path
import sys
from time import perf_counter
import tracemalloc

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    fit_ours_supervised_calibration,
    fit_ours_model,
    predict_ours_supervised_calibration,
    predict_rule_based_model,
    traditional_riskbac,
)
from src.config import load_config, project_path
from src.models import fit_topsis_model
from src.plot_style import display_label, model_color, paper_subplots, save_figure, style_axis
from src.recent_dynamic_baselines import (
    fit_recent_dynamic_baselines,
    predict_recent_dynamic_baseline,
)


def _sample_requests(test_df, size, random_seed):
    return test_df.sample(n=size, replace=True, random_state=random_seed).reset_index(drop=True)


def _measure_runtime(predict, requests, repetitions):
    durations = []
    for _ in range(repetitions):
        start = perf_counter()
        prediction = predict(requests)
        durations.append(perf_counter() - start)
        del prediction
    duration_series = pd.Series(durations)
    return {
        "inference_time_seconds_mean": float(duration_series.mean()),
        "inference_time_seconds_std": float(duration_series.std(ddof=0)),
    }


def _measure_peak_python_memory(predict, requests):
    tracemalloc.start()
    prediction = predict(requests)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del prediction
    return peak_bytes / (1024.0 * 1024.0)


def _plot_scalability(metrics_df, figures_dir, figure_name):
    panels = [
        ("inference_time_seconds_mean", "Total inference time", "Seconds"),
        ("average_inference_time_ms", "Average inference latency", "Milliseconds/request"),
        ("throughput_requests_per_second", "Throughput", "Requests/second"),
        ("peak_python_memory_mb", "Peak Python memory", "MiB"),
    ]
    fig, axes = paper_subplots(2, 2, figsize=(12, 8))
    for ax, (metric, title, ylabel) in zip(axes.flat, panels):
        for index, (model_name, model_metrics) in enumerate(metrics_df.groupby("model", sort=False)):
            ax.plot(
                model_metrics["request_count"],
                model_metrics[metric],
                marker="o",
                linewidth=1.8,
                color=model_color(model_name, index),
                label=display_label(model_name),
            )
        ax.set_xlabel("Number of requests")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        style_axis(ax)
    axes[0, 0].legend()
    save_figure(fig, figures_dir, figure_name)


def main():
    config = load_config()
    preprocessing = config["preprocessing"]
    settings = config["scalability_experiment"]
    comparison = config["baseline_comparison"]
    processed_dir = project_path(config["project"]["processed_data_dir"])
    results_dir = project_path(config["project"]["results_dir"])
    figures_dir = project_path(config["project"]["figures_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(processed_dir / preprocessing["train_file"])
    test = pd.read_csv(processed_dir / preprocessing["test_file"])
    ours_thresholds = {
        "medium": comparison["ours"]["medium_threshold"],
        "high": comparison["ours"]["high_threshold"],
    }

    equal_training_start = perf_counter()
    equal_model = fit_topsis_model(
        train,
        fuzzy_mode="none",
        use_critic=False,
        use_time_decay=False,
        config=config,
    )
    equal_training_time = perf_counter() - equal_training_start

    ours_training_start = perf_counter()
    ours_model = fit_ours_model(train, config)
    ours_training_time = perf_counter() - ours_training_start
    ours_sc_training_start = perf_counter()
    ours_sc_model = fit_ours_supervised_calibration(train, config)
    ours_sc_training_time = perf_counter() - ours_sc_training_start
    recent_training_start = perf_counter()
    recent_models = fit_recent_dynamic_baselines(train, config)
    recent_training_time = perf_counter() - recent_training_start

    models = {
        "Traditional RiskBAC": {
            "training_time_seconds": 0.0,
            "predict": lambda requests: traditional_riskbac(requests, config),
        },
        "Equal-weight TOPSIS": {
            "training_time_seconds": equal_training_time,
            "predict": lambda requests: predict_rule_based_model(equal_model, requests, config),
        },
        "Ours w/o SC": {
            "training_time_seconds": ours_training_time,
            "predict": lambda requests: predict_rule_based_model(
                ours_model,
                requests,
                config,
                ours_thresholds,
            ),
        },
        "Ours": {
            "training_time_seconds": ours_sc_training_time,
            "predict": lambda requests: predict_ours_supervised_calibration(
                ours_sc_model,
                requests,
                config,
            ),
        },
    }
    for model_name, fitted_model in recent_models.items():
        models[model_name] = {
            "training_time_seconds": recent_training_time / len(recent_models),
            "predict": lambda requests, model=fitted_model: predict_recent_dynamic_baseline(
                model,
                requests,
            ),
        }

    warmup_requests = _sample_requests(
        test,
        min(settings["warmup_size"], len(test)),
        config["random_seed"],
    )
    for model in models.values():
        prediction = model["predict"](warmup_requests)
        del prediction

    metrics_rows = []
    for size in settings["request_sizes"]:
        requests = _sample_requests(test, size, config["random_seed"] + size)
        for model_name, model in models.items():
            runtime = _measure_runtime(model["predict"], requests, settings["repetitions"])
            total_time = runtime["inference_time_seconds_mean"]
            metrics_rows.append(
                {
                    "model": model_name,
                    "request_count": int(size),
                    "training_time_seconds": model["training_time_seconds"],
                    **runtime,
                    "average_inference_time_ms": total_time / size * 1000.0,
                    "throughput_requests_per_second": size / total_time,
                    "peak_python_memory_mb": _measure_peak_python_memory(
                        model["predict"],
                        requests,
                    ),
                    "repetitions": settings["repetitions"],
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = results_dir / settings["metrics_file"]
    metrics_df.to_csv(metrics_path, index=False)
    _plot_scalability(metrics_df, figures_dir, settings["figure_name"])

    print(f"Saved scalability metrics: {metrics_path}")
    print(f"Saved figures: {figures_dir / settings['figure_name']}.png and .pdf")
    print("\nRuntime scalability:")
    print(
        metrics_df[
            [
                "model",
                "request_count",
                "inference_time_seconds_mean",
                "average_inference_time_ms",
                "throughput_requests_per_second",
                "peak_python_memory_mb",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
