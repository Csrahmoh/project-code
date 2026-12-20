import argparse
import csv
import platform
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from lime.lime_tabular import LimeTabularExplainer
import shap

# Paths and helpers
FOLDER = Path(__file__).resolve().parent
MODEL_FILE = FOLDER / "lstm_rul_fd001_fair_capped125.keras"
DATA_FILE = FOLDER / "aligned_test_inputs.npz"


def process_ram_mib():
    """Current Python process resident RAM on Linux, not peak or device-wide usage."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    return float("nan")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Explain one LSTM RUL prediction on Raspberry Pi")
    parser.add_argument("--engine", type=int, default=1, help="test engine ID; default 1")
    args = parser.parse_args()

    if not MODEL_FILE.is_file() or not DATA_FILE.is_file():
        raise FileNotFoundError(
            "Put the .keras model and aligned_test_inputs.npz in the script folder"
        )

    # Data Loading & Validation
    with np.load(DATA_FILE, allow_pickle=False) as data:
        x_test = data["X_lstm"].astype(np.float32)
        engine_ids = data["engine_ids"].astype(int)
        feature_names = [str(v) for v in data["feature_names"]]

    matches = np.flatnonzero(engine_ids == args.engine)
    if len(matches) != 1:
        raise ValueError(f"Engine {args.engine} must occur exactly once in test data")
    x = x_test[int(matches[0]) : int(matches[0]) + 1]
    n_features = x.shape[-1]
    if x.shape[1:] != (50, 17) or n_features != len(feature_names):
        raise ValueError(f"Unexpected shape {x.shape}; expected (1, 50, 17)")

    model = tf.keras.models.load_model(MODEL_FILE, compile=False)
    if tuple(model.input_shape[1:]) != tuple(x.shape[1:]):
        raise ValueError("LSTM and test input shapes do not match")

    # Prediction helpers
    def predict_windows(windows):
        windows = np.asarray(windows, dtype=np.float32)
        with tf.device("/CPU:0"):
            y = model(tf.convert_to_tensor(windows), training=False)
        return np.asarray(y).reshape(-1)

    predicted_rul = float(predict_windows(x)[0])
    ref_window = np.median(x_test, axis=0).astype(np.float32)

    def predict_from_masks(masks):
        masks = np.asarray(masks, dtype=np.float32).reshape(-1, n_features)
        # Each mask chooses a COMPLETE 50-cycle history for each sensor.
        windows = ref_window[None, :, :] + masks[:, None, :] * (
            x[0][None, :, :] - ref_window[None, :, :]
        )
        return predict_windows(windows)

    # LIME
    rng = np.random.default_rng(42)
    background = rng.integers(0, 2, size=(400, n_features)).astype(np.int32)
    background[0] = 0
    background[1] = 1

    start = time.perf_counter()
    lime_explainer = LimeTabularExplainer(
        training_data=background,
        feature_names=feature_names,
        categorical_features=list(range(n_features)),
        mode="regression",
        discretize_continuous=False,
        random_state=42,
    )
    lime_exp = lime_explainer.explain_instance(
        data_row=np.ones(n_features, dtype=np.int32),
        predict_fn=predict_from_masks,
        num_features=n_features,
        num_samples=1000,
    )
    lime_ms = (time.perf_counter() - start) * 1000
    lime_ram = process_ram_mib()
    lime_values = np.zeros(n_features, dtype=float)
    for idx, weight in lime_exp.local_exp[1]:
        lime_values[int(idx)] = float(weight)
    print("LIME completed")

    # SHAP
    np.random.seed(42)
    start = time.perf_counter()
    shap_explainer = shap.KernelExplainer(
        model=predict_from_masks,
        data=np.zeros((1, n_features), dtype=np.float32),
        link="identity",
    )
    shap_values = shap_explainer.shap_values(
        np.ones((1, n_features), dtype=np.float32),
        nsamples=512,
        l1_reg=f"num_features({n_features})",
    )
    shap_ms = (time.perf_counter() - start) * 1000
    shap_ram = process_ram_mib()
    shap_values = np.asarray(shap_values, dtype=float).reshape(-1)
    if len(shap_values) != n_features:
        raise ValueError("Unexpected SHAP output shape")
    print("SHAP completed")

    # Save results
    rows = [
        {
            "Feature": name,
            "LIME_Local_Contribution": round(float(lime_values[i]), 6),
            "SHAP_Local_Contribution": round(float(shap_values[i]), 6),
        }
        for i, name in enumerate(feature_names)
    ]
    rows.sort(key=lambda r: abs(r["SHAP_Local_Contribution"]), reverse=True)
    contributions_path = FOLDER / f"pi_xai_engine_{args.engine}.csv"
    save_csv(contributions_path, rows)

    metrics = [
        {
            "Operation": "LIME (1 explanation)",
            "Time_ms": round(lime_ms, 2),
            "Process_RAM_MiB": round(lime_ram, 2),
        },
        {
            "Operation": "SHAP (1 explanation)",
            "Time_ms": round(shap_ms, 2),
            "Process_RAM_MiB": round(shap_ram, 2),
        },
    ]
    resources_path = FOLDER / f"pi_xai_resources_engine_{args.engine}.csv"
    save_csv(resources_path, metrics)

    # Save one simple figure; Agg does not require a monitor on Raspberry Pi.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(["LIME", "SHAP"], [lime_ms, shap_ms])
    ax.invert_yaxis()
    ax.set_xlabel("Execution time (ms)")
    ax.set_title(f"XAI runtime on Raspberry Pi — Engine {args.engine}")
    fig.tight_layout()
    chart_path = FOLDER / f"pi_xai_times_engine_{args.engine}.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    base = float(np.asarray(shap_explainer.expected_value).reshape(-1)[0])
    difference = abs(base + float(shap_values.sum()) - predicted_rul)
    print(f"\nPROJECT 8 — RASPBERRY PI 5 XAI")
    print(f"Platform: {platform.system()} {platform.machine()}")
    print(f"Engine: {args.engine} | Input: {x.shape}")
    print(f"LSTM predicted RUL: {predicted_rul:.3f} cycles")
    print(f"LIME: {lime_ms:.2f} ms | process RAM: {lime_ram:.1f} MiB")
    print(f"SHAP: {shap_ms:.2f} ms | process RAM: {shap_ram:.1f} MiB")
    print(f"SHAP reconstruction difference: {difference:.3f} cycles")
    print("Top 5 sensors by |SHAP|:")
    for row in rows[:5]:
        print(
            f"  {row['Feature']}: SHAP={row['SHAP_Local_Contribution']:+.3f}, LIME={row['LIME_Local_Contribution']:+.3f}"
        )
    print(f"Saved: {contributions_path}")
    print(f"Saved: {resources_path}")
    print(f"Saved: {chart_path}")
    print(
        "Note: RAM is whole-process RSS after each explanation, not the explainers' standalone or peak memory.\n"
    )


if __name__ == "__main__":
    main()
