import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

# Paths
FOLDER = Path(__file__).resolve().parent
MODEL_FILE = FOLDER / "lstm_rul_fd001_fair_capped125.keras"
DATA_FILE = FOLDER / "aligned_test_inputs.npz"


# RAM measurement
def get_process_ram_mib():
    """Current resident RAM for this process"""
    status = Path("/proc/self/status")
    if not status.is_file():
        return float("nan")
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):  # resident set size
            return float(line.split()[1]) / 1024.0  # kB -> MiB
    return float("nan")


def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi LSTM RUL inference benchmark")
    parser.add_argument("--engine", type=int, default=1, help="test engine ID (default: 1)")
    args = parser.parse_args()

    for path in (MODEL_FILE, DATA_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in {FOLDER}")

    # Load the test data and select the requested engine.
    with np.load(DATA_FILE, allow_pickle=False) as data:
        windows = data["X_lstm"].astype(np.float32)
        engine_ids = data["engine_ids"].astype(int)
        targets = data["rul_capped"].astype(float) if "rul_capped" in data else None

    matches = np.flatnonzero(engine_ids == args.engine)
    if len(matches) != 1:
        raise ValueError(f"Expected one test engine {args.engine}, found {len(matches)}")

    i = int(matches[0])
    x = windows[i : i + 1]  # Expected shape: (1, 50, 17)
    if x.shape != (1, 50, 17):
        raise ValueError(f"Unexpected input shape {x.shape}; expected (1, 50, 17)")

    # Model loading and inference timing
    load_start = time.perf_counter()
    model = tf.keras.models.load_model(MODEL_FILE, compile=False)
    load_ms = 1000 * (time.perf_counter() - load_start)
    if tuple(model.input_shape[1:]) != tuple(x.shape[1:]):
        raise ValueError(f"Model expects {model.input_shape}; test sample is {x.shape}")

    # Evaluate using the trained model on one stored test-engine window.
    input_tensor = tf.convert_to_tensor(x)
    with tf.device("/CPU:0"):
        for _ in range(5):  # warm-up
            _ = model(input_tensor, training=False).numpy()

        timings_ms = []
        for _ in range(30):
            start = time.perf_counter()
            prediction = model(input_tensor, training=False).numpy()
            timings_ms.append((time.perf_counter() - start) * 1000)

    # Compute metrics and print results.
    predicted_rul = float(np.asarray(prediction).reshape(-1)[0])
    median_ms = float(np.median(timings_ms))
    p95_ms = float(np.percentile(timings_ms, 95))
    model_size_mib = MODEL_FILE.stat().st_size / (1024**2)
    ram_mib = get_process_ram_mib()

    print("\nPROJECT 8 — RASPBERRY PI EDGE INFERENCE")
    print(f"Platform: {platform.system()} {platform.machine()}")
    print(f"TensorFlow: {tf.__version__}")
    print(f"Engine: {args.engine} | Input: {tuple(x.shape)}")
    print(f"Predicted RUL: {predicted_rul:.3f} cycles")
    if targets is not None:
        print(f"True RUL (capped): {targets[i]:.3f} cycles")
    print(f"LSTM file size: {model_size_mib:.3f} MiB")
    print(f"Model loading: {load_ms:.2f} ms")
    print(f"Inference median (30): {median_ms:.2f} ms")
    print(f"Inference P95 (30): {p95_ms:.2f} ms")
    print(f"Process RAM after inference: {ram_mib:.1f} MiB")

    outfile = FOLDER / f"pi_lstm_results_engine_{args.engine}.csv"
    row = {
        "Device": f"{platform.system()} {platform.machine()}",
        "Engine": args.engine,
        "Predicted_RUL_Cycles": round(predicted_rul, 4),
        "LSTM_Size_MiB": round(model_size_mib, 4),
        "Load_Time_ms": round(load_ms, 2),
        "Inference_Median_ms": round(median_ms, 2),
        "Inference_P95_ms": round(p95_ms, 2),
        "Process_RAM_MiB": round(ram_mib, 2),
    }
    with outfile.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"Saved results: {outfile}\n")


if __name__ == "__main__":
    main()
