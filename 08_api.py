from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify

# Load the trained LSTM model
FOLDER = Path(__file__).resolve().parent
MODEL_FILE = FOLDER / "lstm_rul_fd001_fair_capped125.keras"

model = tf.keras.models.load_model(MODEL_FILE, compile=False)

app = Flask(__name__)


# API endpoint
@app.post("/predict")
def predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict) or "sequence" not in data:
        return jsonify(error="Send JSON with a 'sequence' field."), 400

    try:
        sequence = np.asarray(data["sequence"], dtype=np.float32)
    except (TypeError, ValueError):
        return jsonify(error="Sensor values must be numeric."), 400

    if sequence.shape != (50, 17):
        return jsonify(error="Expected 50 cycles x 17 features."), 400

    if not np.isfinite(sequence).all():
        return jsonify(error="Sensor values must be finite."), 400

    # Predict RUL
    x = sequence.reshape(1, 50, 17)

    prediction = model(tf.convert_to_tensor(x), training=False).numpy()

    rul = float(prediction.reshape(-1)[0])

    return jsonify(predicted_rul_cycles=round(rul, 3))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
