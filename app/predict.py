from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)
IRIS_TARGET_NAMES = load_iris().target_names


def predict(features):
    """Features order: sepal length, sepal width, petal length, petal width (cm)."""
    values = np.asarray(features, dtype=float)

    if values.shape != (4,):
        raise ValueError("Expected exactly four numeric features.")

    predicted_label = int(model.predict([values])[0])
    return str(IRIS_TARGET_NAMES[predicted_label])
