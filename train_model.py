import json
import tempfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
RANDOM_STATE = 8

APP_DIR = Path(__file__).resolve().parent / "app"
MODEL_PATH = APP_DIR / "model.joblib"
META_PATH = APP_DIR / "model_meta.json"

# Data: 60% train, 20% validation (model selection), 20% test (final check of the winner)
iris = load_iris()
X, y = iris.data, iris.target
class_names = [str(n) for n in iris.target_names]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=RANDOM_STATE, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
)

# Four candidates; scaling is part of the pipeline where it matters
candidates = {
    "Random Forest": (
        RandomForestClassifier(n_estimators=100, max_depth=None, random_state=RANDOM_STATE),
        {"n_estimators": 100, "max_depth": None, "random_state": RANDOM_STATE},
    ),
    "Logistic Regression": (
        Pipeline([("scaler", StandardScaler()),
                  ("clf", LogisticRegression(C=1.0, max_iter=200))]),
        {"scaler": "StandardScaler", "C": 1.0, "max_iter": 200},
    ),
    "SVM": (
        Pipeline([("scaler", StandardScaler()),
                  ("clf", SVC(C=1.0, kernel="rbf", gamma="scale"))]),
        {"scaler": "StandardScaler", "C": 1.0, "kernel": "rbf", "gamma": "scale"},
    ),
    "KNN": (
        Pipeline([("scaler", StandardScaler()),
                  ("clf", KNeighborsClassifier(n_neighbors=5, weights="uniform"))]),
        {"scaler": "StandardScaler", "n_neighbors": 5, "weights": "uniform"},
    ),
}

# MLflow saves sklearn models with skops and asks to confirm some internal sklearn types
TRUSTED_TYPES = {
    "Random Forest": ["sklearn.tree._tree.Tree"],
    "KNN": ["sklearn.metrics._dist_metrics.EuclideanDistance64",
            "sklearn.neighbors._kd_tree.KDTree"],
}

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

results = []

for name, (model, params) in candidates.items():
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_macro": f1_score(y_val, y_pred, average="macro"),
            "precision_macro": precision_score(y_val, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_val, y_pred, average="macro", zero_division=0),
        }
        # ROC-AUC needs class probabilities; SVC gives none by default -> not calculated (not 0)
        if hasattr(model, "predict_proba"):
            metrics["roc_auc_ovr_macro"] = roc_auc_score(
                y_val, model.predict_proba(X_val), multi_class="ovr", average="macro"
            )
            roc_status = "calculated"
        else:
            roc_status = "not_calculated"

        mlflow.log_param("model_name", name)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({
            "version": PROJECT_VERSION,
            "model_name": name,
            "eval_split": "validation",
            "roc_auc": roc_status,
        })

        # Artifacts in a separate temp folder for every run
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(
                y_val, y_pred, display_labels=class_names, ax=ax, colorbar=False
            )
            ax.set_title(f"{name} - confusion matrix (validation)")
            fig.tight_layout()
            fig.savefig(tmp / "confusion_matrix.png")
            plt.close(fig)

            (tmp / "classification_report.txt").write_text(
                classification_report(y_val, y_pred, target_names=class_names, zero_division=0)
            )
            joblib.dump(model, tmp / "model.joblib")

            mlflow.log_artifact(str(tmp / "confusion_matrix.png"))
            mlflow.log_artifact(str(tmp / "classification_report.txt"))
            mlflow.log_artifact(str(tmp / "model.joblib"))

        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_val, y_pred),
            input_example=X_val[:2],
            # we trained these models ourselves, so their internal sklearn types are safe to load
            skops_trusted_types=TRUSTED_TYPES.get(name),
        )

        print(f"{name:<20} accuracy={metrics['accuracy']:.4f}  f1_macro={metrics['f1_macro']:.4f}")
        results.append({
            "name": name,
            "model": model,
            "metrics": metrics,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
        })

# Winner = highest F1-macro on the validation split
best = max(results, key=lambda r: r["metrics"]["f1_macro"])

# Final check of the selected model on the untouched test split
test_accuracy = accuracy_score(y_test, best["model"].predict(X_test))
test_f1 = f1_score(y_test, best["model"].predict(X_test), average="macro")
client = mlflow.tracking.MlflowClient()
client.log_metric(best["run_id"], "test_accuracy", test_accuracy)
client.log_metric(best["run_id"], "test_f1_macro", test_f1)
client.set_tag(best["run_id"], "selected", "true")

# Save winner for Streamlit
APP_DIR.mkdir(exist_ok=True)
joblib.dump(best["model"], MODEL_PATH)

# Register only the winner
registered = mlflow.register_model(best["model_uri"], REGISTERED_MODEL_NAME)

meta = {
    "best_model": best["name"],
    "metrics": {k: round(float(v), 4) for k, v in best["metrics"].items()},
    "test_accuracy": round(float(test_accuracy), 4),
    "selection_metric": "f1_macro (validation split)",
    "mlflow_run_id": best["run_id"],
    "registered_model": REGISTERED_MODEL_NAME,
    "registry_version": int(registered.version),
    "version": PROJECT_VERSION,
}
META_PATH.write_text(json.dumps(meta, indent=2))

# Sanity check: load the saved file and predict
loaded = joblib.load(MODEL_PATH)
check = loaded.predict([[5.1, 3.5, 1.4, 0.2]])[0]

print()
print(f"Best model: {best['name']}  (f1_macro = {best['metrics']['f1_macro']:.4f})")
print(f"Test accuracy of the winner: {test_accuracy:.4f}")
print(f"Registered as {REGISTERED_MODEL_NAME} version {registered.version}")
print(f"Saved {MODEL_PATH.name} and {META_PATH.name}; check prediction -> {class_names[check]}")
