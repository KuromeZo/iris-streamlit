import os

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

MODEL_PATH = "model.joblib"

# Load and explore the dataset
iris = load_iris()
X = iris.data
y = iris.target

print("=== Step 1: Dataset ===")
print("Number of samples: ", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:     ", list(iris.feature_names))
print("Class names:       ", [str(n) for n in iris.target_names])
print("Example row X[0]:  ", X[0], "-> y[0] =", y[0], f"({iris.target_names[y[0]]})")
print()

# Split into training (80%) and test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
)

print("=== Step 2: Train/Test split ===")
print("Training samples:", X_train.shape[0])
print("Test samples:    ", X_test.shape[0])
print()

# Create and train the classifier
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("=== Step 3: Training ===")
print("Model trained:", model)
print()

# Make predictions on the test set
y_pred = model.predict(X_test)

print("=== Step 4: Predictions (first 10) ===")
print(f"{'Actual':<12} {'Predicted':<12}")
for actual, predicted in zip(y_test[:10], y_pred[:10]):
    mark = "" if actual == predicted else "  <-- wrong"
    print(f"{iris.target_names[actual]:<12} {iris.target_names[predicted]:<12}{mark}")
print()

# Evaluate: accuracy + confusion matrix
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

correct = int((y_test == y_pred).sum())
incorrect = len(y_test) - correct

print("=== Step 5: Evaluation ===")
print(f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Correct: {correct}, Incorrect: {incorrect}, Total: {len(y_test)}")
print()
print("Confusion Matrix (rows = actual, columns = predicted):")
print(f"{'':<12}" + "".join(f"{name:>12}" for name in iris.target_names))
for name, row in zip(iris.target_names, cm):
    print(f"{name:<12}" + "".join(f"{v:>12}" for v in row))
print()

# Save the trained model
joblib.dump(model, MODEL_PATH)

print("=== Step 6: Save model ===")
print(f"Saved to '{MODEL_PATH}' -> exists: {os.path.exists(MODEL_PATH)}, "
      f"size: {os.path.getsize(MODEL_PATH)} bytes")
print()

# Load the model and reuse it
loaded_model = joblib.load(MODEL_PATH)
y_pred_loaded = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, y_pred_loaded)

print("=== Step 7: Load and reuse ===")
print(f"Original model accuracy: {accuracy:.4f}")
print(f"Loaded model accuracy:   {loaded_accuracy:.4f}")
print("Same predictions:", (y_pred == y_pred_loaded).all())