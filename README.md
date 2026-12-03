# Interactive Iris Prediction App — Delivery 2

This app uses the trained Logistic Regression model from Delivery 1.

## Project structure

```text
iris_prediction_app/
├── train_model.py
├── model.joblib
├── requirements.txt
├── README.md
└── app/
    ├── predict.py
    └── app.py
```

## 1. Set up the project

Copy your original `train_model.py` from Delivery 1 into this folder. Then create
and activate a virtual environment if you use one.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 2. Create the model file

If you already have `model.joblib` from Delivery 1, copy it into this project root.
Otherwise, run:

```bash
python train_model.py
```

Make sure `model.joblib` is in the same folder as `train_model.py`, not inside `app/`.

## 3. Start the app

Run this command from the project root:

```bash
streamlit run app/app.py
```

Streamlit will print a local URL, normally http://localhost:8501.

## 4. Test it

The default measurements are:

- Sepal length: 5.1 cm
- Sepal width: 3.5 cm
- Petal length: 1.4 cm
- Petal width: 0.2 cm

Click **Predict species**. The expected prediction for the saved Iris classifier
is **Setosa**.

5.1 / 3.5 / 1.4 / 0.2 → Setosa

7.0 / 3.2 / 4.7 / 1.4 → Versicolor

6.3 / 3.3 / 6.0 / 2.5 → Virginica

## Important implementation details

- `app/predict.py` loads `model.joblib` and defines `predict(features)`.
- `app/app.py` collects four numeric measurements and calls the prediction function.
- Feature order must remain: sepal length, sepal width, petal length, petal width.
- One flower is passed to scikit-learn as a batch containing one row: `[values]`.
- The model is not retrained in the app.
