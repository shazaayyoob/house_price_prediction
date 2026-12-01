import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

os.makedirs("outputs", exist_ok=True)
os.makedirs("screenshots/model", exist_ok=True)

df = pd.read_csv("data/Housing.csv")
print("Loaded:", df.shape)

before = len(df)
df = df.drop_duplicates()
print("Duplicates removed:", before - len(df))

numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != "price"]
categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
for c in numeric_cols:
    df[c] = df[c].fillna(df[c].median())
for c in categorical_cols:
    df[c] = df[c].fillna(df[c].mode()[0])
df = df.dropna(subset=["price"])

X = df.drop("price", axis=1)
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train size:", len(X_train), "| Test size:", len(X_test))

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42),
}

results = []
fitted = {}
for name, reg in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", reg)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    results.append({"Model": name,
                    "MAE": mean_absolute_error(y_test, pred),
                    "MSE": mse,
                    "RMSE": np.sqrt(mse),
                    "R2": r2_score(y_test, pred)})
    fitted[name] = pipe

metrics = pd.DataFrame(results).sort_values("R2", ascending=False)
metrics.to_csv("outputs/metrics.csv", index=False)
print("\nModel comparison (test set):")
print(metrics.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

best_name = metrics.iloc[0]["Model"]
best_model = fitted[best_name]
print("\nBest model:", best_name)

joblib.dump({
    "model": best_model,
    "model_name": best_name,
    "feature_columns": X.columns.tolist(),
    "categories": {c: sorted(X[c].unique().tolist()) for c in categorical_cols},
    "numeric_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in numeric_cols},
    "metrics": metrics.set_index("Model").to_dict("index"),
}, "model.pkl")
print("Saved model.pkl")

best_pred = best_model.predict(X_test)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, best_pred, alpha=0.6)
lims = [y_test.min(), y_test.max()]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title(f"Actual vs predicted ({best_name})")
plt.legend()
plt.tight_layout()
plt.savefig("screenshots/model/actual_vs_predicted.png", dpi=150)
plt.close()
print("Saved chart to screenshots/model/")
