import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt


def read_csv(file_path):
    file_path = Path(file_path)
    df = pd.read_csv(file_path)
    return df


def generate_synthetic_dataset(file_path, n_samples=300, random_state=42):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        flip_y=0.05,
        class_sep=1.0,
        random_state=random_state,
    )
    df = pd.DataFrame(X, columns=["Feature1", "Feature2"])
    df["Target"] = y
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)
    return df


def train_logistic_regression(X, y, **kwargs):
    model = LogisticRegression(**kwargs)
    model.fit(X, y)
    return model


def evaluate_model(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {"Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1-Score": f1}


def visualize_decision_boundary(X, y, model, ax=None, title="Logistic Regression decision boundary"):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    try:
        Z = model.predict(grid)
    except Exception:
        #  predict_proba if model doesn't have predict
        Z = (model.predict_proba(grid)[:, 1] > 0.5).astype(int)
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k", cmap=plt.cm.RdYlBu)
    ax.set_xlabel("Feature1")
    ax.set_ylabel("Feature2")
    ax.set_title(title)
    return ax


if __name__ == "__main__":
    file_path = Path("data_logistic.csv")
    if not file_path.exists():
        print(f"Generating synthetic dataset at {file_path}")
        generate_synthetic_dataset(file_path)

    data = read_csv(file_path)
    X = data[["Feature1", "Feature2"]].values
    y = data["Target"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = train_logistic_regression(X_train, y_train, max_iter=1000)
    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)

    print("Model Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    visualize_decision_boundary(X_test, y_test, model)
    plt.show()
