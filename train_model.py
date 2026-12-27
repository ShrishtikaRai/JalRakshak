# ==========================================
# JALRAKSHAK - MODEL COMPARISON (NumPy only)
# Compares Logistic Regression and Decision Tree
# No scikit-learn required.
# ==========================================

import os
import pickle
import numpy as np
import pandas as pd

DATA_PATH = "data/water_potability.csv"
MODEL_PATH = "models/water_model.pkl"

FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]
TARGET = "Potability"


def stratified_split(X, y, test_size=0.2, random_state=42):
    rng = np.random.default_rng(random_state)
    train_idx, test_idx = [], []
    for cls in (0, 1):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def metrics(y_true, y_pred):
    cm = np.zeros((2, 2), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        cm[int(actual), int(predicted)] += 1
    accuracy = np.mean(y_true == y_pred)
    recalls = []
    precisions = []
    f1s = []
    for cls in (0, 1):
        tp = cm[cls, cls]
        fp = cm[1 - cls, cls]
        fn = cm[cls, 1 - cls]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(np.mean(recalls)),
        "precision_0": precisions[0], "recall_0": recalls[0], "f1_0": f1s[0],
        "precision_1": precisions[1], "recall_1": recalls[1], "f1_1": f1s[1],
        "confusion_matrix": cm
    }


def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X, y, l2=0.1, iterations=4000, learning_rate=0.03):
    medians = np.nanmedian(X, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X_imp = np.where(np.isnan(X), medians, X)
    means = X_imp.mean(axis=0)
    scales = X_imp.std(axis=0)
    scales[scales == 0] = 1.0
    X_scaled = (X_imp - means) / scales
    design = np.column_stack([np.ones(len(X_scaled)), X_scaled])
    beta = np.zeros(design.shape[1], dtype=float)

    for _ in range(iterations):
        p = sigmoid(design @ beta)
        grad = (design.T @ (p - y)) / len(y)
        grad[1:] += l2 * beta[1:]
        beta -= learning_rate * grad

    return {
        "algorithm": f"NumPy Logistic Regression (L2={l2})",
        "model_type": "logistic",
        "feature_names": FEATURES,
        "medians": medians,
        "means": means,
        "scales": scales,
        "coefficients": beta,
        "threshold": 0.5
    }


def predict_logistic(model, X):
    X = np.asarray(X, dtype=float)
    X = np.where(np.isnan(X), model["medians"], X)
    X = (X - model["means"]) / model["scales"]
    design = np.column_stack([np.ones(len(X)), X])
    return sigmoid(design @ model["coefficients"])


def gini(pos, total):
    if total == 0:
        return 0.0
    p = pos / total
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


def build_tree(X, y, depth=0, max_depth=5, min_leaf=25):
    n = len(y)
    positives = int(np.sum(y))
    node = {"probability": float(positives / n), "feature": None}

    if depth >= max_depth or n < 2 * min_leaf or positives == 0 or positives == n:
        return node

    parent_impurity = gini(positives, n)
    best_gain = 0.0
    best_feature = None
    best_threshold = None

    for feature in range(X.shape[1]):
        order = np.argsort(X[:, feature], kind="mergesort")
        values = X[order, feature]
        labels = y[order]
        cumulative_pos = np.cumsum(labels)
        positions = np.arange(min_leaf, n - min_leaf + 1)
        valid = values[positions - 1] < values[positions]
        positions = positions[valid]
        if len(positions) == 0:
            continue

        left_pos = cumulative_pos[positions - 1]
        left_n = positions
        right_n = n - positions
        right_pos = positives - left_pos

        weighted = (
            (left_n / n) * np.array([gini(int(p), int(t)) for p, t in zip(left_pos, left_n)])
            + (right_n / n) * np.array([gini(int(p), int(t)) for p, t in zip(right_pos, right_n)])
        )
        gains = parent_impurity - weighted
        best_i = int(np.argmax(gains))
        gain = float(gains[best_i])

        if gain > best_gain:
            pos = int(positions[best_i])
            best_gain = gain
            best_feature = feature
            best_threshold = float((values[pos - 1] + values[pos]) / 2.0)

    if best_feature is None:
        return node

    left_mask = X[:, best_feature] <= best_threshold
    if left_mask.sum() < min_leaf or (~left_mask).sum() < min_leaf:
        return node

    node.update({
        "feature": int(best_feature),
        "threshold": best_threshold,
        "left": build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_leaf),
        "right": build_tree(X[~left_mask], y[~left_mask], depth + 1, max_depth, min_leaf)
    })
    return node


def fit_tree(X, y, max_depth=5, min_leaf=25):
    medians = np.nanmedian(X, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X_imp = np.where(np.isnan(X), medians, X)
    return {
        "algorithm": f"NumPy Decision Tree (depth={max_depth})",
        "model_type": "tree",
        "feature_names": FEATURES,
        "medians": medians,
        "tree": build_tree(X_imp, y, max_depth=max_depth, min_leaf=min_leaf),
        "threshold": 0.5
    }


def tree_probability(node, row):
    while node["feature"] is not None:
        if row[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return node["probability"]


def predict_tree(model, X):
    X = np.asarray(X, dtype=float)
    X = np.where(np.isnan(X), model["medians"], X)
    return np.asarray([tree_probability(model["tree"], row) for row in X])


def predict_probabilities(model, X):
    if model["model_type"] == "logistic":
        return predict_logistic(model, X)
    return predict_tree(model, X)


def main():
    print("Loading water quality dataset...")
    df = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)
    print("\nMissing values in each feature:")
    print(df[FEATURES].isnull().sum())

    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test = stratified_split(X, y)

    # Hold out a validation subset from training data for model selection.
    X_fit, X_val, y_fit, y_val = stratified_split(
        X_train, y_train, test_size=0.2, random_state=123
    )
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print("\nComparing candidate models on a validation set...")

    candidates = []
    for l2 in (0.01, 0.1, 1.0):
        model = fit_logistic(X_fit, y_fit, l2=l2)
        pred = (predict_probabilities(model, X_val) >= 0.5).astype(int)
        score = metrics(y_val, pred)
        candidates.append((score["balanced_accuracy"], model, score))
        print(f"Logistic Regression (L2={l2}): "
              f"validation accuracy={score['accuracy']*100:.2f}%, "
              f"balanced accuracy={score['balanced_accuracy']*100:.2f}%")

    for depth in (3, 5, 7):
        model = fit_tree(X_fit, y_fit, max_depth=depth, min_leaf=25)
        pred = (predict_probabilities(model, X_val) >= 0.5).astype(int)
        score = metrics(y_val, pred)
        candidates.append((score["balanced_accuracy"], model, score))
        print(f"Decision Tree (depth={depth}): "
              f"validation accuracy={score['accuracy']*100:.2f}%, "
              f"balanced accuracy={score['balanced_accuracy']*100:.2f}%")

    # Choose by validation balanced accuracy, not test-set performance.
    _, selected, _ = max(candidates, key=lambda item: item[0])
    print("\nSelected model:", selected["algorithm"])

    # Refit selected model on all training data, keeping test data untouched.
    if selected["model_type"] == "logistic":
        l2 = float(selected["algorithm"].split("L2=")[-1].rstrip(")")) if "L2=" in selected["algorithm"] else 0.1
        final_model = fit_logistic(X_train, y_train, l2=l2)
    else:
        depth = int(selected["algorithm"].split("depth=")[-1].rstrip(")"))
        final_model = fit_tree(X_train, y_train, max_depth=depth, min_leaf=25)

    probabilities = predict_probabilities(final_model, X_test)
    predictions = (probabilities >= 0.5).astype(int)
    result = metrics(y_test, predictions)

    baseline = max(np.mean(y_test == 0), np.mean(y_test == 1))
    print("\n========== FINAL TEST RESULTS ==========")
    print("Selected algorithm:", final_model["algorithm"])
    print(f"Majority-class baseline accuracy: {baseline*100:.2f}%")
    print(f"Test accuracy: {result['accuracy']*100:.2f}%")
    print(f"Balanced accuracy: {result['balanced_accuracy']*100:.2f}%")
    print(f"Class 0: precision={result['precision_0']:.2f}, "
          f"recall={result['recall_0']:.2f}, f1={result['f1_0']:.2f}")
    print(f"Class 1: precision={result['precision_1']:.2f}, "
          f"recall={result['recall_1']:.2f}, f1={result['f1_1']:.2f}")
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(result["confusion_matrix"])

    final_model["test_metrics"] = {
        key: value for key, value in result.items()
        if key != "confusion_matrix"
    }
    final_model["test_metrics"]["baseline_accuracy"] = float(baseline)

    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(final_model, file)

    print(f"\nModel saved successfully at: {MODEL_PATH}")
    print("JalRakshak model comparison completed!")


if __name__ == "__main__":
    main()
