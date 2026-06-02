"""
NFL Match Winner Prediction — Model Training & Evaluation
=========================================================
Trains and evaluates multiple classifiers to predict NFL game winners.
Primary model: Logistic Regression (interpretable, strong baseline for binary classification)
Also benchmarks: Random Forest, Gradient Boosting, XGBoost-style ensemble

Evaluation uses time-based cross-validation (walk-forward) to simulate
real prediction — model is always trained on past games, tested on future games.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
import logging
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, roc_curve, confusion_matrix,
    brier_score_loss
)
from sklearn.calibration import CalibratedClassifierCV
from utils.features import get_feature_columns, compute_rolling_team_stats
from utils.synthetic import generate_synthetic_nfl_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS = get_feature_columns()
TARGET_COL   = "home_won"
SAVE_DIR     = Path("models")
SAVE_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    """Load processed features, falling back to synthetic data if unavailable."""
    processed = Path("data/processed/nfl_features.csv")
    if processed.exists():
        df = pd.read_csv(processed)
        logger.info(f"Loaded {len(df)} games from {processed}")
    else:
        logger.warning("Processed data not found — generating synthetic dataset for demo.")
        df = generate_synthetic_nfl_data(n_games=350)

    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    logger.info(f"Clean dataset: {len(df)} games  |  Home win rate: {df[TARGET_COL].mean():.3f}")
    return df


def walk_forward_cv(df: pd.DataFrame, n_splits: int = 5) -> list[tuple]:
    """
    Time-series aware cross-validation splits.
    Each fold: train on all games before split point, test on next block.
    Prevents data leakage — future games never inform past predictions.
    """
    n = len(df)
    fold_size = n // (n_splits + 1)
    splits = []
    for i in range(1, n_splits + 1):
        train_end = fold_size * i
        test_end  = min(train_end + fold_size, n)
        train_idx = list(range(0, train_end))
        test_idx  = list(range(train_end, test_end))
        if len(test_idx) > 0:
            splits.append((train_idx, test_idx))
    return splits


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """
    Train multiple models with walk-forward CV and return evaluation results.
    """
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(n_estimators=200, max_depth=6,
                                              random_state=42, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                                  learning_rate=0.05, random_state=42)),
        ]),
    }

    splits = walk_forward_cv(df, n_splits=5)
    results = {}

    print(f"\n{'Model':<22} {'Accuracy':>10} {'ROC-AUC':>10} {'Brier':>8}")
    print("-" * 55)

    for name, model in models.items():
        fold_accs, fold_aucs, fold_briers = [], [], []
        all_y_true, all_y_prob = [], []

        for train_idx, test_idx in splits:
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            fold_accs.append(accuracy_score(y_test, y_pred))
            fold_aucs.append(roc_auc_score(y_test, y_prob))
            fold_briers.append(brier_score_loss(y_test, y_prob))
            all_y_true.extend(y_test)
            all_y_prob.extend(y_prob)

        results[name] = {
            "model":    model,
            "accuracy": np.mean(fold_accs),
            "auc":      np.mean(fold_aucs),
            "brier":    np.mean(fold_briers),
            "y_true":   np.array(all_y_true),
            "y_prob":   np.array(all_y_prob),
        }
        print(f"{name:<22} {np.mean(fold_accs):>10.3f} {np.mean(fold_aucs):>10.3f} "
              f"{np.mean(fold_briers):>8.3f}")

    return results


def train_final_model(df: pd.DataFrame) -> Pipeline:
    """Train final Logistic Regression on full dataset and save."""
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    model.fit(X, y)

    joblib.dump(model, SAVE_DIR / "logistic_regression.pkl")
    joblib.dump(FEATURE_COLS, SAVE_DIR / "feature_cols.pkl")
    logger.info(f"Final model saved to {SAVE_DIR}/")

    # Print feature importances (coefficients)
    coefs = model.named_steps["clf"].coef_[0]
    feat_imp = pd.Series(np.abs(coefs), index=FEATURE_COLS).sort_values(ascending=False)
    print("\nTop 10 most predictive features:")
    print(feat_imp.head(10).to_string())

    return model


def plot_results(results: dict, save_dir: Path = Path("outputs")):
    """Generate evaluation plots."""
    save_dir.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(16, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # ROC curves
    ax1 = fig.add_subplot(gs[0])
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        ax1.plot(fpr, tpr, lw=2, color=color,
                 label=f"{name} (AUC={res['auc']:.3f})")
    ax1.plot([0,1],[0,1],"k--",lw=1)
    ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curves", fontweight="bold"); ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

    # Accuracy comparison
    ax2 = fig.add_subplot(gs[1])
    names = list(results.keys())
    accs  = [results[n]["accuracy"] for n in names]
    bars  = ax2.bar(names, accs, color=colors, width=0.5)
    ax2.set_ylim([0.45, 0.75]); ax2.set_ylabel("Accuracy")
    ax2.set_title("Walk-Forward CV Accuracy", fontweight="bold")
    ax2.axhline(0.5, color="red", linestyle="--", lw=1, label="Baseline (50%)")
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)
    for bar, acc in zip(bars, accs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{acc:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax2.set_xticklabels(names, rotation=15, ha="right", fontsize=8)

    # Confusion matrix for best model
    ax3 = fig.add_subplot(gs[2])
    best = max(results, key=lambda k: results[k]["accuracy"])
    y_true = results[best]["y_true"]
    y_pred = (results[best]["y_prob"] >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    im = ax3.imshow(cm, cmap="Blues")
    ax3.set_xticks([0,1]); ax3.set_yticks([0,1])
    ax3.set_xticklabels(["Away Win","Home Win"]); ax3.set_yticklabels(["Away Win","Home Win"])
    ax3.set_xlabel("Predicted"); ax3.set_ylabel("Actual")
    ax3.set_title(f"Confusion Matrix\n({best})", fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax3.text(j, i, str(cm[i,j]), ha="center", va="center",
                     fontsize=14, color="white" if cm[i,j] > cm.max()/2 else "black")

    fig.suptitle("NFL Match Predictor — Model Evaluation", fontsize=13, fontweight="bold")
    fig.savefig(save_dir / "model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Plots saved to {save_dir}/")


if __name__ == "__main__":
    df      = load_data()
    results = train_and_evaluate(df)
    model   = train_final_model(df)
    plot_results(results)
    print("\nTraining complete. Model saved to models/logistic_regression.pkl")
