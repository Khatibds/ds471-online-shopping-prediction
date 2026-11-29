from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "online_shoppers_intention.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def load_and_engineer():
    df = pd.read_csv(DATA_PATH)
    original_rows = len(df)
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    df["Revenue"] = df["Revenue"].astype(int)

    with (OUTPUT_DIR / "data_quality.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "original_rows": original_rows,
                "exact_duplicate_rows_removed": duplicates,
                "rows_after_deduplication": len(df),
                "missing_values_after_deduplication": int(df.isna().sum().sum()),
            },
            file,
            indent=2,
        )

    df["TotalPages"] = (
        df["Administrative"] + df["Informational"] + df["ProductRelated"]
    )
    df["TotalDuration"] = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )
    df["ProductDurationPerPage"] = np.where(
        df["ProductRelated"] > 0,
        df["ProductRelated_Duration"] / df["ProductRelated"],
        0,
    )
    df["HasPageValue"] = (df["PageValues"] > 0).astype(int)

    return df


def make_preprocessor(X):
    categorical = ["Month", "VisitorType", "Weekend"]
    numeric = [column for column in X.columns if column not in categorical]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ]
    )
    return preprocessor


def plot_target_distribution(df):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x="Revenue", ax=ax)
    ax.set_xticks([0, 1], ["No purchase", "Purchase"])
    ax.set_title("Target Distribution")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("Session Count")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "target_distribution.png", dpi=200)
    plt.close(fig)


def plot_eda(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    sns.boxplot(data=df, x="Revenue", y="PageValues", ax=axes[0])
    axes[0].set_xticks([0, 1], ["No purchase", "Purchase"])
    axes[0].set_title("Page Values by Outcome")

    sns.boxplot(data=df, x="Revenue", y="ExitRates", ax=axes[1])
    axes[1].set_xticks([0, 1], ["No purchase", "Purchase"])
    axes[1].set_title("Exit Rate by Outcome")

    month_order = (
        df.groupby("Month")["Revenue"].mean().sort_values(ascending=False).index
    )
    sns.barplot(
        data=df,
        x="Month",
        y="Revenue",
        order=month_order,
        estimator=np.mean,
        errorbar=None,
        ax=axes[2],
    )
    axes[2].set_title("Purchase Rate by Month")
    axes[2].set_ylabel("Purchase Rate")
    axes[2].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "eda_patterns.png", dpi=200)
    plt.close(fig)


def evaluate(name, model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    cm = confusion_matrix(y_test, predictions)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No purchase", "Purchase"],
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"{name} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png", dpi=200)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    return metrics, fpr, tpr


def train():
    df = load_and_engineer()
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=42, stratify=y
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    training_eda = X_train.copy()
    training_eda["Revenue"] = y_train
    plot_target_distribution(training_eda)
    plot_eda(training_eda)
    outlier_counts = {}
    for column in [
        "Administrative_Duration",
        "ProductRelated_Duration",
        "PageValues",
    ]:
        q1, q3 = training_eda[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_counts[column] = int(
            (
                (training_eda[column] < q1 - 1.5 * iqr)
                | (training_eda[column] > q3 + 1.5 * iqr)
            ).sum()
        )
    quality_path = OUTPUT_DIR / "data_quality.json"
    with quality_path.open(encoding="utf-8") as file:
        data_quality = json.load(file)
    data_quality["training_iqr_outlier_counts_retained"] = outlier_counts
    with quality_path.open("w", encoding="utf-8") as file:
        json.dump(data_quality, file, indent=2)

    split_summary = pd.DataFrame(
        {
            "Set": ["Training", "Validation", "Test"],
            "Rows": [len(X_train), len(X_validation), len(X_test)],
            "Purchase Rate": [
                y_train.mean(),
                y_validation.mean(),
                y_test.mean(),
            ],
        }
    )
    split_summary.to_csv(OUTPUT_DIR / "split_summary.csv", index=False)

    preprocessor = make_preprocessor(X_train)

    models = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__solver": ["liblinear", "lbfgs"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced", random_state=42, n_jobs=-1
            ),
            {
                "classifier__n_estimators": [100, 250],
                "classifier__max_depth": [8, None],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
    }

    tuned_models = {}
    validation_metrics = {}
    search_summaries = {}

    for name, (classifier, parameter_grid) in models.items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("classifier", classifier)]
        )
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="f1",
            cv=3,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
        )
        search.fit(X_train, y_train)
        tuned_models[name] = search.best_estimator_
        best_index = search.best_index_
        search_summaries[name] = {
            "best_params": search.best_params_,
            "best_cv_f1": search.best_score_,
            "mean_train_cv_f1": search.cv_results_["mean_train_score"][best_index],
        }

        validation_probabilities = search.predict_proba(X_validation)[:, 1]
        validation_predictions = search.predict(X_validation)
        validation_metrics[name] = {
            "f1": f1_score(y_validation, validation_predictions),
            "accuracy": accuracy_score(y_validation, validation_predictions),
            "precision": precision_score(y_validation, validation_predictions, zero_division=0),
            "recall": recall_score(y_validation, validation_predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_validation, validation_probabilities),
        }

    train_losses = []
    validation_losses = []
    train_f1 = []
    validation_f1 = []
    X_train_processed = preprocessor.fit_transform(X_train)
    X_validation_processed = preprocessor.transform(X_validation)

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.001,
        random_state=42,
    )

    best_validation_f1 = -1.0
    best_epoch = 0
    best_weights = None
    patience = 12
    epochs_without_improvement = 0
    max_epochs = 100

    for epoch in range(max_epochs):
        if epoch == 0:
            mlp.partial_fit(
                X_train_processed,
                y_train,
                classes=np.array([0, 1]),
            )
        else:
            mlp.partial_fit(X_train_processed, y_train)
        train_losses.append(mlp.loss_)

        train_predictions = mlp.predict(X_train_processed)
        validation_predictions = mlp.predict(X_validation_processed)
        validation_probabilities = mlp.predict_proba(X_validation_processed)
        train_f1.append(f1_score(y_train, train_predictions))
        current_validation_f1 = f1_score(y_validation, validation_predictions)
        validation_f1.append(current_validation_f1)
        validation_losses.append(log_loss(y_validation, validation_probabilities))

        if current_validation_f1 > best_validation_f1:
            best_validation_f1 = current_validation_f1
            best_epoch = epoch + 1
            best_weights = (
                [weights.copy() for weights in mlp.coefs_],
                [biases.copy() for biases in mlp.intercepts_],
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    mlp.coefs_, mlp.intercepts_ = best_weights
    tuned_models["Neural Network"] = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", mlp),
        ]
    )
    neural_validation_probabilities = mlp.predict_proba(X_validation_processed)[:, 1]
    neural_validation_predictions = mlp.predict(X_validation_processed)
    validation_metrics["Neural Network"] = {
        "f1": f1_score(y_validation, neural_validation_predictions),
        "accuracy": accuracy_score(y_validation, neural_validation_predictions),
        "precision": precision_score(
            y_validation, neural_validation_predictions, zero_division=0
        ),
        "recall": recall_score(
            y_validation, neural_validation_predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_validation, neural_validation_probabilities
        ),
    }
    search_summaries["Neural Network"] = {
        "architecture": "(64, 32)",
        "activation": "relu",
        "solver": "adam",
        "alpha": 0.001,
        "learning_rate": 0.001,
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "selected_epoch": best_epoch,
        "stopped_epoch": len(train_losses),
        "best_validation_f1": best_validation_f1,
        "selection": "best validation F1; patience-based early stopping",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(train_losses, label="Training Loss")
    axes[0].plot(validation_losses, label="Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Neural Network Loss Curve")
    axes[0].axvline(best_epoch - 1, color="black", linestyle="--", label=f"Best epoch: {best_epoch}")
    axes[0].legend()

    axes[1].plot(train_f1, label="Training F1")
    axes[1].plot(validation_f1, label="Validation F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Score")
    axes[1].set_title("Neural Network F1 Curve")
    axes[1].axvline(best_epoch - 1, color="black", linestyle="--", label=f"Best epoch: {best_epoch}")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "neural_network_learning_curves.png", dpi=200)
    plt.close(fig)

    random_forest = tuned_models["Random Forest"]
    feature_names = random_forest.named_steps["preprocessor"].get_feature_names_out()
    feature_importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": random_forest.named_steps["classifier"].feature_importances_,
        }
    ).sort_values("Importance", ascending=False)
    feature_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    top_features = feature_importance.head(15).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_features["Feature"], top_features["Importance"])
    ax.set_xlabel("Random Forest impurity-based importance")
    ax.set_title("Top Features (Training-Fitted Random Forest)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)

    test_results = {}
    roc_curves = {}
    for name, model in tuned_models.items():
        if name == "Neural Network":
            probabilities = model.predict_proba(X_test)[:, 1]
            predictions = model.predict(X_test)
            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
            cm = confusion_matrix(y_test, predictions)
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["No purchase", "Purchase"],
            )
            fig, ax = plt.subplots(figsize=(6, 5))
            disp.plot(ax=ax, cmap="Blues", values_format="d")
            ax.set_title("Neural Network Confusion Matrix")
            fig.tight_layout()
            fig.savefig(OUTPUT_DIR / "neural_network_confusion_matrix.png", dpi=200)
            plt.close(fig)
            fpr, tpr, _ = roc_curve(y_test, probabilities)
        else:
            metrics, fpr, tpr = evaluate(name, model, X_test, y_test)
        test_results[name] = metrics
        roc_curves[name] = (fpr, tpr)

        joblib.dump(model, OUTPUT_DIR / f"{name.lower().replace(' ', '_')}.joblib")

    comparison = pd.DataFrame(test_results).T
    comparison.index.name = "Model"
    comparison.reset_index(inplace=True)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr) in roc_curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={test_results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Test ROC Curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curves.png", dpi=200)
    plt.close(fig)

    with (OUTPUT_DIR / "validation_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(validation_metrics, file, indent=2)
    with (OUTPUT_DIR / "search_summaries.json").open("w", encoding="utf-8") as file:
        json.dump(search_summaries, file, indent=2)
    with (OUTPUT_DIR / "test_results.json").open("w", encoding="utf-8") as file:
        json.dump(test_results, file, indent=2)

    print(comparison.to_string(index=False))
    print("\nValidation metrics:")
    print(json.dumps(validation_metrics, indent=2))


if __name__ == "__main__":
    train()
