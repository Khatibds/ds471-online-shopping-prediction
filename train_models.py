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
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "online_shoppers_intention.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

CATEGORICAL_FEATURES = [
    "Month",
    "VisitorType",
    "Weekend",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]
LOG_TRANSFORM_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "PageValues",
    "TotalPages",
    "TotalDuration",
    "ProductDurationPerPage",
]
FEATURE_DICTIONARY = {
    "Administrative": ("Count", "Administrative pages viewed in the session."),
    "Administrative_Duration": ("Continuous (seconds)", "Time spent on administrative pages."),
    "Informational": ("Count", "Informational pages viewed in the session."),
    "Informational_Duration": ("Continuous (seconds)", "Time spent on informational pages."),
    "ProductRelated": ("Count", "Product-related pages viewed in the session."),
    "ProductRelated_Duration": ("Continuous (seconds)", "Time spent on product-related pages."),
    "BounceRates": ("Continuous (rate)", "Share of page visits that were bounces."),
    "ExitRates": ("Continuous (rate)", "Average exit rate for pages viewed in the session."),
    "PageValues": ("Continuous", "UCI page-value measure for pages visited before purchase."),
    "SpecialDay": ("Continuous (0-1)", "Proximity to a special day."),
    "Month": ("Categorical", "Calendar month of the session."),
    "OperatingSystems": ("Categorical code", "Code identifying the operating system."),
    "Browser": ("Categorical code", "Code identifying the browser."),
    "Region": ("Categorical code", "Code identifying the geographic region."),
    "TrafficType": ("Categorical code", "Code identifying the traffic source type."),
    "VisitorType": ("Categorical", "New, returning, or other visitor category."),
    "Weekend": ("Binary", "Whether the session occurred on a weekend."),
    "Revenue": ("Binary target", "Whether the session resulted in a purchase."),
    "TotalPages": ("Count (engineered)", "Sum of administrative, informational, and product pages."),
    "TotalDuration": ("Continuous (seconds, engineered)", "Sum of the three page-duration fields."),
    "ProductDurationPerPage": (
        "Continuous (seconds, engineered)",
        "Product-related duration divided by product pages; zero when none were viewed.",
    ),
    "HasPageValue": ("Binary (engineered)", "Whether PageValues is greater than zero."),
}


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


def feature_dictionary_frame():
    return pd.DataFrame(
        [
            {"Feature": feature, "Type": feature_type, "Meaning": meaning}
            for feature, (feature_type, meaning) in FEATURE_DICTIONARY.items()
        ]
    )


def make_preprocessor(X):
    categorical = [column for column in CATEGORICAL_FEATURES if column in X]
    log_transformed = [
        column for column in LOG_TRANSFORM_FEATURES if column in X
    ]
    numeric = [
        column
        for column in X.columns
        if column not in categorical and column not in log_transformed
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    log_numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "log1p",
                FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
            ),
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
            ("log_numeric", log_numeric_pipeline, log_transformed),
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
    for container in ax.containers:
        ax.bar_label(container)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "target_distribution.png", dpi=200)
    plt.close(fig)


def plot_eda(df):
    plot_data = df.assign(LogPageValues=np.log1p(df["PageValues"]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    sns.boxplot(data=plot_data, x="Revenue", y="LogPageValues", ax=axes[0])
    axes[0].set_xticks([0, 1], ["No purchase", "Purchase"])
    axes[0].set_title("log1p(PageValues) by Outcome")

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


def plot_categorical_eda(df):
    eda = df.copy()
    eda["SpecialDayBand"] = np.where(
        eda["SpecialDay"] > 0, "Near special day", "No special day"
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for column, ax, title in [
        ("VisitorType", axes[0], "Purchase Rate by Visitor Type"),
        ("Weekend", axes[1], "Purchase Rate by Weekend"),
        ("SpecialDayBand", axes[2], "Purchase Rate by Special-Day Proximity"),
    ]:
        sns.barplot(
            data=eda,
            x=column,
            y="Revenue",
            estimator=np.mean,
            errorbar=None,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_ylabel("Purchase rate")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "categorical_eda.png", dpi=200)
    plt.close(fig)


def plot_correlation_heatmap(df):
    excluded = set(CATEGORICAL_FEATURES)
    numeric = df.drop(columns=list(excluded & set(df.columns)))
    correlation = numeric.corr(method="spearman", numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        correlation,
        cmap="vlag",
        center=0,
        square=True,
        linewidths=0.25,
        ax=ax,
    )
    ax.set_title("Training-Set Numeric Spearman Correlations")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(fig)


def calculate_metrics(y_true, predictions, probabilities):
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
    }


def evaluate(name, model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions, probabilities)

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
    plot_categorical_eda(training_eda)
    plot_correlation_heatmap(training_eda)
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
            "Purchases": [
                int(y_train.sum()),
                int(y_validation.sum()),
                int(y_test.sum()),
            ],
            "Non-purchases": [
                int((y_train == 0).sum()),
                int((y_validation == 0).sum()),
                int((y_test == 0).sum()),
            ],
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
                "classifier__n_estimators": [250, 400],
                "classifier__max_depth": [8, 10, 12],
                "classifier__min_samples_leaf": [3, 5, 10],
            },
        ),
        "Neural Network": (
            MLPClassifier(
                random_state=42,
                max_iter=150,
                early_stopping=True,
                n_iter_no_change=10,
                validation_fraction=0.1,
            ),
            {
                "classifier__hidden_layer_sizes": [(32,), (64, 32)],
                "classifier__alpha": [0.001, 0.01],
                "classifier__learning_rate_init": [0.001, 0.005],
            },
        ),
    }

    tuned_models = {}
    validation_metrics = {}
    search_summaries = {}
    neural_best_params = None
    neural_sample_weight = compute_sample_weight("balanced", y_train)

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
        fit_parameters = {}
        if name == "Neural Network":
            fit_parameters["classifier__sample_weight"] = neural_sample_weight
        search.fit(X_train, y_train, **fit_parameters)

        if name == "Neural Network":
            neural_best_params = search.best_params_
        else:
            tuned_models[name] = search.best_estimator_

        best_index = search.best_index_
        search_summaries[name] = {
            "search_grid": {
                key.replace("classifier__", ""): values
                for key, values in parameter_grid.items()
            },
            "best_params": {
                key.replace("classifier__", ""): value
                for key, value in search.best_params_.items()
            },
            "best_cv_f1": float(search.best_score_),
            "mean_train_cv_f1": float(
                search.cv_results_["mean_train_score"][best_index]
            ),
        }

        validation_probabilities = search.predict_proba(X_validation)[:, 1]
        validation_predictions = search.predict(X_validation)
        validation_metrics[name] = calculate_metrics(
            y_validation, validation_predictions, validation_probabilities
        )

    train_losses = []
    validation_losses = []
    train_f1 = []
    validation_f1 = []
    X_train_processed = preprocessor.fit_transform(X_train)
    X_validation_processed = preprocessor.transform(X_validation)

    if neural_best_params is None:
        raise RuntimeError("Neural-network grid search did not return selected parameters.")
    mlp = MLPClassifier(
        hidden_layer_sizes=neural_best_params["classifier__hidden_layer_sizes"],
        activation="relu",
        solver="adam",
        alpha=neural_best_params["classifier__alpha"],
        learning_rate_init=neural_best_params["classifier__learning_rate_init"],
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
                sample_weight=neural_sample_weight,
            )
        else:
            mlp.partial_fit(
                X_train_processed,
                y_train,
                sample_weight=neural_sample_weight,
            )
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
    validation_metrics["Neural Network"] = calculate_metrics(
        y_validation,
        neural_validation_predictions,
        neural_validation_probabilities,
    )
    search_summaries["Neural Network"].update({
        "architecture": list(neural_best_params["classifier__hidden_layer_sizes"]),
        "activation": "relu",
        "solver": "adam",
        "alpha": neural_best_params["classifier__alpha"],
        "learning_rate": neural_best_params["classifier__learning_rate_init"],
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "selected_epoch": best_epoch,
        "stopped_epoch": len(train_losses),
        "best_validation_f1": best_validation_f1,
        "selection": (
            "three-fold training CV for architecture/alpha/learning rate; "
            "validation F1 for epoch selection"
        ),
        "class_weighting": "balanced sample weights",
    })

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
    permutation = permutation_importance(
        random_forest,
        X_validation,
        y_validation,
        scoring="f1",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    feature_importance = pd.DataFrame(
        {
            "Feature": X_validation.columns,
            "Importance": permutation.importances_mean,
            "Importance Std": permutation.importances_std,
        }
    ).sort_values("Importance", ascending=False)
    feature_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    top_features = feature_importance.head(15).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(
        top_features["Feature"],
        top_features["Importance"],
        xerr=top_features["Importance Std"],
    )
    ax.set_xlabel("Mean decrease in validation F1 after permutation")
    ax.set_title("Validation Permutation Importance (Random Forest)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)

    test_results = {}
    roc_curves = {}
    for name, model in tuned_models.items():
        metrics, fpr, tpr = evaluate(name, model, X_test, y_test)
        test_results[name] = metrics
        roc_curves[name] = (fpr, tpr)

        joblib.dump(model, OUTPUT_DIR / f"{name.lower().replace(' ', '_')}.joblib")

    comparison = pd.DataFrame(test_results).T
    comparison.index.name = "Model"
    comparison = comparison.reset_index()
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
