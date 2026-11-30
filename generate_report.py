from pathlib import Path

import nbformat as nbf


BASE_DIR = Path(__file__).resolve().parent


def create_notebook():
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    }

    notebook["cells"] = [
        nbf.v4.new_markdown_cell(
            "# DS-471 Machine Learning Project\n"
            "## Online Shopping Purchase Prediction\n\n"
            "**Problem:** Binary classification of whether an online shopping session "
            "results in a purchase (`Revenue`).\n\n"
            "**Dataset:** UCI Online Shoppers Purchasing Intention, 12,330 original "
            "sessions. Exact duplicates are checked and removed before splitting. "
            "The workflow uses a stratified training/validation/test split and keeps "
            "the test set out of model selection."
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Data preparation and feature definitions\n\n"
            "The pipeline removes exact duplicate records, engineers session-level "
            "engagement features, imputes missing values within each training fold, "
            "log-transforms strongly right-skewed nonnegative counts/durations and "
            "`PageValues`, and standardizes numeric inputs. Nominal IDs "
            "(`OperatingSystems`, `Browser`, `Region`, and `TrafficType`) are one-hot "
            "encoded rather than treated as ordered measurements. The target is "
            "excluded from preprocessing."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from train_models import load_and_engineer, feature_dictionary_frame\n\n"
            "df = load_and_engineer()\n"
            "print(f'Cleaned data shape (including target): {df.shape}')\n"
            "display(feature_dictionary_frame())\n"
            "with open('outputs/data_quality.json', encoding='utf-8') as file:\n"
            "    quality = json.load(file)\n"
            "display(pd.DataFrame([\n"
            "    {'Check': 'Original sessions', 'Result': quality['original_rows']},\n"
            "    {'Check': 'Exact duplicates removed', 'Result': quality['exact_duplicate_rows_removed']},\n"
            "    {'Check': 'Unique sessions after deduplication', 'Result': quality['rows_after_deduplication']},\n"
            "    {'Check': 'Missing values after deduplication', 'Result': quality['missing_values_after_deduplication']},\n"
            "]))"
        ),
        nbf.v4.new_markdown_cell(
            "### Data-quality decisions\n\n"
            "Duplicate rows are removed to prevent identical sessions from appearing "
            "in separate partitions. There are no missing values in the cleaned source "
            "data; fold-fitted imputers remain in the pipelines for robust future inputs. "
            "IQR screening is performed on training data only. Plausible long sessions "
            "and high `PageValues` are retained rather than deleted as if they were "
            "confirmed errors."
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Data splitting\n\n"
            "The cleaned data are split 60/20/20 using stratification. With 12,205 "
            "unique sessions, this retains 7,323 training rows for three-fold search "
            "and leaves 2,441 rows each for validation and final testing. Stratification "
            "keeps the minority purchase share comparable; validation is used for neural "
            "network epoch selection, while test data are reserved for final evaluation."
        ),
        nbf.v4.new_markdown_cell(
            "## 3–4. Model development, training, and optimization\n\n"
            "Logistic Regression is an interpretable linear baseline; Random Forest "
            "captures nonlinearities and interactions; the multilayer perceptron is "
            "the required neural model. Class imbalance is addressed with balanced "
            "class weights for Logistic Regression and Random Forest and balanced "
            "sample weights for the neural network. All three models use three-fold "
            "stratified cross-validation on training data, with F1 as the search score. "
            "The neural network's selected configuration is then monitored on the "
            "separate validation set for early stopping."
        ),
        nbf.v4.new_code_cell(
            "from train_models import train\n"
            "train()"
        ),
        nbf.v4.new_markdown_cell("### Training-only outlier screening"),
        nbf.v4.new_code_cell(
            "with open('outputs/data_quality.json', encoding='utf-8') as file:\n"
            "    quality = json.load(file)\n"
            "outlier_rows = [\n"
            "    {'Feature': name, 'Training IQR outliers retained': count}\n"
            "    for name, count in quality['training_iqr_outlier_counts_retained'].items()\n"
            "]\n"
            "display(pd.DataFrame(outlier_rows))"
        ),
        nbf.v4.new_markdown_cell("### Split sizes and purchase counts"),
        nbf.v4.new_code_cell(
            "split_summary = pd.read_csv('outputs/split_summary.csv')\n"
            "split_summary.assign(**{\n"
            "    'Purchase Rate': split_summary['Purchase Rate'].map(lambda x: f'{x:.2%}')\n"
            "})"
        ),
        nbf.v4.new_markdown_cell("### Exploratory analysis using training data only"),
        nbf.v4.new_code_cell(
            "display(Image(filename='outputs/target_distribution.png'))\n"
            "display(Image(filename='outputs/eda_patterns.png'))\n"
            "display(Image(filename='outputs/categorical_eda.png'))\n"
            "display(Image(filename='outputs/correlation_heatmap.png'))\n"
            "display(Image(filename='outputs/feature_importance.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "### Model choice and dataset-specific rationale\n\n"
            "The target is imbalanced, so F1, recall, and precision are considered "
            "alongside ROC-AUC and PR-AUC. Logistic Regression provides an interpretable "
            "baseline; Random Forest models nonlinear interactions; the multilayer "
            "perceptron tests a learned nonlinear decision boundary. For Random Forest, "
            "permutation importance is calculated on validation data and should be "
            "read as predictive association, not causation."
        ),
        nbf.v4.new_code_cell(
            "model_rationale = pd.DataFrame([\n"
            "    {'Model': 'Logistic Regression', 'Role': 'Interpretable linear baseline', 'Imbalance handling': 'class_weight=balanced'},\n"
            "    {'Model': 'Random Forest', 'Role': 'Nonlinear ensemble with interaction capacity', 'Imbalance handling': 'class_weight=balanced'},\n"
            "    {'Model': 'Neural Network', 'Role': 'Required multilayer perceptron for nonlinear patterns', 'Imbalance handling': 'balanced sample weights'},\n"
            "])\n"
            "display(model_rationale)"
        ),
        nbf.v4.new_markdown_cell("### Search grids and validation results"),
        nbf.v4.new_code_cell(
            "with open('outputs/search_summaries.json', encoding='utf-8') as file:\n"
            "    search_summary = json.load(file)\n"
            "with open('outputs/validation_metrics.json', encoding='utf-8') as file:\n"
            "    validation_summary = json.load(file)\n\n"
            "rows = []\n"
            "for name, details in search_summary.items():\n"
            "    grid = '; '.join(f'{key}: {values}' for key, values in details['search_grid'].items())\n"
            "    params = '; '.join(f'{key}={value}' for key, value in details['best_params'].items())\n"
            "    rows.append({\n"
            "        'Model': name,\n"
            "        'Search grid': grid,\n"
            "        'Selected settings': params,\n"
            "        'Mean training-fold F1': round(details['mean_train_cv_f1'], 4),\n"
            "        'Best CV F1': round(details['best_cv_f1'], 4),\n"
            "        'Validation F1': round(validation_summary[name]['f1'], 4),\n"
            "    })\n"
            "display(pd.DataFrame(rows))"
        ),
        nbf.v4.new_markdown_cell(
            "### Neural-network learning and overfitting check\n\n"
            "The dashed line marks the epoch selected by validation F1. Compare training "
            "and validation curves; the best epoch is restored after patience-based "
            "stopping. The CV training-versus-validation gap for each model should also "
            "be considered when judging fit."
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename='outputs/neural_network_learning_curves.png'))\n"
            "rf = search_summary['Random Forest']\n"
            "rf_gap = rf['mean_train_cv_f1'] - rf['best_cv_f1']\n"
            "print(f\"Random Forest training-fold minus CV F1 gap: {rf_gap:.4f}\")"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Final test evaluation\n\n"
            "The final comparison uses the held-out test set once, with the default "
            "0.5 decision threshold. F1 balances precision and recall; ROC-AUC measures "
            "ranking over thresholds; average precision (PR-AUC) is included because "
            "the purchase class is uncommon. Accuracy is not interpreted alone."
        ),
        nbf.v4.new_code_cell(
            "comparison = pd.read_csv('outputs/model_comparison.csv')\n"
            "comparison.round(4)"
        ),
        nbf.v4.new_code_cell(
            "for filename in [\n"
            "    'logistic_regression_confusion_matrix.png',\n"
            "    'random_forest_confusion_matrix.png',\n"
            "    'neural_network_confusion_matrix.png',\n"
            "]:\n"
            "    display(Image(filename=f'outputs/{filename}'))"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename='outputs/roc_curves.png'))"
        ),
        nbf.v4.new_code_cell(
            "print('Test set size:', int(split_summary.loc[split_summary['Set'] == 'Test', 'Rows'].iloc[0]))\n"
            "print('Positive test sessions:', int(split_summary.loc[split_summary['Set'] == 'Test', 'Purchases'].iloc[0]))\n"
            "print('One stratified split is not a measure of run-to-run uncertainty; interpret small score differences cautiously.')"
        ),
        nbf.v4.new_markdown_cell(
            "## Discussion\n\n"
            "Compare the models using the test metrics, validation results, CV fit gaps, "
            "and class-imbalance treatment. The neural network can have high precision "
            "but lower recall at the default threshold; this reflects its learned score "
            "distribution and threshold as well as model capacity, not proof that the "
            "architecture is inherently inferior. A single split does not establish that "
            "small F1 differences are statistically reliable. `PageValues` must also be "
            "available at prediction time to avoid target leakage."
        ),
        nbf.v4.new_markdown_cell(
            "## Conclusion\n\n"
            "Use the measured test results to identify the strongest model for this run, "
            "not as a guarantee of future performance. Further work should include "
            "repeated stratified evaluation, calibration, threshold selection based on "
            "business costs, and checking feature availability."
        ),
    ]

    nbf.write(notebook, BASE_DIR / "DS471_Project.ipynb")


if __name__ == "__main__":
    create_notebook()
    print("Created DS471_Project.ipynb")
