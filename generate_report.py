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
            "**Objective:** Predict whether an online shopping session resulted in a purchase.\n\n"
            "**Dataset:** UCI Online Shoppers Purchasing Intention. The source has 12,330 rows; "
            "125 exact duplicates are removed, leaving 12,205 unique sessions."
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Data Preparation and Exploration\n"
            "The binary target is `Revenue`. Numeric variables use median imputation and "
            "standardization; `Month`, `VisitorType`, and `Weekend` are encoded as categorical "
            "features. Exact duplicates are removed before the data split. The EDA plots are "
            "generated from the training set only, leaving validation and test data out of "
            "exploratory feature comparisons."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "import pandas as pd\n"
            "from train_models import load_and_engineer\n\n"
            "df = load_and_engineer()\n"
            "print(f'Cleaned shape: {df.shape}')\n"
            "display(df.drop(columns='Revenue').dtypes.rename('dtype').to_frame())\n"
            "display(df.drop(columns='Revenue').isna().sum().rename('missing values').to_frame())\n"
            "with open('outputs/data_quality.json', encoding='utf-8') as file:\n"
            "    display(pd.Series(json.load(file), name='Data quality'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Data Splitting\n"
            "A stratified 60/20/20 split separates training, validation, and test data. "
            "Stratification maintains the purchase proportion in each set. The test set is "
            "reserved for final evaluation and is not used for model selection."
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Model Development and Tuning\n"
            "The models are Logistic Regression, Random Forest, and a multilayer perceptron "
            "neural network. Logistic Regression and Random Forest use three-fold "
            "cross-validation on the training set with F1 as the selection metric. The neural "
            "network uses validation-F1 early stopping and restores its best epoch."
        ),
        nbf.v4.new_code_cell(
            "from train_models import train\n"
            "train()"
        ),
        nbf.v4.new_markdown_cell("### Data split sizes"),
        nbf.v4.new_code_cell(
            "split_summary = pd.read_csv('outputs/split_summary.csv')\n"
            "split_summary.assign(**{'Purchase Rate': split_summary['Purchase Rate'].map(lambda x: f'{x:.2%}')})"
        ),
        nbf.v4.new_markdown_cell("### Training-set exploration"),
        nbf.v4.new_code_cell(
            "from IPython.display import Image, display\n"
            "display(Image(filename='outputs/target_distribution.png'))\n"
            "display(Image(filename='outputs/eda_patterns.png'))\n"
            "display(Image(filename='outputs/feature_importance.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Hyperparameter and Validation Results\n"
            "The table reports training-fold and cross-validation F1 for the tuned traditional "
            "models, plus the validation F1 and selected epoch for the neural network."
        ),
        nbf.v4.new_code_cell(
            "with open('outputs/search_summaries.json', encoding='utf-8') as file:\n"
            "    search_summary = json.load(file)\n"
            "with open('outputs/validation_metrics.json', encoding='utf-8') as file:\n"
            "    validation_summary = json.load(file)\n\n"
            "rows = []\n"
            "for name, details in search_summary.items():\n"
            "    if 'best_params' in details:\n"
            "        settings = '; '.join(f'{key.replace(\"classifier__\", \"\")}={value}' "
            "for key, value in details['best_params'].items())\n"
            "        train_cv_f1 = f\"{details['mean_train_cv_f1']:.4f}\"\n"
            "        cv_f1 = f\"{details['best_cv_f1']:.4f}\"\n"
            "        selected_epoch = 'N/A'\n"
            "    else:\n"
            "        settings = (f\"architecture={details['architecture']}; activation={details['activation']}; \"\n"
            "                    f\"alpha={details['alpha']}; learning_rate={details['learning_rate']}; \"\n"
            "                    f\"early_stopping_patience={details['early_stopping_patience']}\")\n"
            "        train_cv_f1 = cv_f1 = 'N/A'\n"
            "        selected_epoch = details['selected_epoch']\n"
            "    rows.append({'Model': name, 'Selected settings': settings,\n"
            "                 'Mean train-fold F1': train_cv_f1, 'CV F1': cv_f1,\n"
            "                 'Validation F1': f\"{validation_summary[name]['f1']:.4f}\",\n"
            "                 'Selected epoch': selected_epoch})\n"
            "pd.DataFrame(rows)"
        ),
        nbf.v4.new_markdown_cell(
            "The neural-network curves are used to inspect convergence and overfitting. "
            "The dashed line identifies the epoch selected on validation F1."
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename='outputs/neural_network_learning_curves.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Final Test Evaluation\n"
            "Accuracy, precision, recall, F1, and ROC-AUC are reported on the held-out test set. "
            "F1 is emphasized because purchase sessions are the minority class."
        ),
        nbf.v4.new_code_cell(
            "comparison = pd.read_csv('outputs/model_comparison.csv')\n"
            "comparison.round(4)"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename='outputs/roc_curves.png'))\n"
            "display(Image(filename='outputs/random_forest_confusion_matrix.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "## Discussion\n"
            "Interpret the test metrics in light of the class imbalance. Check that every "
            "feature is available at prediction time, especially `PageValues`, before considering "
            "deployment. Do not select or tune a model using test-set results."
        ),
    ]

    nbf.write(notebook, BASE_DIR / "DS471_Project.ipynb")


if __name__ == "__main__":
    create_notebook()
    print("Created DS471_Project.ipynb")
