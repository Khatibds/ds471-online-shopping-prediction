from pathlib import Path
import argparse
import json
import shutil

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DEFAULT_TEMPLATE_PATH = PROJECT_DIR.parent / "DS471 Project.docx"
BACKUP_PATH = PROJECT_DIR / "DS471_Assignment_Template_Original.docx"


def read_json(name):
    with (OUTPUT_DIR / name).open(encoding="utf-8") as file:
        return json.load(file)


def add_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def format_table(table, header=True):
    table.style = "Table Grid"
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = 1
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(1)
                for run in paragraph.runs:
                    run.font.size = Pt(8.5)
            if header and row_index == 0:
                add_shading(cell, "1F4E78")
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)


def add_table(document, headers, rows):
    table = document.add_table(rows=1, cols=len(headers))
    for index, value in enumerate(headers):
        table.rows[0].cells[index].text = str(value)
    for row_values in rows:
        row = table.add_row()
        for index, value in enumerate(row_values):
            row.cells[index].text = str(value)
    format_table(table)
    document.add_paragraph()
    return table


def add_figure(document, filename, caption, width=6.1):
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required report figure not found: {path}")
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    caption_paragraph = document.add_paragraph(caption)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in caption_paragraph.runs:
        run.italic = True
        run.font.size = Pt(9)


def remove_assignment_body(document):
    body = document._element.body
    children = list(body)
    section_break_index = None
    for index, child in enumerate(children):
        if child.tag == qn("w:p") and child.find(".//" + qn("w:sectPr")) is not None:
            section_break_index = index
    if section_break_index is None:
        raise ValueError("The supplied document's cover-page section break was not found.")

    for child in children[section_break_index + 1 :]:
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def build_report(template_path):
    template_path = Path(template_path).expanduser().resolve()
    if not template_path.exists():
        raise FileNotFoundError(f"Provided assignment template not found: {template_path}")
    if not BACKUP_PATH.exists():
        shutil.copy2(template_path, BACKUP_PATH)

    quality = read_json("data_quality.json")
    search = read_json("search_summaries.json")
    validation = read_json("validation_metrics.json")
    comparison = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
    splits = pd.read_csv(OUTPUT_DIR / "split_summary.csv")
    training_purchase_rate = float(
        splits.loc[splits["Set"] == "Training", "Purchase Rate"].iloc[0]
    )

    document = Document(template_path)
    remove_assignment_body(document)

    title = document.add_heading("DS-471 Machine Learning Project Report", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Online Shopping Purchase Prediction")
    run.bold = True
    run.font.size = Pt(16)
    document.add_paragraph(
        "Dataset: UCI Online Shoppers Purchasing Intention | "
        "Task: Binary classification | Target: Revenue"
    )
    document.add_paragraph(
        "Student name(s): ______________________________    "
        "Student ID(s): ______________________________"
    )
    document.add_paragraph(
        "CRN: ____________________    Group members: ____________________"
    )
    document.add_paragraph(
        "GitHub repository: https://github.com/Khatibds/ds471-online-shopping-prediction"
    )

    document.add_heading("1. Introduction", level=1)
    document.add_paragraph(
        "Online retailers can use session-level behavior to estimate whether a visitor is likely "
        "to complete a purchase. This project develops classifiers for the Revenue outcome in the "
        "UCI Online Shoppers Purchasing Intention dataset (Sakar & Kastro, 2018). The dataset's "
        "associated study examines neural approaches to the same prediction problem (Sakar et al., "
        "2019). The goal is to compare interpretable linear classification, an ensemble of decision "
        "trees, and the mandatory neural network. "
        "Because purchase sessions are the minority class, model comparison emphasizes F1 and "
        "ROC-AUC alongside accuracy, precision, and recall."
    )

    document.add_heading("2. Stage 1: Data Cleaning, Preparation and Exploration", level=1)
    document.add_paragraph(
        f"The source dataset has {quality['original_rows']:,} sessions and 18 columns: 17 input "
        "features and the binary Revenue target. It includes page counts and durations, bounce "
        "and exit rates, page values, special-day proximity, month, operating system, browser, "
        "region, traffic type, visitor type, and weekend status."
    )
    document.add_paragraph(
        f"Data-quality checks found {quality['exact_duplicate_rows_removed']} exact duplicate rows, "
        f"which were removed before splitting. The cleaned dataset contains "
        f"{quality['rows_after_deduplication']:,} unique sessions and "
        f"{quality['missing_values_after_deduplication']} missing values. The observed data did "
        "not require imputation; median and most-frequent imputers remain in the fitted pipelines "
        "so any missing values in future inputs are handled consistently."
    )
    document.add_paragraph(
        f"The training partition is imbalanced, with purchases representing "
        f"{training_purchase_rate:.2%} of training sessions. "
        "Exact duplicates were removed because repeated identical observations can otherwise "
        "inflate performance if copies land in different splits."
    )
    document.add_paragraph(
        "Month, VisitorType, and Weekend are categorical/binary inputs. Categorical variables use "
        "one-hot encoding; numeric variables use median imputation and standardization. Scaling "
        "supports Logistic Regression and the neural network. Random Forest does not require "
        "scaling, but the common pipeline keeps preprocessing controlled and reproducible."
    )
    document.add_paragraph(
        "Four features were engineered: TotalPages, TotalDuration, ProductDurationPerPage "
        "(defined as zero when no product page was viewed), and HasPageValue. Training-set IQR "
        "screening found "
        f"{quality['training_iqr_outlier_counts_retained']['Administrative_Duration']:,} outliers in "
        "Administrative_Duration, "
        f"{quality['training_iqr_outlier_counts_retained']['ProductRelated_Duration']:,} in "
        "ProductRelated_Duration, and "
        f"{quality['training_iqr_outlier_counts_retained']['PageValues']:,} in PageValues. These values "
        "were retained: they are plausible long or high-value sessions rather than confirmed data "
        "errors, and deleting them could discard useful purchase behavior."
    )
    add_figure(
        document,
        "target_distribution.png",
        "Figure 1. Purchase target distribution in the training partition.",
        width=4.8,
    )
    add_figure(
        document,
        "eda_patterns.png",
        "Figure 2. Page values, exit rates, and purchase rate by month.",
    )
    document.add_paragraph(
        "Training-set exploration shows an association between purchase outcome and PageValues, with "
        "differences also visible for ExitRates and purchase rate by month. The Random Forest's "
        "training-fitted impurity importance ranks PageValues, HasPageValue, ExitRates, and product "
        "engagement measures highly. These are associations, not causal effects. PageValues "
        "should be checked for availability at prediction time to avoid target leakage in a real "
        "deployment."
    )
    add_figure(
        document,
        "feature_importance.png",
        "Figure 3. Top Random Forest impurity-based feature importances, estimated from training data.",
    )

    document.add_heading("3. Stage 2: Data Splitting", level=1)
    document.add_paragraph(
        "A stratified 60/20/20 split was used for training, validation, and test. Stratification "
        "keeps the minority purchase rate similar across the sets. This leaves enough data for "
        "training and cross-validation while reserving independent validation and final test sets. "
        "The test set was not used for hyperparameter selection."
    )
    split_rows = [
        [
            row["Set"],
            f"{int(row['Rows']):,}",
            f"{row['Purchase Rate']:.2%}",
        ]
        for _, row in splits.iterrows()
    ]
    add_table(document, ["Set", "Sessions", "Purchase Rate"], split_rows)

    document.add_heading("4. Stage 3: Model Selection and Development", level=1)
    document.add_paragraph(
        "Logistic Regression is used as an interpretable linear baseline. Random Forest can model "
        "nonlinear effects and interactions without assuming a linear decision boundary. The "
        "64-32 multilayer perceptron is the required neural network and can represent nonlinear "
        "relationships. The models and preprocessing use scikit-learn (Pedregosa et al., 2011). "
        "Class weighting is used for the traditional classifiers to reduce the majority-class bias."
    )

    document.add_heading("5. Stage 4: Training and Hyperparameter Optimization", level=1)
    document.add_paragraph(
        "Logistic Regression and Random Forest were tuned with a grid search and three-fold "
        "stratified cross-validation on the training set, using F1 as the selection metric. "
        "Selected settings and scores are shown below."
    )
    hyper_rows = []
    for model_name in ["Logistic Regression", "Random Forest"]:
        result = search[model_name]
        params = result["best_params"]
        readable = "; ".join(
            f"{key.replace('classifier__', '')}={value}" for key, value in params.items()
        )
        hyper_rows.append(
            [
                model_name,
                readable,
                f"{result['mean_train_cv_f1']:.4f}",
                f"{result['best_cv_f1']:.4f}",
                f"{validation[model_name]['f1']:.4f}",
            ]
        )
    nn = search["Neural Network"]
    hyper_rows.append(
        [
            "Neural Network",
            "64-32 units; ReLU; Adam; alpha=0.001; learning rate=0.001; "
            f"selected epoch={nn['selected_epoch']} (patience={nn['early_stopping_patience']})",
            "N/A",
            "N/A",
            f"{validation['Neural Network']['f1']:.4f}",
        ]
    )
    add_table(
        document,
        [
            "Model",
            "Selected settings",
            "Mean training-fold F1",
            "Best CV F1",
            "Validation F1",
        ],
        hyper_rows,
    )
    document.add_paragraph(
        f"The neural network was trained for up to {nn['max_epochs']} epochs. Validation F1 "
        f"selected epoch {nn['selected_epoch']}; training stopped at epoch {nn['stopped_epoch']} "
        f"after {nn['early_stopping_patience']} epochs without a better validation F1, and the best validation weights were "
        "restored. The curves show training loss continuing to fall while validation loss flattens "
        "and training F1 separating from validation F1, indicating overfitting after the selected "
        "epoch. Early stopping limits this effect."
    )
    add_figure(
        document,
        "neural_network_learning_curves.png",
        "Figure 4. Neural-network training/validation loss and F1 by epoch; dashed line marks the selected epoch.",
    )
    document.add_paragraph(
        "Random Forest has a large mean training-fold versus cross-validation F1 gap, indicating "
        "that fully grown trees fit training folds very closely. Its validation and test F1 are "
        "closer to each other, but additional depth/leaf-size regularization and repeated "
        "cross-validation would be appropriate before deployment."
    )

    document.add_heading("6. Stage 5: Final Evaluation and Model Comparison", level=1)
    document.add_paragraph(
        "The final models were evaluated once on the held-out test set. F1 balances precision and "
        "recall for the minority purchase class; ROC-AUC measures ranking quality over thresholds. "
        "Accuracy is included but should not be interpreted alone because most sessions do not "
        "result in purchases."
    )
    metric_headers = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    metric_rows = [
        [
            row["Model"],
            f"{row['accuracy']:.4f}",
            f"{row['precision']:.4f}",
            f"{row['recall']:.4f}",
            f"{row['f1']:.4f}",
            f"{row['roc_auc']:.4f}",
        ]
        for _, row in comparison.iterrows()
    ]
    add_table(document, metric_headers, metric_rows)
    add_figure(
        document,
        "roc_curves.png",
        "Figure 5. ROC curves on the held-out test set.",
        width=5.8,
    )
    add_figure(
        document,
        "random_forest_confusion_matrix.png",
        "Figure 6. Random Forest test confusion matrix.",
        width=4.8,
    )

    best = comparison.loc[comparison["f1"].idxmax()]
    logistic = comparison.loc[comparison["Model"] == "Logistic Regression"].iloc[0]
    neural = comparison.loc[comparison["Model"] == "Neural Network"].iloc[0]
    document.add_heading("7. Discussion", level=1)
    document.add_paragraph(
        f"Random Forest achieved the highest test F1 ({best['f1']:.4f}) and ROC-AUC "
        f"({best['roc_auc']:.4f}), making it the strongest overall model in this experiment. "
        f"Logistic Regression obtained the highest recall ({logistic['recall']:.4f}), which may "
        "be preferable when missing a likely purchase is especially costly. The Neural Network "
        f"achieved precision {neural['precision']:.4f}, but its recall and F1 were lower than "
        "Random Forest at the default decision threshold."
    )
    document.add_paragraph(
        "The findings are limited by the single random split, the historical dataset, use of a "
        "default 0.5 probability threshold, and the possible prediction-time availability of "
        "PageValues. Before practical deployment, verify feature timing, assess calibration, "
        "choose a threshold based on business costs, and evaluate on newer data."
    )

    document.add_heading("8. Conclusion and Future Work", level=1)
    document.add_paragraph(
        "The project completed data cleaning, exploratory analysis, stratified splitting, feature "
        "engineering, development of three classifiers, hyperparameter optimization, neural-network "
        "learning-curve analysis, and independent test evaluation. Random Forest is the best "
        "performer by test F1 and ROC-AUC in this run; Logistic Regression provides the highest "
        "recall. Future work should further regularize Random Forest, assess repeated splits, "
        "calibrate probabilities, tune a business-relevant threshold, and verify feature availability."
    )

    document.add_heading("References and Project Materials", level=1)
    document.add_paragraph(
        "Sakar, C., & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset]. "
        "UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q"
    )
    document.add_paragraph(
        "Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction "
        "of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent "
        "neural networks. Neural Computing and Applications, 31, 6893-6908. "
        "https://doi.org/10.1007/s00521-018-3523-0"
    )
    document.add_paragraph(
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., "
        "Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., VanderPlas, J., Passos, A., "
        "Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: "
        "Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830. "
        "https://www.jmlr.org/papers/v12/pedregosa11a.html"
    )
    document.add_paragraph(
        "Code, notebook, dataset, and generated figures are available at "
        "https://github.com/Khatibds/ds471-online-shopping-prediction."
    )

    document.save(template_path)
    print(f"Saved completed report into provided template: {template_path}")
    print(f"Original template backup: {BACKUP_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the report inside the supplied DS-471 assignment template."
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE_PATH,
        help="Path to the supplied Word template (defaults to the parent folder).",
    )
    build_report(parser.parse_args().template)
