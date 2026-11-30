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

from train_models import feature_dictionary_frame


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DEFAULT_TEMPLATE_PATH = PROJECT_DIR / "DS471 Project 1.docx"
BACKUP_PATH = PROJECT_DIR / "DS471_Project_PreRevision.docx"


def read_json(name):
    with (OUTPUT_DIR / name).open(encoding="utf-8") as file:
        return json.load(file)


def add_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def format_table(table, header=True, font_size=8.5):
    table.style = "Table Grid"
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = 1
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(1)
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
            if header and row_index == 0:
                add_shading(cell, "1F4E78")
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)


def add_table(document, headers, rows, font_size=8.5):
    table = document.add_table(rows=1, cols=len(headers))
    for index, value in enumerate(headers):
        table.rows[0].cells[index].text = str(value)
    for row_values in rows:
        row = table.add_row()
        for index, value in enumerate(row_values):
            row.cells[index].text = str(value)
    format_table(table, font_size=font_size)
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
    for text_node in body.iter(qn("w:t")):
        if (text_node.text or "").startswith(
            "[Total Mark for this Assignment is "
        ):
            text_node.text = ""

    children = list(body)
    section_break_index = None
    for index, child in enumerate(children):
        if child.tag == qn("w:p") and child.find(".//" + qn("w:sectPr")) is not None:
            section_break_index = index
            break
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
        "Problem type: supervised binary classification. The target is Revenue "
        "(purchase/no purchase). GitHub repository: "
        "https://github.com/Khatibds/ds471-online-shopping-prediction."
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
        "ROC-AUC and PR-AUC alongside accuracy, precision, and recall. Code, notebook, data, and "
        "reproducibility files are available at "
        "https://github.com/Khatibds/ds471-online-shopping-prediction."
    )

    document.add_heading("2. Stage 1: Data Cleaning, Preparation and Exploration", level=1)
    document.add_paragraph(
        f"The source dataset has {quality['original_rows']:,} sessions and 18 columns: 17 input "
        "features and the binary Revenue target. It includes page counts and durations, bounce "
        "and exit rates, page values, special-day proximity, month, operating system, browser, "
        "region, traffic type, visitor type, and weekend status."
    )
    document.add_paragraph(
        "The feature table lists the source variables, engineered features, their data types, "
        "and their meanings."
    )
    feature_rows = [
        [
            f"{row['Feature']} ({row['Type']})",
            row["Meaning"],
        ]
        for _, row in feature_dictionary_frame().iterrows()
    ]
    add_table(
        document,
        ["Feature and type", "Meaning"],
        feature_rows,
        font_size=7.8,
    )
    document.add_paragraph(
        f"Data-quality checks found {quality['exact_duplicate_rows_removed']} exact duplicate rows, "
        f"which were removed before splitting. The cleaned dataset contains "
        f"{quality['rows_after_deduplication']:,} unique sessions and "
        f"{quality['missing_values_after_deduplication']} missing values. The observed data did "
        "not require imputation; median and most-frequent imputers remain in the fitted pipelines "
        "so any missing values in future inputs are handled consistently."
    )
    quality_rows = [
        [
            "Exact duplicates",
            f"{quality['exact_duplicate_rows_removed']:,} rows",
            "Removed before splitting",
            "Prevents identical sessions from crossing partitions.",
        ],
        [
            "Missing values",
            f"{quality['missing_values_after_deduplication']:,} cells",
            "No observed values imputed; fold-fitted imputers retained",
            "The source has no missing values, but the pipeline handles future missing inputs.",
        ],
        [
            "Integer-coded nominal inputs",
            "OperatingSystems, Browser, Region, TrafficType",
            "One-hot encoded",
            "Numeric scaling would imply an artificial order between category IDs.",
        ],
        [
            "Right-skewed nonnegative inputs",
            "Counts, durations, PageValues",
            "Log1p transform, then standardize",
            "Reduces skew while retaining valid zero values.",
        ],
    ]
    add_table(
        document,
        ["Issue", "Evidence", "Action", "Rationale"],
        quality_rows,
        font_size=7.5,
    )
    document.add_paragraph(
        f"The training partition is imbalanced, with purchases representing "
        f"{training_purchase_rate:.2%} of training sessions. "
        "Exact duplicates were removed because repeated identical observations can otherwise "
        "inflate performance if copies land in different splits."
    )
    document.add_paragraph(
        "Month, VisitorType, Weekend, OperatingSystems, Browser, Region, and TrafficType are "
        "one-hot encoded. Nonnegative counts, durations, PageValues, and engineered duration/count "
        "features use log1p before standardization. Remaining numeric features use median imputation "
        "and standardization. All transformations are fitted within each training fold."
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
        "Figure 2. log1p(PageValues), exit rates, and purchase rate by month.",
        width=5.2,
    )
    add_figure(
        document,
        "categorical_eda.png",
        "Figure 3. Purchase rates by visitor type, weekend status, and special-day proximity.",
        width=5.2,
    )
    add_figure(
        document,
        "correlation_heatmap.png",
        "Figure 4. Correlations among numeric training-set features; coded categories are excluded.",
        width=5.5,
    )
    document.add_paragraph(
        "Training-set exploration compares purchase behavior across the target, PageValues, ExitRates, "
        "month, visitor type, weekend status, and special-day proximity. The feature-importance plot "
        "uses permutation on the validation set rather than impurity importance; values represent "
        "changes in F1 when an input is shuffled. They are predictive associations, not causal effects. "
        "PageValues should be checked for availability at prediction time to avoid target leakage."
    )
    add_figure(
        document,
        "feature_importance.png",
        "Figure 5. Random Forest validation permutation importance with repeat-to-repeat variation.",
        width=5.2,
    )

    document.add_heading("3. Stage 2: Data Splitting", level=1)
    document.add_paragraph(
        "A stratified 60/20/20 split was used. With 12,205 unique sessions, this provides 7,323 "
        "training rows for three-fold search and 2,441 rows each for validation and final testing. "
        "Stratification keeps the minority purchase share comparable across partitions. Validation "
        "supports neural-network epoch selection; the test set is reserved for one final evaluation."
    )
    split_rows = [
        [
            row["Set"],
            f"{int(row['Rows']):,}",
            f"{int(row['Purchases']):,}",
            f"{int(row['Non-purchases']):,}",
            f"{row['Purchase Rate']:.2%}",
        ]
        for _, row in splits.iterrows()
    ]
    add_table(
        document,
        ["Set", "Sessions", "Purchases", "Non-purchases", "Purchase rate"],
        split_rows,
    )

    document.add_heading("4. Stage 3: Model Selection and Development", level=1)
    document.add_paragraph(
        "Three complementary classifiers were selected. The purchase class is about 15.6% of "
        "sessions, so all models use balanced training weights; model choice also considers "
        "minority-class F1 and precision/recall, not accuracy alone. The implementations use "
        "scikit-learn (Pedregosa et al., 2011)."
    )
    model_rows = [
        [
            "Logistic Regression",
            "Interpretable linear baseline; tests whether transformed session metrics have useful additive signal.",
            "class_weight=balanced",
        ],
        [
            "Random Forest",
            "Captures nonlinear effects and interactions; useful when purchase behavior is not linearly separable.",
            "class_weight=balanced",
        ],
        [
            "Neural Network (MLP)",
            "Required nonlinear model; two candidate architectures are compared using training-fold cross-validation.",
            "Balanced sample weights",
        ],
    ]
    add_table(
        document,
        ["Model", "Dataset-specific rationale", "Imbalance treatment"],
        model_rows,
        font_size=8.0,
    )
    document.add_paragraph(
        "The selected MLP layer sizes are a compact candidate architecture rather than a claim that "
        "this is the only suitable network. Architecture, regularization strength, and learning rate "
        "are selected by the same training-only cross-validation procedure."
    )

    document.add_heading("5. Stage 4: Training and Hyperparameter Optimization", level=1)
    document.add_paragraph(
        "All three models were selected using three-fold stratified cross-validation on the "
        "training set, with F1 as the selection metric. The tested search ranges and winning "
        "settings are shown first; validation F1 and training-CV gaps are reported separately."
    )
    grid_rows = []
    fit_rows = []
    for model_name, result in search.items():
        grid = "; ".join(
            f"{key} in {values}"
            for key, values in result["search_grid"].items()
        )
        params = "; ".join(
            f"{key}={value}" for key, value in result["best_params"].items()
        )
        gap = result["mean_train_cv_f1"] - result["best_cv_f1"]
        if gap >= 0.15:
            fit_note = "Large training-CV gap; overfit signal"
        elif gap >= 0.08:
            fit_note = "Moderate training-CV gap; inspect curves"
        else:
            fit_note = "Small training-CV gap"
        grid_rows.append([model_name, grid, params])
        fit_rows.append([
            model_name,
            f"{result['mean_train_cv_f1']:.4f}",
            f"{result['best_cv_f1']:.4f}",
            f"{validation[model_name]['f1']:.4f}",
            f"{gap:.4f}",
            fit_note,
        ])
    nn = search["Neural Network"]
    add_table(
        document,
        ["Model", "Parameters explored (training CV)", "Winning settings"],
        grid_rows,
        font_size=7.6,
    )
    add_table(
        document,
        [
            "Model",
            "Mean training-fold F1",
            "Best CV F1",
            "Validation F1",
            "Gap",
            "Fit assessment",
        ],
        fit_rows,
        font_size=7.8,
    )
    document.add_paragraph(
        f"The MLP grid selected architecture {nn['architecture']}, alpha={nn['alpha']}, and "
        f"learning rate={nn['learning_rate']}. The selected MLP was then trained for up to "
        f"{nn['max_epochs']} epochs with balanced sample weights. Validation F1 "
        f"selected epoch {nn['selected_epoch']}; training stopped at epoch {nn['stopped_epoch']} "
        f"after {nn['early_stopping_patience']} epochs without a better validation F1, and the best validation weights were "
        "restored. The curves show training loss continuing to fall while validation loss flattens "
        "and training F1 separating from validation F1, indicating overfitting after the selected "
        "epoch. Early stopping limits this effect."
    )
    add_figure(
        document,
        "neural_network_learning_curves.png",
        "Figure 6. Neural-network training/validation loss and F1 by epoch; dashed line marks the selected epoch.",
        width=5.2,
    )
    rf_search = search["Random Forest"]
    rf_gap = rf_search["mean_train_cv_f1"] - rf_search["best_cv_f1"]
    document.add_paragraph(
        f"The Random Forest search was constrained to depths {rf_search['search_grid']['max_depth']} "
        f"and minimum leaf sizes {rf_search['search_grid']['min_samples_leaf']} to limit the "
        f"previously observed overfit. Its remaining training-CV F1 gap is {rf_gap:.4f}; this is "
        "reported as a fit diagnostic rather than hidden by test-set tuning. Further repeated "
        "cross-validation would be needed to assess stability."
    )

    document.add_heading("6. Stage 5: Final Evaluation and Model Comparison", level=1)
    document.add_paragraph(
        "The final models were evaluated once on the held-out test set. F1 balances precision and "
        "recall for the minority purchase class; ROC-AUC measures ranking over thresholds, and "
        "average precision (PR-AUC) is included because purchases are uncommon. All models use "
        "the same default 0.5 threshold. Accuracy is not interpreted alone."
    )
    metric_headers = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC",
    ]
    metric_rows = [
        [
            row["Model"],
            f"{row['accuracy']:.4f}",
            f"{row['precision']:.4f}",
            f"{row['recall']:.4f}",
            f"{row['f1']:.4f}",
            f"{row['roc_auc']:.4f}",
            f"{row['pr_auc']:.4f}",
        ]
        for _, row in comparison.iterrows()
    ]
    add_table(document, metric_headers, metric_rows, font_size=7.8)
    add_figure(
        document,
        "roc_curves.png",
        "Figure 7. ROC curves on the held-out test set.",
        width=4.8,
    )
    for model_name, filename, figure_number in [
        ("Logistic Regression", "logistic_regression_confusion_matrix.png", 8),
        ("Random Forest", "random_forest_confusion_matrix.png", 9),
        ("Neural Network", "neural_network_confusion_matrix.png", 10),
    ]:
        add_figure(
            document,
            filename,
            f"Figure {figure_number}. {model_name} confusion matrix on the held-out test set.",
            width=3.4,
        )

    best = comparison.loc[comparison["f1"].idxmax()]
    logistic = comparison.loc[comparison["Model"] == "Logistic Regression"].iloc[0]
    random_forest = comparison.loc[comparison["Model"] == "Random Forest"].iloc[0]
    neural = comparison.loc[comparison["Model"] == "Neural Network"].iloc[0]
    best_roc = comparison.loc[comparison["roc_auc"].idxmax()]
    best_pr = comparison.loc[comparison["pr_auc"].idxmax()]
    test_positives = int(
        splits.loc[splits["Set"] == "Test", "Purchases"].iloc[0]
    )
    document.add_heading("7. Discussion", level=1)
    document.add_paragraph(
        f"{best['Model']} had the highest test F1 ({best['f1']:.4f}); "
        f"{best_roc['Model']} had the highest ROC-AUC ({best_roc['roc_auc']:.4f}) and "
        f"{best_pr['Model']} had the highest PR-AUC ({best_pr['pr_auc']:.4f}). "
        f"The Neural Network matched Random Forest recall ({neural['recall']:.4f}) but had "
        f"lower precision ({neural['precision']:.4f} vs. {random_forest['precision']:.4f}), "
        f"leaving its F1 lower by {random_forest['f1'] - neural['f1']:.4f}. "
        "With 382 test purchases and one held-out split, this small gap may reflect sampling "
        "variability, model capacity, or score distributions at the shared 0.5 threshold; it "
        "does not establish that the neural network is inherently inferior. Class weighting "
        "and training-only hyperparameter selection were used, but repeated stratified "
        "evaluation and threshold tuning are needed before drawing that conclusion."
    )
    document.add_paragraph(
        f"The test partition contains {test_positives} purchases. The F1 differences are "
        f"{random_forest['f1'] - logistic['f1']:+.4f} for Random Forest versus Logistic "
        f"Regression and {random_forest['f1'] - neural['f1']:+.4f} versus the Neural Network. "
        "Because evaluation uses one held-out split and no confidence intervals, these gaps "
        "do not establish statistical superiority. Logistic Regression remains a simpler, "
        "interpretable alternative; Random Forest has the strongest ranking metrics in this run."
    )
    document.add_paragraph(
        "Limitations include the historical single-dataset sample, a single train/validation/test "
        "split, the default 0.5 threshold, and the possible prediction-time unavailability of "
        "PageValues. Before deployment, verify feature timing, assess calibration and threshold "
        "costs, and evaluate on newer data and repeated stratified splits."
    )

    document.add_heading("8. Conclusion and Future Work", level=1)
    document.add_paragraph(
        f"The best model by test F1 in this run was {best['Model']} ({best['f1']:.4f}); "
        f"{best_roc['Model']} provided the highest ROC-AUC ({best_roc['roc_auc']:.4f}) and "
        f"{best_pr['Model']} provided the highest PR-AUC ({best_pr['pr_auc']:.4f}). "
        "The class-weighted MLP provides a distinct "
        f"precision/recall trade-off (F1 {neural['f1']:.4f}), while Logistic Regression remains "
        f"the interpretable baseline (F1 {logistic['f1']:.4f}). Results are specific to this split. "
        "Future work should use repeated evaluation, probability calibration, and business-cost "
        "threshold selection."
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
    print(f"Pre-revision backup: {BACKUP_PATH}")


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
