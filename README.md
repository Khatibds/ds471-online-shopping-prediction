# DS-471 Online Shopping Purchase Prediction

This project predicts whether an online shopping session will result in a purchase using the UCI Online Shoppers Purchasing Intention dataset.

## Project files

- `DS471_Project.ipynb`: End-to-end notebook
- `train_models.py`: Data preparation, tuning, training, and evaluation
- `online_shoppers_intention.csv`: Source dataset
- `requirements.txt`: Python dependencies
- `outputs/`: Evaluation metrics, plots, and saved models
- `build_submission_report.py`: Builds the report using the supplied course template

## Dataset citation

Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

Related study: Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019).
Real-time prediction of online shoppers' purchasing intention using multilayer perceptron
and LSTM recurrent neural networks. *Neural Computing and Applications, 31*, 6893-6908.
https://doi.org/10.1007/s00521-018-3523-0

## Held-out test results

Results from the stratified test split (2,441 sessions, including 382 purchases):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8693 | 0.5580 | 0.7932 | 0.6551 | 0.9180 | 0.6837 |
| Random Forest | 0.8718 | 0.5619 | 0.8194 | 0.6667 | 0.9263 | 0.7320 |
| Neural Network | 0.8685 | 0.5540 | 0.8194 | 0.6610 | 0.9163 | 0.6943 |

Random Forest had the highest F1, ROC-AUC, and PR-AUC on this split. Since the purchase
class is the minority, PR-AUC and recall complement accuracy. These results come from one
held-out split and should not be interpreted as evidence of statistical significance.

## Run the project

Install dependencies and run the complete modeling pipeline. This regenerates files in
`outputs/`:

```powershell
python -m pip install -r requirements.txt
python train_models.py
```

Open the notebook:

```powershell
jupyter notebook DS471_Project.ipynb
```

## Build the template-based report

Make a working copy of the filled course cover/template, then pass that copy to the
builder. The builder preserves the first-page cover, removes the assignment-instruction
pages, and writes the report into the specified Word document:

```powershell
python build_submission_report.py --template "path\to\working-template.docx"
```

Open the completed Word document in Word and export it as PDF. Keep the report files
out of the public repository because they contain student information.

