# DS-471 Online Shopping Purchase Prediction

This project predicts whether an online shopping session will result in a purchase using the UCI Online Shoppers Purchasing Intention dataset.

## Project files

- `DS471_Project.ipynb`: End-to-end notebook
- `train_models.py`: Data preparation, tuning, training, and evaluation
- `online_shoppers_intention.csv`: Source dataset
- `requirements.txt`: Python dependencies
- `outputs/`: Evaluation metrics, plots, and saved models
- `build_submission_report.py`: Builds the report using the supplied course template

## Run the project

Install dependencies and train the models:

```powershell
python -m pip install -r requirements.txt
python train_models.py
```

Open the notebook:

```powershell
jupyter notebook DS471_Project.ipynb
```

## Build the template-based report

Place the instructor-provided `DS471 Project.docx` one directory above this project folder, then run:

```powershell
python build_submission_report.py
```

Or specify the template path:

```powershell
python build_submission_report.py --template "path\to\DS471 Project.docx"
```

The script saves the report into the specified template and keeps an original copy locally. Open the completed Word file and export it as PDF. Add your student/group details and GitHub URL before submitting. Do not commit reports containing personal information to a public repository.
