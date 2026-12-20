# Penguin Species Classification Using Machine Learning

A beginner-friendly Python project that predicts a penguin's species from physical measurements, island and sex. It demonstrates a complete supervised classification workflow, from understanding a real CSV to saving a trained model and validating new predictions.

## Run the Streamlit app

Open PowerShell and run these commands using the existing project environment.

```powershell
Set-Location 'D:\Anurag Project\penguin-species-classification'
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Pick a training example or adjust the island, sex and four measurements. The illustration and vote percentages update automatically. Press Ctrl+C in PowerShell to stop the app. For a fresh checkout, install the requirements using the Windows instructions below. The app reads the CSV and saved model directly.

## Problem statement

Given a penguin's recorded features, classify it as Adelie, Chinstrap or Gentoo. The goal is to compare six classical machine learning algorithms using consistent preprocessing and the same held-out test records.

## Dataset

The file `dataset/penguins.csv` is an unchanged copy of the supplied `Penguin Species Prediction Dataset.csv`. It contains 1,000 rows, seven columns, and three target classes (461 Adelie, 251 Chinstrap and 288 Gentoo). Each numeric feature and `sex` has 10 missing entries. No exact duplicates were found.

| Column | Meaning | Type |
|---|---|---|
| `species` | Species to predict | Target (categorical) |
| `island` | Recorded island | Categorical |
| `culmen_length_mm` | Bill length, in mm | Numerical |
| `culmen_depth_mm` | Bill depth, in mm | Numerical |
| `flipper_length_mm` | Flipper length, in mm | Numerical |
| `body_mass_g` | Body mass, in g | Numerical |
| `sex` | Recorded sex | Categorical |

If the CSV needs to be restored, copy the original dataset into `dataset/` and name the copy `penguins.csv`. Preserve the original column names and contents.

## Technologies

Python 3.11, Jupyter Notebook, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn and Joblib.

## Project structure

```text
penguin-species-classification/
├── dataset/
│   └── penguins.csv
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda_and_visualization.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation_and_prediction.ipynb
├── models/
│   └── penguin_classifier.pkl
├── README.md
├── requirements.txt
└── .gitignore
```

The local `.venv/`, `.tmp/` and `.artifacts/` directories are ignored by Git. Notebooks 03 and 04 generate small intermediate Joblib files in `.artifacts/` so later notebooks can run in fresh kernels. Notebook 05 generates the final model.

## Machine learning workflow

1. Inspect the data types, missing values, duplicates and class balance.
2. Visualize relationships between features and species.
3. Remove exact duplicates and missing target labels, then perform an 80:20 stratified train-test split with `random_state=42`.
4. Fit median imputation, most-frequent imputation, one-hot encoding and appropriate scaling on training data inside each model's pipeline.
5. Train six classifiers using the identical training partition.
6. Compare the classifiers on the same test partition and select by macro F1-score, using accuracy to break ties.
7. Validate new measurements, predict species and save the fitted pipeline using Joblib.

## Algorithms implemented

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Gaussian Naive Bayes

Logistic Regression, KNN and SVM use standardized numerical features. Decision Tree, Random Forest and Gaussian Naive Bayes use unscaled numeric features. All six pipelines impute missing inputs and one-hot encode categorical features.

## Model evaluation

Accuracy, macro precision, macro recall, macro F1-score and multiclass macro ROC-AUC (one-versus-rest) are calculated in notebook 05. The notebook also provides each model's confusion matrix, classification report and comparison of training and testing accuracy.

<!-- RESULTS_START -->
The results below were obtained by executing all five notebooks on the supplied dataset (800 training records and 200 test records).

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| K-Nearest Neighbors | 0.9950 | 0.9964 | 0.9933 | 0.9948 | 0.9949 |
| Random Forest | 0.9950 | 0.9964 | 0.9933 | 0.9948 | 0.9995 |
| Logistic Regression | 0.9900 | 0.9897 | 0.9897 | 0.9897 | 0.9997 |
| Decision Tree | 0.9900 | 0.9897 | 0.9897 | 0.9897 | 0.9922 |
| Support Vector Machine | 0.9900 | 0.9897 | 0.9897 | 0.9897 | 0.9996 |
| Gaussian Naive Bayes | 0.7550 | 0.8350 | 0.8225 | 0.7694 | 0.9997 |

**Selected model: K-Nearest Neighbors (KNN).** It correctly classified 199 of 200 test records, for 99.5% accuracy and a macro F1-score of 0.9948. Random Forest achieved the same test accuracy and F1-score. The comparison keeps the first classifier in the predefined order when both scores tie. KNN's simple neighbor-based approach also fits the beginner-friendly project and small dataset.

Gaussian Naive Bayes had much lower accuracy and F1 despite high ROC-AUC. The ranking of class probabilities and the final class predictions measure different aspects of performance. The classification report shows its main errors involve Adelie being predicted as Chinstrap.
<!-- RESULTS_END -->

## Run on Windows

### VS Code (PowerShell terminal)

Open the project folder in VS Code. Install the Microsoft Python and Jupyter extensions if needed. The existing environment is in `.venv` on the D: drive. For a new checkout, create an environment with Python 3.11 first.

```powershell
Set-Location 'D:\Anurag Project\penguin-species-classification'
New-Item -ItemType Directory -Force .tmp | Out-Null
$env:TEMP = (Resolve-Path .tmp).Path
$env:TMP = $env:TEMP
$env:PIP_NO_CACHE_DIR = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:JUPYTER_CONFIG_DIR = Join-Path $env:TEMP 'jupyter-config'
$env:JUPYTER_DATA_DIR = Join-Path $env:TEMP 'jupyter-data'
$env:JUPYTER_RUNTIME_DIR = Join-Path $env:TEMP 'jupyter-runtime'
$env:IPYTHONDIR = Join-Path $env:TEMP 'ipython'
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'matplotlib'
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3.11 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
```

Open notebook 01, choose **Select Kernel > Python Environments** and select the project's `.venv\Scripts\python.exe` interpreter. Use **Run All**, and repeat for notebooks 02, 03, 04 and 05 in order. Select the same project kernel every time.

To use Jupyter Notebook in a browser from that same terminal, run:

```powershell
.\.venv\Scripts\python.exe -m notebook
```

### Anaconda Prompt (if available)

Use the D: drive project and its existing virtual environment. The terminal can launch the project interpreter by its full relative path, avoiding a second Conda environment.

```bat
cd /d "D:\Anurag Project\penguin-species-classification"
if not exist .tmp mkdir .tmp
set "TEMP=%CD%\.tmp"
set "TMP=%TEMP%"
set "PIP_NO_CACHE_DIR=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "JUPYTER_CONFIG_DIR=%TEMP%\jupyter-config"
set "JUPYTER_DATA_DIR=%TEMP%\jupyter-data"
set "JUPYTER_RUNTIME_DIR=%TEMP%\jupyter-runtime"
set "IPYTHONDIR=%TEMP%\ipython"
set "MPLCONFIGDIR=%TEMP%\matplotlib"
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.venv\Scripts\python.exe -m notebook
```

Open `notebooks/` and run all five notebooks in numerical order. The project uses the existing Python installation and keeps installed packages and project temporary files on D: to limit C: drive consumption.

## Example prediction

With notebook 05 executed, call its validation and prediction function using the tested example from the supplied CSV:

```python
predict_penguin(
    island="Dream",
    culmen_length_mm=46.3,
    culmen_depth_mm=17.8,
    flipper_length_mm=188.0,
    body_mass_g=3495.0,
    sex="Male"
)
```

The actual prediction was **Chinstrap**, with the model assigning a probability of 1.0 to Chinstrap in this example. Such a probability reflects the fitted KNN model's neighbor votes. Notebook 05 also demonstrates loading `models/penguin_classifier.pkl` and predicting with its saved preprocessing, with the same result.

## Input validation

- Island and sex must match a valid category observed in training. Case and surrounding whitespace are normalized for convenience.
- Measurements must be numeric, finite and positive. Missing entries and empty input are rejected.
- Plausible bounds are the training minimum and maximum for each measurement extended by 10% of its observed range on each side. The bounds are dataset-based project checks and may need adjustment for future data.
- Invalid inputs raise understandable `ValueError` messages before any model prediction.

## Limitations and future improvements

- The supplied dataset may not represent penguins from other locations or populations. Island is strongly associated with species in these records, and that relationship may change elsewhere.
- Missing values are handled using simple training-set imputation.
- One reproducible test split supports a beginner-friendly comparison. A separate final holdout and cross-validation could provide a more reliable estimate after choosing a model.
- Future work could compare feature importance, evaluate a new independent dataset and explore simple hyperparameter tuning.
