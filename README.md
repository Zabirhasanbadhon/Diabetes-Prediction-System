# 🩺 ZaBir ⁙ Diabetes Prediction System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/GUI-Tkinter-3776AB" />
  <img src="https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Educational%20Project-success" />
</p>

<p align="center">
  <b>An ML-powered desktop application for diabetes prediction using patient medical measurements.</b>
  <br />
  Built with Python, Scikit-learn, Tkinter, and SQLite.
</p>

---

## 📌 About The Project

**ZaBir ⁙ Diabetes Prediction System** is a machine-learning-based desktop application designed to estimate whether a person may have diabetes based on eight medical measurements.

The system uses the **Pima Indians Diabetes Database** to train and evaluate multiple machine-learning algorithms. It provides an interactive healthcare-style dashboard where users can enter medical measurements, view model predictions, explore analytics, and manage prediction history.

The application combines machine learning with a modern Tkinter interface to create an educational demonstration of a complete healthcare prediction workflow.

> ⚠️ **Medical Disclaimer**
>
> This is an educational machine-learning project, not a medical device. It is not a substitute for laboratory testing, medical evaluation, or professional diagnosis and must not be used to make health decisions.
>
> The displayed probability is the model's raw score for the positive class. It is neither a confirmed diagnosis nor a calibrated clinical risk for an individual. Always consult a qualified healthcare professional about your health.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🏥 Healthcare Dashboard | Modern interface with sidebar navigation |
| 🧠 ML Predictions | Predicts the model's positive or negative class |
| 📊 Probability Display | Shows the model's estimated positive-class probability |
| 📝 Input Validation | Validates all eight medical measurements |
| 🕒 Prediction History | Stores prediction records with timestamps |
| 🔍 Search & Filtering | Search records and filter by prediction result |
| 🗑️ Record Management | Delete records with confirmation |
| 📈 Interactive Analytics | Visualize prediction and dataset statistics |
| 🤖 Model Comparison | Compare six machine-learning algorithms |
| 📄 Report Generation | Export CSV and text reports |
| 🔐 Privacy-Friendly Records | Uses generated record IDs instead of personal identifiers |
| 🎨 Modern UI | Healthcare-inspired design with Pillow-generated assets |

### 🧭 Dashboard Navigation

- 🏠 **Dashboard** — Overview of prediction activity and model information.
- 🧪 **Predict** — Enter medical measurements and generate a prediction.
- 📋 **History** — Search, filter, refresh, delete, and export previous predictions.
- 📊 **Analytics** — Explore charts, model comparisons, and evaluation results.
- 📑 **Reports** — Generate and export reports.
- ⚙️ **Settings** — View model and application information.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| 🐍 Python 3.10+ | Main programming language |
| 🖥️ Tkinter | Desktop graphical interface |
| 🖼️ Pillow | Logo and icon generation |
| 🧠 Scikit-learn | Machine-learning algorithms and pipelines |
| 🐼 Pandas | Dataset loading and processing |
| 🔢 NumPy | Numerical operations |
| 📊 Matplotlib | Data visualization |
| 💾 SQLite3 | Prediction history database |
| 📦 Joblib | Saving and loading trained models |

---

## ⚙️ Data Preprocessing

The project uses a leakage-aware preprocessing workflow to prepare the data for machine learning.

**Preprocessing steps:**

1. 🔍 Validate data types and check for missing values.
2. 🧹 Remove duplicate records.
3. 🚫 Check for invalid negative measurements.
4. 🩺 Treat zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI as missing.
5. 📊 Apply median imputation to missing measurements.
6. 📏 Apply standard scaling to numerical features.
7. ✂️ Split the dataset using stratified 80/20 train-test splitting.
8. 🔒 Fit preprocessing only on training data.

**Important:** Imputation and scaling are included inside a Scikit-learn Pipeline. The pipeline is fitted on training data and saved with the model, ensuring that prediction-time preprocessing follows the same transformations.

---

## 🤖 Machine Learning Models

The system compares six machine-learning algorithms:

| No. | Algorithm |
|---:|---|
| 1 | Logistic Regression |
| 2 | Decision Tree |
| 3 | Random Forest |
| 4 | K-Nearest Neighbors (KNN) |
| 5 | Support Vector Machine (SVM) |
| 6 | Gradient Boosting |

### 🏆 Model Selection Strategy

Each model is tuned using **5-fold Stratified GridSearchCV** on the training split.

The winning model is selected using a composite cross-validation score:

```text
Composite Score =
    (0.4 × ROC-AUC)
  + (0.3 × Recall)
  + (0.3 × F1-Score)
```

Recall receives substantial weight because missing a positive case can be important in a screening-oriented educational example.

Accuracy is not used as the selection criterion because the dataset has class imbalance.

### 📊 Evaluation Metrics

The system evaluates every model using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Classification Report

The hold-out test set is reserved for final model evaluation.

---

## 📈 Model Evaluation Results

Model performance depends on the training run, dataset, and selected hyperparameters.

After training, the system provides:

- 📋 A comparison table printed in the terminal.
- 📁 Detailed results in `models/model_metadata.json`.
- 📊 Model information in the Dashboard and Analytics sections.
- 📑 Evaluation reports through the Reports section.
- 📤 An **Export Evaluation** option.

No fixed accuracy or performance score is claimed in this README. Add your actual training results here after running the training script.

---

## 🗂️ Project Structure

```text
Diabetes-Prediction-System/
│
├── 📁 dataset/
│   └── diabetes.csv
│
├── 📁 models/
│   ├── diabetes_model.pkl
│   └── model_metadata.json
│
├── 📁 database/
│   └── diabetes_history.db
│
├── 📁 assets/
│   ├── logo.png
│   └── icons/
│
├── 📁 exports/
│
├── 📁 modules/
│   ├── config.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── predictor.py
│   ├── database.py
│   ├── analytics.py
│   ├── report_generator.py
│   └── assets.py
│
├── 🧠 train_model.py
├── 🖥️ app.py
├── 📦 requirements.txt
├── 📖 README.md
└── 🚫 .gitignore
```

**Note:** The dataset, trained model, metadata, database, and Pillow-generated assets are created during training or the first application run, as applicable.

---

## 🧠 Train the Machine Learning Model

Before launching the application, train the model:

```bash
python train_model.py
```

This process prepares the dataset, trains and tunes the six algorithms, evaluates their performance, selects the best model, and saves the model and metadata.

Generated files:

```text
dataset/diabetes.csv
models/diabetes_model.pkl
models/model_metadata.json
```

---

## 🖥️ Run the Application

After successful model training, launch the desktop application:

```bash
python app.py
```

If the model has not been trained, the application explains how to train it and disables prediction functionality until the model is available.

---

## 🔐 Privacy & Data Storage

- Prediction history is stored locally using SQLite.
- Records use generated IDs in the format `REC-YYYYMMDD-XXXXXX`.
- The application does not require a patient's name or personal identifier for prediction records.
- Exported reports are saved locally.
- No cloud database or online account is required by the described application.

---

## ⚠️ Limitations

- This project is intended for education and machine-learning demonstration.
- The dataset represents a limited population and may not generalize.
- Model probability scores are not calibrated clinical risk estimates.
- Predictions are not medical diagnoses.
- Performance can vary depending on training data and model selection.
- Clinical testing and independent validation would be required before any real-world medical use.

**Never use this application to diagnose, treat, or make medical decisions.**

---

## 👨‍💻 Developer

<p align="center">
  <b>ZaBir Hasan</b>
  <br />
  Python Developer | Machine Learning Enthusiast
  <br /><br />
  🌐 <a href="https://www.zabirhasan.com">www.zabirhasan.com</a>
</p>

---
