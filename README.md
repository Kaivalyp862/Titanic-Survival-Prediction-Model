# 🚢 Titanic Survival Prediction — End-to-End ML Pipeline

A machine learning project that predicts passenger survival on the Titanic using a fully modular **scikit-learn Pipeline** and a **Gradient Boosting Classifier**.

Built as part of my Data Science learning journey at **G H Raisoni College of Engineering & Management (GHRCEN)**.

---

## 📁 Project Structure

```
titanic-ml/
│
├── train.csv               # Training data (from Kaggle)
├── test.csv                # Test data (from Kaggle)
├── gender_submission.csv   # Sample ground truth for evaluation (optional)
│
├── main.py                 # Main script — trains or runs inference automatically
├── model.pkl               # Saved trained model (generated after first run)
├── pipeline.pkl            # Saved preprocessing pipeline (generated after first run)
│
└── submission1.csv         # Output predictions (generated after inference)
```

---

## ⚙️ How It Works

The script has two modes that switch **automatically**:

| Mode | Trigger | What it does |
|------|---------|--------------|
| **Training** | `model.pkl` does not exist | Preprocesses data, trains the model, saves `model.pkl` & `pipeline.pkl` |
| **Inference** | `model.pkl` exists | Loads saved model, runs predictions on `test.csv`, saves `submission1.csv` |

---

## 🔧 Preprocessing Pipeline

Each feature gets its own dedicated pipeline:

| Feature | Steps |
|---|---|
| `Age` | Median imputation → Standard Scaling |
| `Embarked` | Mode imputation → One-Hot Encoding (drop first) |
| `Sex` | Ordinal Encoding (`male=0`, `female=1`) |
| `Fare` | Mean imputation → Robust Scaling |
| `Family` | Standard Scaling |

> **Feature Engineering:** `SibSp` and `Parch` are combined into a single `Family` feature (`SibSp + Parch`) before preprocessing.

---

## 🤖 Model

- **Algorithm:** `GradientBoostingClassifier` (scikit-learn)
- **Random State:** 42
- **Persistence:** Saved and loaded via `joblib`

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/your-username/titanic-ml.git
cd titanic-ml
```

### 2. Install dependencies
```bash
pip install pandas numpy scikit-learn joblib
```

### 3. Add the data files
Download `train.csv` and `test.csv` from [Kaggle's Titanic competition](https://www.kaggle.com/competitions/titanic/data) and place them in the project root.
Also availble in the repo

### 4. Train the model
```bash
python main.py
```
This generates `model.pkl` and `pipeline.pkl`.

### 5. Run inference
```bash
python main.py
```
Since `model.pkl` now exists, it switches to inference mode and generates `submission1.csv`.

---

## 📊 Evaluation

If `gender_submission.csv` is present in the directory, the script automatically computes and prints accuracy against it:

```
Test accuracy score (vs gender_submission.csv): 0.XXXX
Inference complete. Results saved to submission.csv
```

---

## 🛠️ Tech Stack

- Python 3.x
- pandas & NumPy
- scikit-learn
- joblib

---

## 🙋‍♂️ Author

**Kaivalya Patil**  
Data Science Student @ GHRCEN  
[LinkedIn](https://linkedin.com/in/kaivalya-patil-67a52a305) • [Kaggle](https://kaggle.com/kaivalyap862) • [Github](https://github.com/Kaivalyp862)

---
