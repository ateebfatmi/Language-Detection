# 🌍 Language Detection using Machine Learning & NLP

A Machine Learning and Natural Language Processing (NLP) project that automatically detects the language of a given text using **TF-IDF Vectorization** and **Linear Support Vector Classifier (Linear SVC)**. The project includes a complete ML pipeline from data preprocessing to deployment with **Streamlit**.

---

## 📌 Project Overview

Language detection is an essential NLP task used in applications such as:

- 🌐 Translation Systems
- 💬 Chat Applications
- 🤖 AI Assistants
- 📧 Email Classification
- 📄 Document Processing
- 🌍 Multilingual Search Engines

This project builds an end-to-end language detection system capable of identifying the language of user-input text with **98.6% accuracy**.

---

## 🚀 Features

- ✅ Data Cleaning & Text Preprocessing
- ✅ Exploratory Data Analysis (EDA)
- ✅ Character-Level TF-IDF Vectorization
- ✅ Multiple Machine Learning Models
- ✅ Hyperparameter Tuning using GridSearchCV
- ✅ Interactive Streamlit Web Application
- ✅ Clean and Modular Project Structure

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF Vectorizer |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib |
| Model Serialization | Joblib |
| Web Framework | Streamlit |
| Version Control | Git & GitHub |

---

# 📂 Project Structure

```text
Language-Detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── language.csv
│   └── language_cleaned.csv
│
├── models/
│   ├── language_model.pkl
│   ├── tfidf.pkl
│   ├── linear_svc.pkl
│   ├── logistic_regression.pkl
│   ├── multinomial_nb.pkl
│   ├── random_forest.pkl
│   ├── model_comparison.csv
│   └── grid_search_results.csv
│
└── notebooks/
    ├── 01_eda.ipynb
    ├── 02_text_preprocessing.ipynb
    ├── 03_feature_engineering.ipynb
    ├── 04_model_building.ipynb
    └── 05_hyperparameter_tuning.ipynb
```

---

# 🧠 Machine Learning Pipeline

```
Raw Dataset
      │
      ▼
Exploratory Data Analysis
      │
      ▼
Text Cleaning & Preprocessing
      │
      ▼
Train-Test Split
      │
      ▼
TF-IDF Feature Engineering
      │
      ▼
Model Training
      │
      ▼
Hyperparameter Tuning
      │
      ▼
Model Evaluation
      │
      ▼
Streamlit Deployment
```

---

# 📊 Models Evaluated

| Model | Accuracy |
|--------|---------:|
| Multinomial Naive Bayes | **97.05%** |
| Logistic Regression | **98.12%** |
| Random Forest | **98.22%** |
| **Linear SVC** | **98.60%** ✅ |

---

# 🏆 Best Model

**Linear Support Vector Classifier (Linear SVC)**

### Performance

- Accuracy: **98.60%**
- Precision: **98.77%**
- Recall: **98.60%**
- F1-Score: **98.64%**

After hyperparameter tuning using **GridSearchCV**, the optimal parameter was:

```python
C = 100
```

---
# Language-Detection
