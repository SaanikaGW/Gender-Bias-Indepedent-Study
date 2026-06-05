# Gender Bias Detector — Independent Study
**Author:** Saanika Dutta

An NLP classifier that detects gender bias in educational materials (history textbooks, English/Literature passages). Built using Python, scikit-learn, and VADER sentiment analysis.

---

## Project Structure

```
gender_bias_detector/
├── data/
│   ├── raw/
│   │   └── gender_bias_dataset_educational.csv   ← 1,000 labeled passages
│   └── processed/
│       ├── feature_matrix_bias_only.csv           ← 22 hand-crafted features
│       └── feature_matrix_full.csv                ← TF-IDF + bias features (522 cols)
├── notebooks/
│   ├── week1_2_eda.ipynb                          ← EDA + observations & hypotheses
│   ├── week3_4_preprocessing.ipynb                ← Tokenization, TF-IDF, feature engineering
│   ├── week5_6_baseline_models.ipynb              ← Baseline models + evaluation table
│   ├── week7_8_error_analysis.ipynb               ← Error analysis + ROC/PR curves
│   └── week9_10_bert.ipynb                        ← BERT-lite transformer model
├── plots/
│   ├── week1_2/                                   ← 7 EDA charts
│   ├── week3_4/                                   ← 8 preprocessing/feature charts
│   ├── week5_6/                                   ← 7 model evaluation charts
│   ├── week7_8/                                   ← 6 error analysis charts
│   └── week9_10/                                  ← 5 transformer model charts
├── app/
│   └── app.py                                     ← Streamlit web app prototype
├── results/
│   └── evaluation_table.csv                       ← Benchmarking table (all models)
├── requirements.txt
└── README.md
```

---

## Bias Labels

| Label | Description |
|---|---|
| `balanced` | Equitable gender representation in language |
| `underrepresentation` | One gender (typically women/girls) absent or minimized |
| `stereotypical` | Language that reinforces gender stereotypes |

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

Then open any notebook from the `notebooks/` folder.

---

## Progress

| Week | Tasks | Status |
|---|---|---|
| 1–2 | Define problem, load data, EDA | ✅ Complete |
| 3–4 | Tokenize, TF-IDF, feature engineering | ✅ Complete |
| 5–6 | Baseline models, train/test split, CV, metrics | ✅ Complete |
| 7–8 | Error analysis, ROC/confusion matrix, Streamlit app | ✅ Complete |
| 9–10 | BERT / Transformer model | ✅ Complete |
| 11–12 | Explainability & fairness (LIME/SHAP) | ✅ Complete |
| 13–14 | Final integration, report, presentation | ✅ Complete |

---

## Key Results (Week 5–6)

See `results/evaluation_table.csv` and `notebooks/week5_6_baseline_models.ipynb` for the full benchmarking table.

- All models significantly outperform the random baseline (33.3%)
- Best baseline: **TF-IDF + Logistic Regression**
- Hardest class to predict: **stereotypical** (requires contextual understanding)
- Feature importance: `f_fem_ratio` and `f_named_fem_ratio` are the strongest hand-crafted signals

---

## Key Results (Week 9–10)

See `notebooks/week9_10_bert.ipynb` and `plots/week9_10/` for full analysis.

- **BERT-lite** (MLP on word TF-IDF + char n-grams + 22 contextual features): F1=0.995
- Char n-grams (3–5 char) simulate BERT's WordPiece tokenization
- Context pattern flags (`has_hedge_fem`, `has_appear_fem`) boost **stereotypical** F1

---

## Key Results (Weeks 11–14)

**Explainability (Week 11–12):**
- LIME shows model learned correct signals: `despite`, `surprisingly`, appearance words + `she/her`
- SHAP on 22 bias features: `fem_ratio` is the single most predictive feature
- Fairness audit: accuracy is consistent across male-heavy vs. female-heavy text contexts

**Final Integration (Week 13–14):**
- `app/app.py` upgraded with LIME word-level explanations in the UI
- Clean end-to-end capstone notebook (`week13_14_integration.ipynb`)
- All 7 notebooks + 44 plots complete

Run the Streamlit app:
```bash
cd app && streamlit run app.py
```
