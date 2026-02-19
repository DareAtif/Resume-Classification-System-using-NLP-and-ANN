# Resume Classifier (ANN)

Small project to classify resumes into categories using an Artificial Neural Network (TensorFlow / Keras) and TF-IDF features.

## Repo layout

- `data/` — CSV datasets (`UpdatedResumeDataSet.csv`, `cleaned_resume_dataset.csv`).
- `models/` — saved model and vectorizer (`resume_classifier_ann.h5`, `tfidf.pkl`, `label_encoder.pkl`).
- `src/` — scripts: `train.py`, `preprocess.py`, `predict.py`.
- `notebook/` — exploratory notebook `Resume_Classifier_ANN.ipynb`.

## Requirements

Install from `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Quick start

- To run the notebook open `notebook/Resume_Classifier_ANN.ipynb` in Jupyter.
- To predict using the saved model run:

```bash
python src/predict.py
```

Adjust file paths inside `src/predict.py` if your workspace is in a different location.

## Dataset and columns

- The training script expects a CSV with at least two columns: `Resume` (text) and `Category` (label).
- During preprocessing the cleaned text is stored in a `Cleaned` column (created from `Resume`). Ensure your CSV has `Resume` filled; after preprocessing you should have `Cleaned` available for TF-IDF.

## NLTK notes & common issue

- `preprocess.py` uses `nltk.corpus.stopwords`. The code calls `nltk.download('stopwords')`, but you must ensure NLTK data is available.

- If you see an error like "AttributeError: partially initialized module 'nltk' ... most likely due to a circular import", check for a local file named `nltk.py` or a folder named `nltk/` in the project root. Rename or remove it — it shadows the real `nltk` package.

To download stopwords manually run:

```bash
python -c "import nltk; nltk.download('stopwords')"
```

## Troubleshooting

- If training fails with TF-IDF errors, confirm `sklearn` is installed and that `TfidfVectorizer` is spelled correctly in `src/train.py` (it must be `TfidfVectorizer`).
- If prediction returns unexpected labels, ensure the `tfidf.pkl` and `label_encoder.pkl` used by `src/predict.py` match the model and were created with the same preprocessing.



