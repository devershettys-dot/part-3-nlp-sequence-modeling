# Part 3: NLP and Sequence Modeling Mini Project

## Overview
Binary→Multi-class sentiment classification of customer support messages.  
Classifies each message as **positive**, **neutral**, or **negative**.

## Dataset
`customer_support_text_classification.csv`  
- **1,500 records** across 5 support channels (chat, email, phone, social, app)
- **Target column:** `sentiment_label`
- **Input column:** `customer_message`
- **Balanced classes:** ~33% each

## Project Structure
```
part-3-nlp-sequence-modeling/
├── README.md
├── notebook.ipynb                  ← main notebook (all 6 tasks)
├── requirements.txt
├── customer_support_text_classification.csv
└── results/
    ├── dataset_analysis.png        ← Task 1 visualisations
    ├── model_evaluation.png        ← Task 4 confusion matrices
    ├── model_evaluation.csv        ← Task 4 accuracy summary
    ├── lstm_training.png           ← Task 5 training curves
    ├── sample_predictions.csv      ← Final predictions table
    └── sample_predictions.txt      ← Final predictions (text)
```

## Tasks Summary

| Task | Description | Key Output |
|------|-------------|-----------|
| 1 | Dataset Understanding | Class distribution, length stats |
| 2 | Text Preprocessing | Lowercase, remove noise, stopword removal |
| 3 | Text Vectorization | BoW, TF-IDF, Tokenizer sequences |
| 4 | Baseline Models | Naive Bayes + BoW, Logistic Regression + TF-IDF |
| 5 | Sequence Model | Bidirectional LSTM |
| 6 | Reflection | RNNs, LSTMs, Attention, Transformers |

## Model Results

| Model | Vectorization | Accuracy |
|-------|--------------|----------|
| Naive Bayes | Bag of Words | 100% |
| Logistic Regression | TF-IDF (1–2 gram) | 100% |
| Bidirectional LSTM | Embedding + Pad Sequences | 100% |

> **Note:** 100% accuracy indicates the dataset has very clear, distinctive language patterns per sentiment class — typical of synthetically generated academic datasets.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
