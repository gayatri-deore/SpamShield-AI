# 🛡️ SpamShield AI

A web app that screens SMS and email messages for spam using two separate machine-learning models.

## Features
- SMS and email scanning with estimated spam probability
- Dashboard of your scans
- Email model performance and confusion matrix
- Searchable history with CSV export (saved in your browser)

## Tech stack
Python, Flask, scikit-learn, NLTK, pandas, HTML, CSS, JavaScript

## Email model results (20% test split)
| Accuracy | Precision | Recall | F1-score |
|---|---|---|---|
| 95.3% | 90.4% | 93.7% | 92.0% |

## Run locally
```
pip install -r requirements.txt
python server.py
```
Open http://127.0.0.1:5000

## Deploy on Render
- Build command: `pip install -r requirements.txt && python -m nltk.downloader -d nltk_data punkt_tab stopwords`
- Start command: `gunicorn server:app`

## Limitations
Predictions can be wrong. Links, senders and attachments are not verified. Messages are sent to the server for classification.
