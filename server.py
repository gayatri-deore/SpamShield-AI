import os, re
import joblib, nltk, pandas as pd
from flask import Flask, jsonify, request
from nltk.stem.porter import PorterStemmer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.abspath(__file__))
path = lambda *p: os.path.join(BASE, p[-1])
load = lambda n: joblib.load(path("models", n + ".pkl"))
sms_model, sms_vec = load("sms_model"), load("sms_vectorizer")
email_model, email_vec = load("email_model"), load("email_vectorizer")
nltk.data.path.append(path("nltk_data"))
app = Flask(__name__)

def sms_clean(text):  # same steps as the original SMS page
    text = text.lower()
    try:
        tokens = nltk.word_tokenize(text)
        stop = set(nltk.corpus.stopwords.words("english"))
    except LookupError:
        tokens = re.findall(r"\b\w+\b", text)
        stop = set("a an the is are was were to of for in on and or you your".split())
    stem = PorterStemmer().stem
    return " ".join(stem(w) for w in tokens if w.isalnum() and w not in stop)

def email_clean(text):  # same steps as the original email page
    text = re.sub(r"http\S+|www\S+", " ", text.lower())
    text = re.sub(r"\S+@\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

@app.get("/")
def home():
       return open(path("index.html"), encoding="utf-8").read()

@app.post("/api/scan")
def scan():
    data = request.get_json()
    text, sms = data.get("text", "").strip(), data.get("channel") == "SMS"
    if not text:
        return jsonify(error="Enter a message first."), 400
    model, vec, clean, label = (sms_model, sms_vec, sms_clean, 1) if sms else (email_model, email_vec, email_clean, "spam")
    x = vec.transform([clean(text)])
    pred = model.predict(x)[0]
    spam = pred == 1 if sms else str(pred).lower() == "spam"
    conf = None
    classes = list(model.classes_) if sms else [str(c).lower() for c in model.classes_]
    if hasattr(model, "predict_proba") and label in classes:
        conf = round(float(model.predict_proba(x)[0][classes.index(label)]) * 100, 1)
    return jsonify(spam=bool(spam), confidence=conf)

@app.get("/api/performance")
def performance():
    d = pd.read_csv(path("Dataset", "spam_ham_dataset.csv"))[["label", "text"]].dropna()
    d["label"] = d.label.str.lower().str.strip()
    d = d[d.label.isin(["spam", "ham"])]
    _, X, _, y = train_test_split(d.text, d.label, test_size=.2, random_state=42, stratify=d.label)
    pred = email_model.predict(email_vec.transform(X))
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label="spam")
    return jsonify(scores={"Accuracy": accuracy_score(y, pred), "Precision": p, "Recall": r, "F1-score": f},
                   matrix=confusion_matrix(y, pred, labels=["ham", "spam"]).tolist(),
                   counts=d.label.value_counts().to_dict())

if __name__ == "__main__":
    app.run(port=5000)
