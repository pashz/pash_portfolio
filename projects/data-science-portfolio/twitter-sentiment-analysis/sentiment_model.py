"""
Twitter Sentiment Analysis - NLP Classification Pipeline
Zahid Pasha, 2021
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
import tensorflow as tf
from transformers import DistilBertTokenizer, TFDistilBertForSequenceClassification
from transformers import create_optimizer
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    def __init__(self, model_type="classical"):
        self.model_type = model_type
        self.vectorizer = None
        self.model = None
        self.tokenizer = None
        self.bert_model = None
        self.max_length = 128
        self.label_map = {0: "negative", 2: "neutral", 4: "positive"}
        self.inv_label_map = {v: k for k, v in self.label_map.items()}

    def preprocess_text(self, texts):
        import re
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        cleaned = []
        for text in texts:
            text = str(text).lower()
            text = re.sub(r"http\S+", "", text)
            text = re.sub(r"@\w+", "", text)
            text = re.sub(r"#", "", text)
            text = re.sub(r"[^a-zA-Z\s]", "", text)
            doc = nlp(text)
            tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_space]
            cleaned.append(" ".join(tokens))
        return cleaned

    def fit_classical(self, X, y):
        logger.info("Training classical TF-IDF + Logistic Regression pipeline...")
        X_clean = self.preprocess_text(X)
        self.vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2)
        X_tfidf = self.vectorizer.fit_transform(X_clean)
        self.model = LogisticRegression(max_iter=1000, C=1.0, n_jobs=-1)
        self.model.fit(X_tfidf, y)
        preds = self.model.predict(X_tfidf)
        acc = accuracy_score(y, preds)
        logger.info(f"Training accuracy: {acc:.4f}")
        return self

    def fit_transformer(self, X, y, epochs=3, batch_size=32):
        logger.info("Fine-tuning DistilBERT for sentiment classification...")
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        self.bert_model = TFDistilBertForSequenceClassification.from_pretrained(
            "distilbert-base-uncased", num_labels=3
        )

        X_clean = self.preprocess_text(X)
        encodings = self.tokenizer(
            X_clean, truncation=True, padding=True, max_length=self.max_length, return_tensors="tf"
        )

        # Map labels to 0,1,2
        y_mapped = np.array([self.label_map[label] for label in y])
        y_mapped = np.where(y_mapped == 0, 0, np.where(y_mapped == 2, 1, 2))

        dataset = tf.data.Dataset.from_tensor_slices((
            dict(encodings),
            y_mapped
        )).shuffle(1000).batch(batch_size)

        optimizer = create_optimizer(
            init_lr=2e-5, num_warmup_steps=0,
            num_train_steps=len(X) // batch_size * epochs
        )
        self.bert_model.compile(optimizer=optimizer, loss=self.bert_model.compute_loss)
        self.bert_model.fit(dataset, epochs=epochs)
        logger.info("Transformer fine-tuning complete.")
        return self

    def predict_classical(self, X):
        X_clean = self.preprocess_text(X)
        X_tfidf = self.vectorizer.transform(X_clean)
        preds = self.model.predict(X_tfidf)
        return [self.label_map[p] for p in preds]

    def predict_transformer(self, X):
        X_clean = self.preprocess_text(X)
        encodings = self.tokenizer(
            X_clean, truncation=True, padding=True, max_length=self.max_length, return_tensors="tf"
        )
        outputs = self.bert_model(encodings)
        preds = np.argmax(outputs.logits, axis=1)
        label_map_inv = {0: "negative", 1: "neutral", 2: "positive"}
        return [label_map_inv[p] for p in preds]

    def save(self, path):
        if self.model_type == "classical":
            joblib.dump({"vectorizer": self.vectorizer, "model": self.model}, path)
        else:
            self.bert_model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)
        logger.info(f"Model saved to {path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--model-type", choices=["classical", "transformer"], default="classical")
    parser.add_argument("--output", default="sentiment_model")
    args = parser.parse_args()

    df = pd.read_csv(args.train, encoding="latin-1", header=None)
    df.columns = ["target", "id", "date", "flag", "user", "text"]
    df = df[["target", "text"]].dropna()

    analyzer = SentimentAnalyzer(model_type=args.model_type)
    if args.model_type == "classical":
        analyzer.fit_classical(df["text"].tolist(), df["target"].tolist())
    else:
        analyzer.fit_transformer(df["text"].tolist(), df["target"].tolist())
    analyzer.save(args.output)

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10
