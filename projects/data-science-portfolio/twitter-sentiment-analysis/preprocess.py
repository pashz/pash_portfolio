"""
Text Preprocessing Utilities for Twitter Data
Zahid Pasha, 2021
"""
import re
import spacy
from typing import List, Union

# Load once at module level for efficiency
_nlp = None

def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _nlp


def clean_text(text: str) -> str:
    """Remove URLs, mentions, hashtags, and special characters."""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_lemmatize(texts: Union[str, List[str]]) -> List[str]:
    """Lemmatize and remove stopwords using SpaCy."""
    nlp = get_nlp()
    if isinstance(texts, str):
        texts = [texts]
    results = []
    for doc in nlp.pipe(texts, batch_size=1000, n_process=-1):
        tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_space]
        results.append(" ".join(tokens))
    return results


def full_pipeline(texts: Union[str, List[str]]) -> List[str]:
    """Complete preprocessing: clean + tokenize + lemmatize."""
    if isinstance(texts, str):
        texts = [texts]
    cleaned = [clean_text(t) for t in texts]
    return tokenize_and_lemmatize(cleaned)


def extract_emojis(text: str) -> List[str]:
    """Extract emojis from text for feature engineering."""
    import emoji
    return [c for c in text if c in emoji.EMOJI_DATA]


def get_sentiment_lexicon_features(text: str) -> dict:
    """Simple lexicon-based features using VADER-style logic."""
    positive_words = {"good", "great", "excellent", "love", "best", "awesome", "happy"}
    negative_words = {"bad", "terrible", "worst", "hate", "awful", "sad", "angry"}
    words = set(text.lower().split())
    pos_count = len(words & positive_words)
    neg_count = len(words & negative_words)
    return {
        "pos_lexicon": pos_count,
        "neg_lexicon": neg_count,
        "sentiment_ratio": (pos_count + 1) / (neg_count + 1)
    }


if __name__ == "__main__":
    sample = [
        "I love this new phone! @apple #awesome http://t.co/xyz",
        "This is the worst service ever... 😠"
    ]
    processed = full_pipeline(sample)
    for s, p in zip(sample, processed):
        print(f"Original: {s}")
        print(f"Processed: {p}")
        print(f"Lexicon: {get_sentiment_lexicon_features(p)}
")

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

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10
