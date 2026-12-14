"""NLP preprocessing, tokenization, lemmatization, and keyword extraction module."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None

# Extra resume/JD boilerplate words that add noise to TF-IDF and keyword extraction
EXTRA_STOPWORDS = {
    "resume", "curriculum", "vitae", "cv", "page", "email", "phone", "mobile",
    "address", "linkedin", "github", "objective", "summary", "references",
    "available", "upon", "request", "name", "date", "city", "state",
    "company", "responsibilities", "duties", "worked", "using", "used",
    "including", "etc", "year", "years", "month", "months", "present",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
    "nov", "dec", "january", "february", "march", "april", "june", "july",
    "august", "september", "october", "november", "december",
}

_STOPWORDS_CACHE: set[str] | None = None
_LEMMATIZER: WordNetLemmatizer | None = None
_SPACY_NLP = None
_SPACY_LOADED = False


def _get_stopwords() -> set[str]:
    """Load NLTK English stopwords with fallback to scikit-learn stopwords."""
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is not None:
        return _STOPWORDS_CACHE

    sw = set(ENGLISH_STOP_WORDS) | EXTRA_STOPWORDS
    try:
        sw |= set(stopwords.words("english"))
    except LookupError:
        pass
    _STOPWORDS_CACHE = sw
    return _STOPWORDS_CACHE


def _get_lemmatizer() -> WordNetLemmatizer | None:
    """Lazily initialize WordNet lemmatizer if corpus is available."""
    global _LEMMATIZER
    if _LEMMATIZER is not None:
        return _LEMMATIZER
    try:
        nltk.data.find("corpora/wordnet")
        _LEMMATIZER = WordNetLemmatizer()
    except LookupError:
        _LEMMATIZER = None
    return _LEMMATIZER


def get_spacy_nlp():
    """Return loaded spaCy pipeline if en_core_web_sm is installed, else None."""
    global _SPACY_NLP, _SPACY_LOADED
    if _SPACY_LOADED:
        return _SPACY_NLP
    _SPACY_LOADED = True
    if spacy is not None:
        try:
            _SPACY_NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        except Exception:
            try:
                _SPACY_NLP = spacy.load("en_core_web_sm")
            except Exception:
                _SPACY_NLP = None
    return _SPACY_NLP


def clean_text(text: str) -> str:
    """Clean raw resume or job description text while preserving technical tokens."""
    if not text or not isinstance(text, str):
        return ""

    # Normalize common technical terms before stripping punctuation
    cleaned = text
    cleaned = re.sub(r"http[s]?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " ", cleaned)
    cleaned = re.sub(r"\+?\d[\d\s\-\(\)]{7,}\d", " ", cleaned)

    # Preserve C++, C#, .NET, CI/CD, Node.js style tokens safely
    cleaned = re.sub(r"(?i)\bc\+\+", " cplusplus ", cleaned)
    cleaned = re.sub(r"(?i)\bc#", " csharp ", cleaned)
    cleaned = re.sub(r"(?i)\.net\b", " dotnet ", cleaned)
    cleaned = re.sub(r"(?i)\bci/cd\b", " cicd ", cleaned)
    cleaned = re.sub(r"(?i)\bnode\.js\b", " nodejs ", cleaned)
    cleaned = re.sub(r"(?i)\breact\.js\b", " reactjs ", cleaned)
    cleaned = re.sub(r"(?i)\bnext\.js\b", " nextjs ", cleaned)
    cleaned = re.sub(r"(?i)\bvue\.js\b", " vuejs ", cleaned)

    # Remove remaining non-alphanumeric characters
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\b\d+\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize_text(text: str) -> List[str]:
    """Tokenize cleaned text using NLTK word_tokenize with regex fallback."""
    if not text:
        return []
    try:
        return word_tokenize(text.lower())
    except LookupError:
        return re.findall(r"[a-z0-9]+", text.lower())


def preprocess_for_nlp(text: str, use_spacy: bool = False) -> str:
    """Preprocess text: clean, tokenize, remove stopwords, and lemmatize."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""

    stop_words = _get_stopwords()

    if use_spacy:
        nlp = get_spacy_nlp()
        if nlp is not None:
            doc = nlp(cleaned[:100000].lower())
            tokens = [
                tok.lemma_.strip()
                for tok in doc
                if not tok.is_stop
                and not tok.is_punct
                and tok.lemma_.strip() not in stop_words
                and len(tok.lemma_.strip()) > 1
            ]
            return " ".join(tokens)

    tokens = tokenize_text(cleaned)
    lemmatizer = _get_lemmatizer()
    processed_tokens: List[str] = []
    for tok in tokens:
        if len(tok) <= 1 or tok in stop_words or tok.isdigit():
            continue
        if lemmatizer is not None:
            tok = lemmatizer.lemmatize(tok)
        if tok not in stop_words and len(tok) > 1:
            processed_tokens.append(tok)

    return " ".join(processed_tokens)


def extract_keywords(text: str, top_n: int = 20) -> List[str]:
    """Extract top weighted keywords and bigrams from preprocessed text."""
    processed = preprocess_for_nlp(text)
    if not processed:
        return []

    tokens = processed.split()
    unigram_counts = Counter(tokens)

    # Restore readable display names for normalized tech tokens
    display_map = {
        "cplusplus": "c++",
        "csharp": "c#",
        "dotnet": ".net",
        "cicd": "ci/cd",
        "nodejs": "node.js",
        "reactjs": "react.js",
        "nextjs": "next.js",
        "vuejs": "vue.js",
    }

    keywords = [display_map.get(word, word) for word, _ in unigram_counts.most_common(top_n)]
    return keywords


def get_nlp_summary(text: str) -> Dict[str, object]:
    """Return structured NLP statistics and top keywords for a document."""
    raw_words = re.findall(r"\S+", text or "")
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", text or "") if len(s.strip()) > 3]
    processed = preprocess_for_nlp(text)
    processed_tokens = processed.split() if processed else []

    return {
        "raw_word_count": len(raw_words),
        "processed_token_count": len(processed_tokens),
        "unique_token_count": len(set(processed_tokens)),
        "sentence_count": len(sentences),
        "top_keywords": extract_keywords(text, top_n=18),
        "spacy_available": get_spacy_nlp() is not None,
    }
