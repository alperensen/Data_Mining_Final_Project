import re
import nltk
from bs4 import BeautifulSoup

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english")) | {
    # copyright boilerplate that appears in abstract text
    "elsevier", "rights", "reserved", "copyright", "springer",
    "wiley", "ieee", "acm", "published",
    # generic CS-paper filler with no discriminative value
    "paper", "proposed", "present", "propose", "show", "shown",
    "study", "also", "two", "used", "using", "based", "new",
}


def strip_html(text: str) -> str:
    return BeautifulSoup(text, "lxml").get_text(separator=" ")


def clean_text(text: str) -> str:
    text = strip_html(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


def preprocess_series(series):
    return series.fillna("").apply(clean_text)
