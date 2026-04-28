import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import clean_text


class JournalFinder:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=30_000, ngram_range=(1, 2))
        self.journal_matrix = None
        self.journal_names = None

    def fit(self, df: pd.DataFrame):
        """
        df must have columns: PublicationName, CleanText
        Aggregates all article texts per journal and fits TF-IDF.
        """
        journal_docs = (
            df.groupby("PublicationName")["CleanText"]
            .apply(lambda texts: " ".join(texts))
            .reset_index()
        )
        self.journal_names = journal_docs["PublicationName"].tolist()
        self.journal_matrix = self.vectorizer.fit_transform(journal_docs["CleanText"])

    def predict(self, abstract: str, top_n: int = 5) -> list[dict]:
        """
        Given a raw abstract string, returns the top_n most relevant journals.
        """
        cleaned = clean_text(abstract)
        query_vec = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(query_vec, self.journal_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_n]
        return [
            {"rank": i + 1, "journal": self.journal_names[idx], "score": round(float(scores[idx]), 4)}
            for i, idx in enumerate(top_indices)
        ]
