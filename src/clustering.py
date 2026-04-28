import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


class TopicClusterer:
    def __init__(self, n_clusters: int = 10, n_components: int = 100):
        self.n_clusters = n_clusters
        self.vectorizer = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        self.feature_names = None

    def fit_transform(self, texts: pd.Series) -> np.ndarray:
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        reduced = self.svd.fit_transform(tfidf_matrix)
        self.kmeans.fit(reduced)
        return reduced

    def get_labels(self) -> np.ndarray:
        return self.kmeans.labels_

    def top_terms_per_cluster(self, top_n: int = 10) -> dict:
        """Returns the top TF-IDF terms for each cluster centroid (in original space)."""
        # Project cluster centers back to TF-IDF space
        centers_tfidf = self.svd.inverse_transform(self.kmeans.cluster_centers_)
        result = {}
        for cluster_id, center in enumerate(centers_tfidf):
            top_indices = np.argsort(center)[::-1][:top_n]
            result[cluster_id] = self.feature_names[top_indices].tolist()
        return result
