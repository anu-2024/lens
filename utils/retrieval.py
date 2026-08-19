from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.csv"


def retrieve_information(query, top_k=5):

    df = pd.read_csv(DATA)

    # Safely handle missing values
    df["title"] = df["title"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["keywords"] = df["keywords"].fillna("").astype(str)
    df["category"] = df["category"].fillna("").astype(str)

    # Combine searchable information
    corpus = (
        df["title"]
        + " "
        + df["description"]
        + " "
        + df["keywords"]
    ).tolist()

    # Convert text into TF-IDF vectors
    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(
        corpus + [str(query)]
    )

    # Compare query with knowledge-base entries
    scores = cosine_similarity(
        matrix[-1],
        matrix[:-1]
    ).ravel()

    # Get highest-scoring results
    results = []

    for index in scores.argsort()[::-1][:top_k]:

        if scores[index] <= 0:
            continue

        row = df.iloc[index]

        results.append({
            "title": row["title"],
            "description": row["description"],
            "category": row["category"],
            "score": float(scores[index])
        })

    return results
