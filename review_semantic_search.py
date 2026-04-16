import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_embeddings(csv_path, embeddings_path=None):
    df = pd.read_csv(csv_path)

    if embeddings_path:
        matrix = np.load(embeddings_path)
        return df, np.asarray(matrix, dtype=np.float32)

    candidate = Path(csv_path).with_name(Path(csv_path).stem.replace("_reviews_with_embeddings", "_embeddings") + ".npy")
    if candidate.exists():
        matrix = np.load(candidate)
        return df, np.asarray(matrix, dtype=np.float32)

    if "embedding" not in df.columns:
        raise ValueError("No embedding column or NPY file was found for the selected review file.")

    rows = [json.loads(value) for value in df["embedding"].fillna("[]")]
    return df, np.asarray(rows, dtype=np.float32)


def encode_query(query, model_name, dimension):
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        vector = model.encode([query], show_progress_bar=False, convert_to_numpy=True)[0]
        return np.asarray(vector, dtype=np.float32)
    except Exception:
        from sklearn.feature_extraction.text import HashingVectorizer

        vectorizer = HashingVectorizer(n_features=dimension, alternate_sign=False)
        return np.asarray(vectorizer.transform([query]).todense(), dtype=np.float32)[0]


def cosine_similarity(query_vector, matrix):
    query_norm = np.linalg.norm(query_vector) + 1e-12
    matrix_norm = np.linalg.norm(matrix, axis=1) + 1e-12
    return np.dot(matrix, query_vector) / (matrix_norm * query_norm)


def search_reviews(csv_path, embeddings_path, query, top_k, model_name):
    df, matrix = load_embeddings(csv_path, embeddings_path)
    if len(df) == 0 or len(matrix) == 0:
        raise ValueError("The review dataset is empty.")

    query_vector = encode_query(query, model_name, matrix.shape[1])
    scores = cosine_similarity(query_vector, matrix)

    results = df.copy()
    results["score"] = scores
    results = results.sort_values("score", ascending=False).head(top_k).reset_index(drop=True)
    return results


def format_result(index, row):
    title = str(row.get("title", "")).strip()
    rating = str(row.get("rating", "")).strip()
    review = str(row.get("review", row.get("combined_text", ""))).strip()
    author = str(row.get("author", "")).strip()
    score = float(row.get("score", 0.0))

    lines = [
        f"Result {index}",
        f"Similarity: {score:.4f}",
        f"Rating: {rating or 'N/A'}",
        f"Title: {title or 'N/A'}",
        f"Review: {review or 'N/A'}",
        f"Author: {author or 'N/A'}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Search the most relevant embedded Flipkart reviews for a question.")
    parser.add_argument("--csv", required=True, help="Path to the reviews CSV or merged reviews-with-embeddings CSV")
    parser.add_argument("--embeddings", default=None, help="Optional path to the NPY embeddings file")
    parser.add_argument("--query", default=None, help="Question or search text to match against the reviews")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top matching reviews to return")
    parser.add_argument("--model_name", default="all-MiniLM-L6-v2", help="Embedding model to use for the query")
    args = parser.parse_args()

    query = args.query
    if not query:
        query = input("Ask about the reviews: ").strip()
        if not query:
            raise ValueError("Please provide a query.")

    results = search_reviews(args.csv, args.embeddings, query, args.top_k, args.model_name)

    print(f"Top {len(results)} review matches for: {query}\n")
    for idx, (_, row) in enumerate(results.iterrows(), start=1):
        print(format_result(idx, row))
        print("-" * 80)


if __name__ == "__main__":
    main()
