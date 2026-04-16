import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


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


def infer_sentiment(rating):
    try:
        value = float(rating)
    except Exception:
        return "unknown"

    if value >= 4:
        return "positive"
    if value >= 3:
        return "neutral"
    return "negative"


def build_combined_text(df):
    if "combined_text" in df.columns:
        return df["combined_text"].fillna("").astype(str)

    title = df["title"].fillna("").astype(str) if "title" in df.columns else ""
    review = df["review"].fillna("").astype(str) if "review" in df.columns else ""
    return (title + " " + review).str.replace(r"\s+", " ", regex=True).str.strip()


def top_terms(texts, top_n=6):
    texts = [str(text).strip() for text in texts if str(text).strip()]
    if not texts:
        return []

    vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
    matrix = vectorizer.fit_transform(texts)
    weights = np.asarray(matrix.mean(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    indices = weights.argsort()[::-1][:top_n]
    return [terms[index] for index in indices if weights[index] > 0]


def analyze_reviews(csv_path, embeddings_path=None, n_clusters=3):
    df, matrix = load_embeddings(csv_path, embeddings_path)
    if len(df) == 0 or len(matrix) == 0:
        raise ValueError("The review dataset is empty.")

    df = df.copy()
    df["combined_text"] = build_combined_text(df)
    df["sentiment"] = df.get("rating", pd.Series([None] * len(df))).apply(infer_sentiment)

    n_clusters = max(1, min(n_clusters, len(df)))
    if n_clusters == 1:
        labels = np.zeros(len(df), dtype=int)
    else:
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(matrix)

    df["cluster"] = labels

    summary = []
    for cluster_id in sorted(df["cluster"].unique()):
        subset = df[df["cluster"] == cluster_id].copy()
        ratings = pd.to_numeric(subset.get("rating"), errors="coerce")
        dominant_sentiment = subset["sentiment"].mode().iloc[0] if not subset.empty else "unknown"

        summary.append(
            {
                "cluster": int(cluster_id),
                "count": int(len(subset)),
                "average_rating": round(float(ratings.mean()), 2) if ratings.notna().any() else None,
                "dominant_sentiment": dominant_sentiment,
                "top_terms": top_terms(subset["combined_text"].tolist()),
                "sample_titles": subset.get("title", pd.Series(dtype=str)).fillna("").head(3).tolist(),
            }
        )

    return df, summary


def main():
    parser = argparse.ArgumentParser(description="Cluster embedded reviews and derive sentiment insights.")
    parser.add_argument("--csv", required=True, help="Path to the merged reviews CSV")
    parser.add_argument("--embeddings", default=None, help="Optional path to the NPY embeddings file")
    parser.add_argument("--clusters", type=int, default=3, help="Number of clusters to create")
    parser.add_argument("--output_dir", default="analysis_output", help="Folder to save the clustered outputs")
    parser.add_argument("--prefix", default="review_insights", help="Prefix for saved insight files")
    args = parser.parse_args()

    analyzed_df, summary = analyze_reviews(args.csv, args.embeddings, args.clusters)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_out = output_dir / f"{args.prefix}_clustered_reviews.csv"
    json_out = output_dir / f"{args.prefix}_summary.json"

    analyzed_df.to_csv(csv_out, index=False)
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved clustered review data to: {csv_out}")
    print(f"Saved summary report to: {json_out}\n")

    for item in summary:
        print(f"Cluster {item['cluster']}: {item['count']} reviews | avg rating = {item['average_rating']} | sentiment = {item['dominant_sentiment']}")
        print(f"Top terms: {', '.join(item['top_terms'])}")
        print("-" * 80)


if __name__ == "__main__":
    main()
