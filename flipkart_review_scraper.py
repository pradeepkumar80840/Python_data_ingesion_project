import argparse
import html
import json
import re
from pathlib import Path
from urllib.parse import parse_qsl, quote_plus, urlencode, urljoin, urlparse, urlunparse

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.flipkart.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}


def sanitize_name(value):
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value.strip().lower())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned or "flipkart_reviews"


def normalize_space(text):
    return re.sub(r"\s+", " ", text or "").strip()


def clean_review_text(text):
    text = html.unescape(text or "")
    text = normalize_space(text)
    text = re.sub(r"[^A-Za-z0-9\s]", " ", text)
    return normalize_space(text)


def fetch_page_with_browser(url, timeout=30):
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Flipkart blocked the direct request and Playwright is not installed. Run 'pip install playwright'."
        ) from exc

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(user_agent=HEADERS["User-Agent"], locale="en-US")
        page.goto(url, wait_until="networkidle", timeout=timeout * 1000)
        content = page.content()
        browser.close()
        return content


def fetch_page(session, url, timeout=30):
    try:
        response = session.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
        return response.text
    except requests.RequestException:
        return fetch_page_with_browser(url, timeout=timeout)


def normalize_url(url):
    return urljoin(BASE_URL, html.unescape(url))


def add_or_replace_query_param(url, key, value):
    parsed = urlparse(url)
    params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    params[key] = str(value)
    return urlunparse(parsed._replace(query=urlencode(params)))


def get_product_url(session, product_name):
    search_url = f"{BASE_URL}/search?q={quote_plus(product_name)}"
    search_html = fetch_page(session, search_url)
    matches = re.findall(r'href="([^"]*(?:/p/|/itm)[^"]*)"', search_html)

    seen = set()
    for match in matches:
        candidate = normalize_url(match)
        if candidate in seen:
            continue
        seen.add(candidate)
        return candidate

    raise RuntimeError("Could not find a matching Flipkart product. Try a more specific product name.")


def get_review_url(session, product_url):
    product_html = fetch_page(session, product_url)
    matches = re.findall(r'href="([^"]*/product-reviews/[^"]*)"', product_html)
    if matches:
        return normalize_url(matches[-1])
    return product_url


def extract_reviews_from_html(page_html, max_reviews=10):
    page_text = BeautifulSoup(page_html, "html.parser").get_text(" ", strip=True)

    if "User reviews sorted by" in page_text:
        page_text = page_text.split("User reviews sorted by", 1)[1]
    if "Hang on, loading content" in page_text:
        page_text = page_text.split("Hang on, loading content", 1)[0]

    page_text = normalize_space(page_text)
    page_text = re.sub(r"^(Most Helpful|Latest|Positive|Negative|\s)+", "", page_text).strip()

    review_blocks = [
        block.strip()
        for block in re.split(r"(?<!\d)(?=\d\.\d\s+)", page_text)
        if "Review for:" in block
    ]

    reviews = []
    seen_reviews = set()

    for block in review_blocks:
        if len(reviews) >= max_reviews:
            break

        match = re.match(r"(?P<rating>\d\.\d)\s+(?:[•·]\s*)?(?P<title>.*?)\s+Review for:\s+(?P<rest>.*)", block)
        if not match:
            continue

        rating = match.group("rating")
        title = normalize_space(match.group("title"))
        rest = match.group("rest")

        rest = re.split(r"Verified Purchase\s+(?:[•·]\s+)?[A-Za-z]{3},\s+\d{4}", rest)[0]
        rest = rest.split("Verified Purchase")[0]
        rest = re.sub(r"Helpful for\s+\d+(?:\s+\d+)?\s*$", "", rest).strip()

        author = ""
        author_match = re.search(
            r"(?P<body>.+?)\s+(?P<author>[A-Za-z][A-Za-z .]{1,60})\s*,\s*(?P<location>[A-Za-z][A-Za-z .-]{1,80})$",
            rest,
        )
        if author_match:
            possible_author = normalize_space(author_match.group("author"))
            if len(possible_author.split()) <= 6:
                author = possible_author
                rest = author_match.group("body").strip()

        review_text = normalize_space(rest)
        review_text = re.sub(r"^.*?Microphone\s+(?:Yes|No)\s*", "", review_text)
        review_text = review_text.strip("•·- ")

        if not review_text:
            review_text = title

        normalized_review = review_text.lower()
        if normalized_review in seen_reviews:
            continue
        seen_reviews.add(normalized_review)

        reviews.append(
            {
                "rating": rating,
                "title": title,
                "review": review_text,
                "author": author,
            }
        )

    return reviews


def scrape_reviews(session, review_url, max_reviews=50):
    reviews = []
    page = 1
    empty_pages = 0

    while len(reviews) < max_reviews and empty_pages < 2:
        page_url = add_or_replace_query_param(review_url, "page", page)
        html_text = fetch_page(session, page_url)
        page_reviews = extract_reviews_from_html(html_text, max_reviews=max_reviews - len(reviews))

        if not page_reviews:
            empty_pages += 1
            page += 1
            continue

        empty_pages = 0
        existing = {item["review"].lower() for item in reviews}
        for item in page_reviews:
            if item["review"].lower() not in existing:
                reviews.append(item)
                existing.add(item["review"].lower())
                if len(reviews) >= max_reviews:
                    break

        page += 1

    return reviews


def build_dataframe(reviews):
    df = pd.DataFrame(reviews)
    if df.empty:
        return df

    for column in ["title", "review", "author"]:
        if column not in df.columns:
            df[column] = ""

    df["title"] = df["title"].fillna("").map(clean_review_text)
    df["review"] = df["review"].fillna("").map(clean_review_text)
    df["author"] = df["author"].fillna("").map(normalize_space)

    df = df[(df["title"] != "") | (df["review"] != "")].copy()
    df = df.drop_duplicates(subset=["review"]).reset_index(drop=True)
    df["combined_text"] = (df["title"] + " " + df["review"]).str.replace(r"\s+", " ", regex=True).str.strip()
    return df


def load_reviews_from_csv(input_csv):
    df = pd.read_csv(input_csv)

    if "review" not in df.columns:
        if "combined_text" in df.columns:
            df["review"] = df["combined_text"]
        else:
            raise ValueError("Input CSV must contain either a review column or a combined_text column.")

    if "title" not in df.columns:
        df["title"] = ""
    if "author" not in df.columns:
        df["author"] = ""

    return build_dataframe(df[["rating", "title", "review", "author"]] if "rating" in df.columns else df[["title", "review", "author"]])


def create_embeddings(texts, model_name="all-MiniLM-L6-v2"):
    texts = list(texts)
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        return model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    except Exception as exc:
        from sklearn.feature_extraction.text import HashingVectorizer

        print(f"SentenceTransformer model could not be loaded ({exc}). Falling back to local hashing embeddings.")
        vectorizer = HashingVectorizer(n_features=384, alternate_sign=False)
        return np.asarray(vectorizer.transform(texts).todense(), dtype=np.float32)


def save_outputs(df, embeddings, output_dir, prefix):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / f"{prefix}_reviews.csv"
    embeddings_path = output_path / f"{prefix}_embeddings.npy"
    merged_csv_path = output_path / f"{prefix}_reviews_with_embeddings.csv"

    df.to_csv(csv_path, index=False)
    np.save(embeddings_path, embeddings)

    df_copy = df.copy()
    df_copy["embedding_index"] = list(range(len(df_copy)))
    df_copy["embedding"] = [json.dumps(np.asarray(row, dtype=np.float32).round(6).tolist()) for row in embeddings]
    df_copy.to_csv(merged_csv_path, index=False)

    return csv_path, embeddings_path, merged_csv_path


def main():
    parser = argparse.ArgumentParser(description="Scrape Flipkart reviews and convert them into embeddings.")
    parser.add_argument("--product", help="Product search text", default=None)
    parser.add_argument("--url", help="Direct Flipkart product URL", default=None)
    parser.add_argument("--input_csv", help="Existing reviews CSV to embed directly", default=None)
    parser.add_argument("--max_reviews", type=int, default=20, help="Maximum number of reviews to collect")
    parser.add_argument("--headless", action="store_true", help="Legacy argument kept for compatibility")
    parser.add_argument("--output_dir", default="output", help="Directory where CSV and NPY files will be saved")
    parser.add_argument("--prefix", default=None, help="Optional file name prefix for generated output files")
    parser.add_argument("--model_name", default="all-MiniLM-L6-v2", help="SentenceTransformer model for embeddings")
    parser.add_argument("--driver_path", default=None, help="Legacy argument kept for compatibility")
    args = parser.parse_args()

    if args.input_csv:
        df = load_reviews_from_csv(args.input_csv)
        prefix_source = args.prefix or Path(args.input_csv).stem
    else:
        if not args.product and not args.url:
            user_input = input("Enter Flipkart product name: ").strip()
            if not user_input:
                raise ValueError("Provide --product, --url, or --input_csv.")
            args.product = user_input

        prefix_source = args.prefix or args.product or "flipkart_reviews"
        session = requests.Session()
        product_url = args.url if args.url else get_product_url(session, args.product)
        review_url = get_review_url(session, product_url)

        print(f"Product page: {product_url}")
        print(f"Review page: {review_url}")

        reviews = scrape_reviews(session, review_url, max_reviews=args.max_reviews)
        if not reviews:
            raise RuntimeError("No reviews were found on the product page.")
        df = build_dataframe(reviews)

    prefix = sanitize_name(prefix_source)
    embeddings = create_embeddings(df["combined_text"].tolist(), model_name=args.model_name)
    csv_path, embeddings_path, merged_csv_path = save_outputs(df, embeddings, args.output_dir, prefix)

    print(f"Saved {len(df)} reviews")
    print(f"CSV file: {csv_path}")
    print(f"Embeddings file: {embeddings_path}")
    print(f"Merged file: {merged_csv_path}")


if __name__ == "__main__":
    main()

