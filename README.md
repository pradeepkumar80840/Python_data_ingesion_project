# Flipkart Review Embedding Project

This project scrapes product reviews from Flipkart, stores them in a dataframe, and generates embeddings for later NLP or vector search work.

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Search by product name:

```bash
python flipkart_review_scraper.py --product "boat rockerz 255" --max_reviews 20
```

Use a direct product URL:

```bash
python flipkart_review_scraper.py --url "https://www.flipkart.com/..." --max_reviews 20
```

You can also run the script without arguments and enter the product name interactively.

## Optional Arguments

- `--output_dir`: folder where output files will be stored
- `--prefix`: custom file prefix for saved files
- `--model_name`: embedding model name from SentenceTransformers
- `--headless`: kept only for backward compatibility
- `--driver_path`: kept only for backward compatibility

## Output

The script creates files inside the selected output folder:

- review CSV with metadata
- NumPy embedding array
- merged CSV containing the review rows and embedding index

## Search the Reviews

After embeddings are created, you can query them semantically:

```bash
python review_semantic_search.py --csv output_cleaned/iphone_17_agentic_ai_reviews_with_embeddings.csv --query "battery performance and camera" --top_k 5
```

## Cluster and Analyze Sentiment

You can also group similar reviews and inspect sentiment patterns:

```bash
python review_insights.py --csv output_cleaned/iphone_17_agentic_ai_reviews_with_embeddings.csv --clusters 3 --output_dir analysis_output
```

## Notes

- No Edge WebDriver is required anymore.
- If Flipkart blocks a direct HTTP request, the script automatically falls back to your installed Microsoft Edge through Playwright.
- If the transformer model cannot be downloaded, the script falls back to local hashing-based embeddings.
- Use responsibly and avoid aggressive repeated scraping.
