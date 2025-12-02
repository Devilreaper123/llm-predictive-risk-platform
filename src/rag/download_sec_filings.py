import time
from pathlib import Path
import shutil
import csv

from sec_edgar_downloader import Downloader


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Where your final cleaned text files for RAG live
TARGET_SEC_DIR = PROJECT_ROOT / "data" / "sec_filings"

# Temporary raw SEC download root
RAW_SEC_DIR = PROJECT_ROOT / "sec_raw"

# CSV with top tickers: data/top_1000_tickers.csv (column: ticker)
TICKER_CSV = PROJECT_ROOT / "data" / "top_1000_tickers.csv"


def load_tickers(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Ticker CSV not found: {csv_path}")

    tickers = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "ticker" not in reader.fieldnames:
            raise ValueError("CSV must have a 'ticker' column")

        for row in reader:
            t = row["ticker"].strip().upper()
            if t:
                tickers.append(t)

    return tickers


def main():
    TARGET_SEC_DIR.mkdir(parents=True, exist_ok=True)
    RAW_SEC_DIR.mkdir(parents=True, exist_ok=True)

    tickers = load_tickers(TICKER_CSV)
    print(f"Loaded {len(tickers)} tickers from {TICKER_CSV}")

    dl = Downloader(str(RAW_SEC_DIR), email_address="ronitravikumarshahu@yopmail.com")

    for idx, ticker in enumerate(tickers, start=1):
        print(f"\n[{idx}/{len(tickers)}] Downloading 10-K for {ticker}...")

        try:
            # Download the most recent 10-K (amount=1)
            dl.get("10-K", ticker, limit=1)
        except Exception as e:
            print(f"  Failed to download for {ticker}: {e}")
            continue

        # Where sec-edgar-downloader puts files:
        # RAW_SEC_DIR/sec-edgar-filings/{TICKER}/10-K/*/full-submission.txt
        ticker_dir = RAW_SEC_DIR / "sec-edgar-filings" / ticker / "10-K"

        if not ticker_dir.exists():
            print(f"  No 10-K folder found for {ticker} at {ticker_dir}")
            continue

        # Find all full-submission.txt files under this ticker's 10-K path
        full_submissions = list(ticker_dir.glob("*/full-submission.txt"))

        if not full_submissions:
            print(f"  No full-submission.txt found for {ticker}")
            continue

        for i, src_path in enumerate(full_submissions, start=1):
            try:
                text = src_path.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                print(f"  Failed to read {src_path}: {e}")
                continue

            out_name = f"{ticker}_{i}.txt"
            out_path = TARGET_SEC_DIR / out_name

            out_path.write_text(text, encoding="utf-8")
            print(f"  Saved cleaned text to {out_path}")

        # Be polite to SEC servers
        time.sleep(0.2)

    print("\nDone downloading 10-K filings into:", TARGET_SEC_DIR)


if __name__ == "__main__":
    main()
