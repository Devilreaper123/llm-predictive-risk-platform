import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SEC_DIR = PROJECT_ROOT / "data" / "sec_filings"
SEC_RAW_ROOT = SEC_DIR / "sec-edgar-filings"
OUT_DIR = PROJECT_ROOT / "data" / "sec_filings_extracted"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Generic ITEM heading pattern
ITEM_PATTERN = re.compile(
    r"\bITEM\s+(\d+[A]?)\.\s+([A-Z][A-Z\s,'&\-]+)",
    re.IGNORECASE
)


def extract_between(head: str, text: str) -> str | None:
    """
    Extract section starting at ITEM head (e.g. 'ITEM 1A. RISK FACTORS')
    until the next ITEM heading.
    """
    match_head = re.search(head, text, flags=re.IGNORECASE)
    if not match_head:
        return None

    start = match_head.start()

    next_item = None
    for m in ITEM_PATTERN.finditer(text, pos=start + 10):
        next_item = m
        break

    end = next_item.start() if next_item else len(text)
    section = text[start:end].strip()
    return section or None


def extract_risk_and_mdna(text: str) -> str:
    """
    Try to extract:
      - ITEM 1A. RISK FACTORS
      - ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS
    """
    normalized = re.sub(r"\s+", " ", text)

    risk = extract_between(r"ITEM\s+1A\.\s+RISK FACTORS", normalized)
    mdna = extract_between(
        r"ITEM\s+7\.\s+MANAGEMENT['’]S DISCUSSION AND ANALYSIS",
        normalized
    )

    sections = []
    if risk:
        sections.append("=== ITEM 1A. RISK FACTORS ===\n" + risk)
    if mdna:
        sections.append("=== ITEM 7. MD&A ===\n" + mdna)

    if not sections:
        fallback = normalized[:20000]
        return "=== RAW EXCERPT (FALLBACK) ===\n" + fallback

    return "\n\n".join(sections)


def process_full_submission(path: Path):
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"Failed to read {path}: {e}")
        return

    try:
        ticker = path.parent.parent.parent.name   # AAPL
        accession = path.parent.name              # 0000...
    except IndexError:
        ticker = "UNKNOWN"
        accession = "UNKNOWN"

    cleaned = extract_risk_and_mdna(text)

    out_name = f"{ticker}_{accession}.txt"
    out_path = OUT_DIR / out_name
    out_path.write_text(cleaned, encoding="utf-8")

    print(f"✔ Extracted sections to {out_path}")


def main():
    if not SEC_RAW_ROOT.exists():
        print(f"No SEC raw folder at {SEC_RAW_ROOT}")
        return

    files = list(SEC_RAW_ROOT.rglob("full-submission.txt"))
    if not files:
        print(f"No full-submission.txt found under {SEC_RAW_ROOT}")
        return

    print(f"Found {len(files)} full-submission.txt files to process.")

    for idx, path in enumerate(files, start=1):
        print(f"[{idx}/{len(files)}] Processing {path}")
        process_full_submission(path)

    print("\nDone extracting sections.")


if __name__ == "__main__":
    main()
