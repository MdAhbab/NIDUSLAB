"""CLI entry point to extract all pages from Machine_Learning_Essentials.pdf."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.extractor import extract_all_pages, save_extracted_pages


def _parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments overriding configured PDF and JSON paths."""
    parser = argparse.ArgumentParser(
        description="Extract structured page text, callouts, and formulas from the textbook PDF."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Optional override path to Machine_Learning_Essentials.pdf.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional override output path for extracted_pages.json.",
    )
    return parser.parse_args()


def main() -> int:
    """Run PDF extraction, write data/extracted_pages.json, and print audit counts."""
    args = _parse_args()
    settings = get_settings()
    pdf_path = args.pdf.resolve() if args.pdf else settings.pdf_path
    output_path = args.output.resolve() if args.output else settings.extracted_pages_path

    records = extract_all_pages(pdf_path)
    save_extracted_pages(records, output_path)

    raw_json = output_path.read_text(encoding="utf-8")
    em_dash_count = raw_json.count("\u2014")
    total_blocks = sum(len(r.blocks) for r in records)
    total_formulas = sum(len(r.formulas) for r in records)
    numbered_eqs = [f.equation_id for r in records for f in r.formulas if f.equation_id]
    total_worked = sum(len(r.worked_examples) for r in records)
    total_tables = sum(len(r.table_labels) for r in records)
    total_figures = sum(len(r.figure_labels) for r in records)

    print(f"Extracted {len(records)} pages to {output_path}")
    print(f"Text blocks: {total_blocks}")
    print(f"Worked examples: {total_worked}")
    print(f"Formulas: {total_formulas} (numbered equations: {', '.join(numbered_eqs)})")
    print(f"Table labels detected: {total_tables}")
    print(f"Figure labels detected: {total_figures}")
    print(f"Em-dash characters in JSON: {em_dash_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
