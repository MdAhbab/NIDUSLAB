"""CLI runner for extracting all tables and vector-drawn figures from the textbook PDF."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from app.config import get_settings
from app.contracts import EXPECTED_FIGURE_LABELS, EXPECTED_TABLE_LABELS
from app.visuals import (
    extract_all_tables,
    extract_and_render_figures,
    generate_figure_description_via_vlm,
    save_figures,
    save_tables,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for visual extraction."""
    parser = argparse.ArgumentParser(
        description="Extract all textbook tables and render all vector-drawn figures."
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Rasterization resolution in dots per inch (default: 300).",
    )
    parser.add_argument(
        "--regenerate-vlm",
        action="store_true",
        help="Regenerate figure descriptions through the configured Gemini vision model.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress full Markdown table dumps from standard output.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute table extraction, figure rendering, and JSON persistence."""
    args = parse_args()
    settings = get_settings()

    tables = extract_all_tables(
        pdf_path=settings.pdf_path,
        tables_dir=settings.tables_dir,
        dpi=args.dpi,
    )
    save_tables(tables, settings.tables_json_path)

    figures = extract_and_render_figures(
        pdf_path=settings.pdf_path,
        figures_dir=settings.figures_dir,
        dpi=args.dpi,
        existing_descriptions_path=settings.figure_descriptions_path,
    )

    if args.regenerate_vlm:
        if not settings.gemini_api_key:
            raise SystemExit("GEMINI_API_KEY must be set when using --regenerate-vlm.")
        updated_figures = []
        for fig in figures:
            img_abs = (PROJECT_ROOT / fig.image_path).resolve()
            new_desc = generate_figure_description_via_vlm(
                image_path=img_abs,
                label=fig.label,
                caption=fig.caption,
                extracted_labels=fig.extracted_labels,
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
            )
            updated_figures.append(fig.model_copy(update={"description": new_desc}))
        figures = updated_figures

    save_figures(figures, settings.figure_descriptions_path)

    table_labels = tuple(item.label for item in tables)
    figure_labels = tuple(item.label for item in figures)
    if table_labels != EXPECTED_TABLE_LABELS:
        raise SystemExit(
            f"Table label mismatch. Found {table_labels}, expected {EXPECTED_TABLE_LABELS}."
        )
    if figure_labels != EXPECTED_FIGURE_LABELS:
        raise SystemExit(
            f"Figure label mismatch. Found {figure_labels}, expected {EXPECTED_FIGURE_LABELS}."
        )

    if not args.quiet:
        print(f"Extracted {len(tables)} tables -> {settings.tables_json_path}")
        for tbl in tables:
            print(f"\n=== {tbl.label} | p.{tbl.page} | {tbl.section} ===")
            print(f"Caption: {tbl.caption}")
            print(f"Preview: {tbl.preview_image} | BBox: {tbl.bbox}")
            print(tbl.markdown)

        print(f"\nRendered {len(figures)} figures -> {settings.figure_descriptions_path}")
        for fig in figures:
            img_abs = (PROJECT_ROOT / fig.image_path).resolve()
            with Image.open(img_abs) as im:
                width, height = im.size
            print(
                f"  {fig.label:12s} | p.{fig.page:02d} | {fig.section:40s} | "
                f"{width:4d}x{height:4d}px | labels={len(fig.extracted_labels)}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
