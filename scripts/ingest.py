"""End-to-end ingestion script transforming Machine_Learning_Essentials.pdf into a hybrid index."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.chunker import CHUNKING_RATIONALE, build_chunks, save_chunks
from app.config import get_settings
from app.extractor import extract_all_pages, load_extracted_pages, save_extracted_pages
from app.retriever import HybridRetriever
from app.visuals import (
    extract_all_tables,
    extract_and_render_figures,
    load_figures,
    load_tables,
    save_figures,
    save_tables,
)


def run_ingestion(
    *,
    force_extract: bool = False,
    dpi: int = 300,
) -> dict[str, int | float | str]:
    """Execute text, table, figure, chunking, and hybrid index construction."""
    t0 = time.perf_counter()
    settings = get_settings()

    if not settings.pdf_path.exists():
        raise FileNotFoundError(f"Reference PDF not found: {settings.pdf_path}")

    if force_extract or not settings.extracted_pages_path.exists():
        pages = extract_all_pages(settings.pdf_path)
        save_extracted_pages(pages, settings.extracted_pages_path)
    else:
        pages = load_extracted_pages(settings.extracted_pages_path)

    if force_extract or not settings.tables_json_path.exists():
        tables = extract_all_tables(settings.pdf_path, settings.tables_dir, dpi=dpi)
        save_tables(tables, settings.tables_json_path)
    else:
        tables = load_tables(settings.tables_json_path)

    if force_extract or not settings.figure_descriptions_path.exists():
        figures = extract_and_render_figures(
            settings.pdf_path,
            settings.figures_dir,
            dpi=dpi,
            existing_descriptions_path=settings.figure_descriptions_path
            if settings.figure_descriptions_path.exists()
            else None,
        )
        save_figures(figures, settings.figure_descriptions_path)
    else:
        figures = load_figures(settings.figure_descriptions_path)

    chunks = build_chunks(pages, tables, figures)
    save_chunks(chunks, settings.chunks_json_path)

    retriever = HybridRetriever(
        embedding_model=settings.embedding_model,
        rrf_k=settings.rrf_k,
    )
    retriever.build(chunks)
    retriever.save(settings.index_dir)

    elapsed_s = round(time.perf_counter() - t0, 2)
    counts: dict[str, int] = {"text": 0, "table": 0, "figure": 0, "formula": 0}
    for chunk in chunks:
        counts[chunk.type] += 1

    return {
        "pages": len(pages),
        "tables": len(tables),
        "figures": len(figures),
        "chunks_total": len(chunks),
        "chunks_text": counts["text"],
        "chunks_table": counts["table"],
        "chunks_figure": counts["figure"],
        "chunks_formula": counts["formula"],
        "elapsed_seconds": elapsed_s,
        "embedding_model": settings.embedding_model,
    }


def main() -> None:
    """Parse CLI arguments and run the ingestion pipeline."""
    parser = argparse.ArgumentParser(
        description="Ingest Machine_Learning_Essentials.pdf into structure-aware chunks and a hybrid index."
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Re-extract pages, tables, and figure crops even when cached JSON artifacts exist.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Target rasterization resolution in DPI for figure and table crops.",
    )
    args = parser.parse_args()

    summary = run_ingestion(force_extract=args.force_extract, dpi=args.dpi)
    print("Ingestion complete:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  rationale: {CHUNKING_RATIONALE[:140]}...")


if __name__ == "__main__":
    main()
