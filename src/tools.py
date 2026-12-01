import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Tuple
import arxiv
import pandas as pd
import pymupdf4llm
from src.schemas import AuditRecord, PaperExtraction


def fetch_arxiv_papers(topic: str, out_dir: str = "papers", max_results: int = 3) -> List[str]:
    """Download top arXiv PDFs automatically for a given topic."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    client = arxiv.Client()
    search = arxiv.Search(query=topic, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
    downloaded = []
    for result in client.results(search):
        safe_id = result.get_short_id().replace("/", "_")
        filename = f"{safe_id}.pdf"
        path = result.download_pdf(dirpath=out_dir, filename=filename)
        downloaded.append(str(path))
    return downloaded


def parse_pdf_pages(pdf_path: str) -> List[dict]:
    """Convert PDF to page-level Markdown chunks without GPU overhead."""
    raw_chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
    pages = []
    for i, chunk in enumerate(raw_chunks):
        meta = chunk.get("metadata", {})
        pages.append({
            "page": meta.get("page", i + 1),
            "text": chunk.get("text", ""),
        })
    return pages


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_extraction(extraction: PaperExtraction, pages: List[dict]) -> Tuple[bool, List[str]]:
    """Deterministic checks: required fields + verbatim quote grounding."""
    errors = []

    for field_name in ["title", "method", "dataset", "key_metric", "evidence_quote"]:
        val = getattr(extraction, field_name, "").strip()
        if not val or val.lower() in {"n/a", "none", "unknown"}:
            errors.append(f"Field '{field_name}' is empty or placeholder.")

    if len(extraction.evidence_quote.split()) < 5:
        errors.append("evidence_quote is too short; copy a full 8-25 word verbatim phrase.")

    norm_quote = _normalize(extraction.evidence_quote)
    full_norm = _normalize(" ".join(p["text"] for p in pages))

    if norm_quote not in full_norm:
        errors.append(
            f"HALLUCINATION_RISK: evidence_quote '{extraction.evidence_quote[:60]}...' "
            "was NOT found verbatim in the PDF. Copy exact words from the text."
        )
    else:
        matched_pages = [p["page"] for p in pages if norm_quote in _normalize(p["text"])]
        if matched_pages and extraction.evidence_page not in matched_pages:
            errors.append(
                f"Wrong evidence_page ({extraction.evidence_page}); quote appears on page {matched_pages[0]}."
            )

    return (len(errors) == 0), errors


def compute_deterministic_gap_stats(records: List[AuditRecord]) -> dict:
    """Upgrade 2: Compute PRISMA funnel and dataset/year/method stats strictly in Pandas."""
    total = len(records)
    excluded = [r for r in records if r.status == "EXCLUDED"]
    included = [r for r in records if r.status != "EXCLUDED"]
    verified = [r for r in included if r.status == "VERIFIED"]
    escalated = [r for r in included if r.status == "NEEDS_HUMAN_REVIEW"]
    unverified_v1 = [r for r in included if r.status == "UNVERIFIED_V1"]

    pass_rate = round((len(verified) / len(included)) * 100, 1) if included else 0.0

    extracted_rows = [
        {
            "year": r.extraction.year.strip(),
            "dataset": r.extraction.dataset.strip(),
            "method": r.extraction.method.strip(),
        }
        for r in included
        if r.extraction is not None and r.status != "NEEDS_HUMAN_REVIEW"
    ]

    if extracted_rows:
        df = pd.DataFrame(extracted_rows)
        year_counts = df["year"].value_counts().to_dict()
        dataset_counts = df["dataset"].value_counts().to_dict()
        method_counts = df["method"].value_counts().to_dict()
    else:
        year_counts, dataset_counts, method_counts = {}, {}, {}

    return {
        "prisma_funnel": {
            "total_screened": total,
            "included": len(included),
            "excluded": len(excluded),
            "verified": len(verified),
            "escalated_hitl": len(escalated),
            "unverified_v1": len(unverified_v1),
            "verification_pass_rate_pct": pass_rate,
            "total_retries": sum(r.retries_used for r in records),
        },
        "year_distribution": year_counts,
        "dataset_frequency": dataset_counts,
        "method_frequency": method_counts,
        "exclusion_log": [
            {"filename": r.filename, "reason": r.exclusion_reason} for r in excluded
        ],
    }


def export_artifacts(
    records: List[AuditRecord],
    gap_stats: dict,
    brief_md: str,
    inclusion_criteria: str,
    out_dir: str = "outputs",
) -> None:
    """Export CSV matrix, BibTeX, Markdown brief, and Evidence Traceability Ledger."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    bib_entries = []

    for idx, rec in enumerate(records, start=1):
        ext = rec.extraction
        rows.append({
            "filename": rec.filename,
            "screening_decision": rec.screening_decision,
            "exclusion_reason": rec.exclusion_reason,
            "status": rec.status,
            "retries": rec.retries_used,
            "title": ext.title if ext else "N/A",
            "year": ext.year if ext else "N/A",
            "method": ext.method if ext else "N/A",
            "dataset": ext.dataset if ext else "N/A",
            "key_metric": ext.key_metric if ext else "N/A",
            "evidence_page": ext.evidence_page if ext else -1,
            "evidence_quote": ext.evidence_quote if ext else "",
        })

        if ext and rec.status in {"VERIFIED", "UNVERIFIED_V1"}:
            cite_key = f"paper{idx}_{re.sub(r'[^0-9]', '', ext.year) or 'nd'}"
            bib_entries.append(
                f"@article{{{cite_key},\n"
                f"  title={{{ext.title}}},\n"
                f"  author={{{ext.authors}}},\n"
                f"  year={{{ext.year}}}\n"
                f"}}\n"
            )

    pd.DataFrame(rows).to_csv(out / "comparison_matrix.csv", index=False)
    (out / "references.bib").write_text("\n".join(bib_entries), encoding="utf-8")
    (out / "synthesis_brief.md").write_text(brief_md, encoding="utf-8")

    # Upgrade 3: Evidence Traceability Ledger
    ledger = {
        "ledger_type": "ScholarLocal Zero-Hallucination Provenance Certificate",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inclusion_criteria": inclusion_criteria,
        "deterministic_analytics": gap_stats,
        "records": [r.model_dump() for r in records],
    }
    (out / "audit_log.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")