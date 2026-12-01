import argparse
import glob
import time
from src.graph import build_graph
from src.tools import fetch_arxiv_papers

DEFAULT_CRITERIA = (
    "Empirical study with quantitative experimental results published in 2020 or later "
    "(exclude pure survey/review papers without original experiments)."
)


def main():
    parser = argparse.ArgumentParser(description="ScholarLocal PRISMA Literature Synthesizer")
    parser.add_argument("--mode", choices=["v1", "v2"], default="v2")
    parser.add_argument("--topic", type=str, default=None, help="Optional arXiv topic to download")
    parser.add_argument("--max-papers", type=int, default=3)
    parser.add_argument("--criteria", type=str, default=DEFAULT_CRITERIA)
    args = parser.parse_args()

    if args.topic:
        print(f"Downloading up to {args.max_papers} papers for: {args.topic}")
        pdf_paths = fetch_arxiv_papers(args.topic, max_results=args.max_papers)
    else:
        pdf_paths = sorted(glob.glob("papers/*.pdf"))

    if not pdf_paths:
        raise SystemExit("No PDFs found. Put PDFs in ./papers or pass --topic.")

    app = build_graph()
    start_t = time.perf_counter()

    result = app.invoke({
        "mode": args.mode,
        "inclusion_criteria": args.criteria,
        "pdf_paths": pdf_paths,
        "current_idx": 0,
        "current_pages": [],
        "current_screening": None,
        "current_extraction": None,
        "verification_errors": [],
        "all_errors_for_paper": [],
        "retries": 0,
        "audit_records": [],
        "gap_stats": {},
        "final_brief": "",
    })

    elapsed = time.perf_counter() - start_t
    funnel = result["gap_stats"]["prisma_funnel"]

    print(f"\n=== Run Complete ({args.mode.upper()}) in {elapsed:.1f}s ===")
    print(f"Screened         : {funnel['total_screened']}")
    print(f"Included / Excl. : {funnel['included']} / {funnel['excluded']}")
    print(f"Verified         : {funnel['verified']} ({funnel['verification_pass_rate_pct']}%)")
    print(f"Escalated (HITL) : {funnel['escalated_hitl']}")
    print(f"Retries executed : {funnel['total_retries']}")
    print("Outputs saved to : ./outputs/ (comparison_matrix.csv, synthesis_brief.md, references.bib, audit_log.json)")


if __name__ == "__main__":
    main()