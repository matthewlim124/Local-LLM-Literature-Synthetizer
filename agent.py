import glob
import json
import re
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from main import DEFAULT_CRITERIA
from src.graph import MODEL_NAME, build_graph
from src.tools import fetch_arxiv_papers, parse_pdf_pages


@tool
def list_local_papers() -> str:
    """List all PDF files currently stored in the local papers/ folder."""
    files = sorted(glob.glob("papers/*.pdf"))
    if not files:
        return "The papers/ folder is currently empty."
    return json.dumps([Path(f).name for f in files])


@tool
def download_arxiv_papers(topic: str, max_results: int = 3) -> str:
    """Search arXiv and download English research PDFs into papers/."""
    paths = fetch_arxiv_papers(topic=topic, out_dir="papers", max_results=max_results)
    return f"Downloaded {len(paths)} papers: {[Path(p).name for p in paths]}"


@tool
def run_verified_synthesis(mode: str = "v2", inclusion_criteria: str = DEFAULT_CRITERIA) -> str:
    """Run the full PRISMA screening, extraction, deterministic verification, Pandas gap analysis, and synthesis pipeline."""
    pdf_paths = sorted(glob.glob("papers/*.pdf"))
    if not pdf_paths:
        return "Cannot run synthesis: no PDFs in papers/. Download or add PDFs first."

    app = build_graph()
    result = app.invoke({
        "mode": mode,
        "inclusion_criteria": inclusion_criteria,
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
    return (
        f"PRISMA synthesis finished ({mode}). Saved to outputs/.\n"
        f"Deterministic analytics: {json.dumps(result['gap_stats'])}"
    )


@tool
def check_claim_against_papers(claim: str) -> str:
    """Upgrade 3: Audit a claim or metric against the Provenance Ledger (audit_log.json) and raw PDFs to return page-level verbatim proof."""
    keywords = [w.lower() for w in re.findall(r"[A-Za-z0-9.%-]{4,}", claim)]
    matches = []

    # 1. Check the Evidence Traceability Ledger first
    ledger_path = Path("outputs/audit_log.json")
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        for rec in ledger.get("records", []):
            ext = rec.get("extraction")
            if not ext:
                continue
            blob = json.dumps(ext).lower()
            score = sum(1 for kw in keywords if kw in blob)
            if score > 0:
                matches.append(
                    f"[LEDGER | {rec['filename']} | Status={rec['status']} | Page {ext['evidence_page']}] "
                    f"Metric: {ext['key_metric']} | Verbatim: \"{ext['evidence_quote']}\""
                )

    # 2. Cross-check raw PDF pages for exact verbatim excerpts
    for pdf_file in sorted(glob.glob("papers/*.pdf")):
        pages = parse_pdf_pages(pdf_file)
        for p in pages:
            lower_text = p["text"].lower()
            hit_kw = next((kw for kw in keywords if kw in lower_text), None)
            if hit_kw:
                idx = lower_text.find(hit_kw)
                snippet = p["text"][max(0, idx - 120) : idx + 220].replace("\n", " ")
                matches.append(f"[PDF | {Path(pdf_file).name} | Page {p['page']}] ...{snippet}...")
                break  # Top matching page per PDF

    return "\n".join(matches[:6]) if matches else f"No verbatim evidence found for claim: '{claim}'."


TOOLS = [list_local_papers, download_arxiv_papers, run_verified_synthesis, check_claim_against_papers]
TOOL_MAP = {t.name: t for t in TOOLS}

SYSTEM_PROMPT = (
    "You are ScholarLocal, an autonomous local PRISMA literature review agent. "
    "Use your tools to inspect local PDFs, fetch papers from arXiv when needed, run the verified "
    "PRISMA screening & gap-analysis pipeline, and audit specific claims back to exact PDF pages. "
    "Always ground your final response strictly in tool outputs."
)


def run_agent_loop():
    llm = ChatOllama(model=MODEL_NAME, temperature=0, num_ctx=4096, reasoning=False).bind_tools(TOOLS)
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    print("ScholarLocal PRISMA Agent ready. Type a goal (or 'exit' to quit).")
    while True:
        user_input = input("\nYou: ").strip()
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break
        messages.append(HumanMessage(content=user_input))

        for _ in range(6):
            response = llm.invoke(messages)
            messages.append(response)

            if not response.tool_calls:
                print(f"\nAgent: {response.content}")
                break

            for tc in response.tool_calls:
                name, args = tc["name"], tc["args"]
                print(f"  [AGENT TOOL CALL] {name}({args})", flush=True)
                try:
                    output = TOOL_MAP[name].invoke(args)
                except Exception as exc:
                    output = f"Tool error: {exc}"
                print(f"  [TOOL RESULT] {str(output)[:260]}", flush=True)
                messages.append(ToolMessage(content=str(output), tool_call_id=tc["id"]))


if __name__ == "__main__":
    run_agent_loop()