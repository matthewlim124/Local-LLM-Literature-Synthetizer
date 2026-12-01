import json
from pathlib import Path
from typing import List
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from src.schemas import AgentState, AuditRecord, PaperExtraction, ScreeningDecision
from src.tools import (
    compute_deterministic_gap_stats,
    export_artifacts,
    parse_pdf_pages,
    verify_extraction,
)

# Use "qwen3.5:2b" or "qwen3:4b" if `ollama ps` still shows CPU/GPU split on 4 GB VRAM
MODEL_NAME = "qwen3.5:4b"
MAX_RETRIES = 3

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0,
    num_ctx=4096,
    reasoning=False,
)
screening_llm = llm.with_structured_output(ScreeningDecision)
structured_llm = llm.with_structured_output(PaperExtraction)


def build_context_window(pages: List[dict], max_chars: int = 10000) -> str:
    """Keep abstract, intro, methods, and results within 4K local context budget."""
    parts = []
    total = 0
    for p in pages:
        block = f"\n--- PAGE {p['page']} ---\n{p['text']}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "".join(parts)


def ingest_node(state: AgentState) -> dict:
    idx = state["current_idx"]
    pdf_path = state["pdf_paths"][idx]
    print(f"\n[1/4 INGEST] ({idx + 1}/{len(state['pdf_paths'])}) Reading {Path(pdf_path).name}...", flush=True)
    pages = parse_pdf_pages(pdf_path)
    return {
        "current_pages": pages,
        "current_screening": None,
        "current_extraction": None,
        "verification_errors": [],
        "all_errors_for_paper": [],
        "retries": 0,
    }


def screen_node(state: AgentState) -> dict:
    """Upgrade 1: PRISMA Inclusion/Exclusion screening on Page 1 / Abstract only."""
    pdf_name = Path(state["pdf_paths"][state["current_idx"]]).name

    # v1 baseline skips PRISMA screening
    if state["mode"] == "v1":
        auto_inc = ScreeningDecision(
            title=pdf_name,
            year="Unknown",
            decision="INCLUDE",
            exclusion_reason="v1 baseline skips PRISMA screening",
        )
        return {"current_screening": auto_inc}

    first_page_text = state["current_pages"][0]["text"][:3500] if state["current_pages"] else ""
    prompt = (
        "You are a PRISMA systematic literature review screener.\n"
        f"INCLUSION CRITERIA: {state['inclusion_criteria']}\n\n"
        "Inspect the title and abstract below. Decide INCLUDE or EXCLUDE with a brief concrete reason.\n\n"
        f"PAGE 1 TEXT:\n{first_page_text}"
    )

    try:
        decision = screening_llm.invoke(prompt)
    except Exception as exc:
        # Fail-open to INCLUDE so schema glitches do not silently drop valid papers
        decision = ScreeningDecision(
            title=pdf_name,
            year="Unknown",
            decision="INCLUDE",
            exclusion_reason=f"Screening fallback (included): {exc}",
        )

    print(f"[2/4 SCREEN] {pdf_name} -> {decision.decision} ({decision.exclusion_reason})", flush=True)

    if decision.decision == "EXCLUDE":
        record = AuditRecord(
            filename=pdf_name,
            screening_decision="EXCLUDE",
            exclusion_reason=decision.exclusion_reason,
            status="EXCLUDED",
            retries_used=0,
            errors_caught=[],
            extraction=None,
        )
        return {
            "current_screening": decision,
            "audit_records": state["audit_records"] + [record],
            "current_idx": state["current_idx"] + 1,
        }

    return {"current_screening": decision}


def route_after_screen(state: AgentState) -> str:
    if state["current_screening"] and state["current_screening"].decision == "EXCLUDE":
        if state["current_idx"] < len(state["pdf_paths"]):
            return "next_paper"
        return "synthesize"
    return "extract"


def extract_node(state: AgentState) -> dict:
    print(f"[3/4 EXTRACT] Running {MODEL_NAME} (attempt {state['retries'] + 1}/{MAX_RETRIES})...", flush=True)
    context = build_context_window(state["current_pages"])
    feedback = ""
    if state["verification_errors"]:
        joined = "\n".join(f"- {e}" for e in state["verification_errors"])
        feedback = (
            "\n\nYOUR PREVIOUS EXTRACTION FAILED VERIFICATION. FIX THESE EXACT ERRORS:\n"
            f"{joined}\n"
            "Copy the evidence_quote verbatim (word-for-word) directly from the paper text."
        )

    prompt = (
        "You are a precise academic research extractor. Extract the required structured fields "
        "strictly from the paper below. Do not invent metrics or paraphrase the evidence_quote."
        f"{feedback}\n\nPAPER CONTENT:\n{context}"
    )

    try:
        result = structured_llm.invoke(prompt)
        return {"current_extraction": result, "verification_errors": []}
    except Exception as exc:
        err = f"Schema/JSON parse error: {exc}"
        return {
            "current_extraction": None,
            "verification_errors": [err],
            "all_errors_for_paper": state["all_errors_for_paper"] + [err],
        }


def verify_node(state: AgentState) -> dict:
    pdf_name = Path(state["pdf_paths"][state["current_idx"]]).name

    if state["mode"] == "v1":
        record = AuditRecord(
            filename=pdf_name,
            screening_decision="INCLUDE",
            exclusion_reason="v1 baseline",
            status="UNVERIFIED_V1",
            retries_used=0,
            errors_caught=[],
            extraction=state["current_extraction"],
        )
        return {
            "audit_records": state["audit_records"] + [record],
            "current_idx": state["current_idx"] + 1,
        }

    ext = state["current_extraction"]
    if ext is None:
        passed, errors = False, state["verification_errors"] or ["No extraction returned."]
    else:
        passed, errors = verify_extraction(ext, state["current_pages"])

    print(f"[4/4 VERIFY] {pdf_name} -> {'PASS' if passed else f'FAIL: {errors}'}", flush=True)

    if passed:
        record = AuditRecord(
            filename=pdf_name,
            screening_decision="INCLUDE",
            exclusion_reason="Meets inclusion criteria",
            status="VERIFIED",
            retries_used=state["retries"],
            errors_caught=state["all_errors_for_paper"],
            extraction=ext,
        )
        return {
            "verification_errors": [],
            "audit_records": state["audit_records"] + [record],
            "current_idx": state["current_idx"] + 1,
        }

    new_retries = state["retries"] + 1
    updated_all_errors = state["all_errors_for_paper"] + errors

    if new_retries >= MAX_RETRIES:
        print(f"[GATE] Escalating {pdf_name} to NEEDS_HUMAN_REVIEW.", flush=True)
        record = AuditRecord(
            filename=pdf_name,
            screening_decision="INCLUDE",
            exclusion_reason="Meets inclusion criteria",
            status="NEEDS_HUMAN_REVIEW",
            retries_used=new_retries,
            errors_caught=updated_all_errors,
            extraction=ext,
        )
        return {
            "retries": new_retries,
            "verification_errors": errors,
            "all_errors_for_paper": updated_all_errors,
            "audit_records": state["audit_records"] + [record],
            "current_idx": state["current_idx"] + 1,
        }

    return {
        "retries": new_retries,
        "verification_errors": errors,
        "all_errors_for_paper": updated_all_errors,
    }


def route_after_verify(state: AgentState) -> str:
    if state["verification_errors"] and state["retries"] < MAX_RETRIES:
        return "retry_extract"
    if state["current_idx"] < len(state["pdf_paths"]):
        return "next_paper"
    return "synthesize"


def synthesize_node(state: AgentState) -> dict:
    print("\n[SYNTHESIZE] Computing deterministic Pandas gap stats & compiling brief...", flush=True)
    records = state["audit_records"]
    gap_stats = compute_deterministic_gap_stats(records)
    funnel = gap_stats["prisma_funnel"]

    verified = [r for r in records if r.status in {"VERIFIED", "UNVERIFIED_V1"} and r.extraction]
    excluded = [r for r in records if r.status == "EXCLUDED"]
    escalated = [r for r in records if r.status == "NEEDS_HUMAN_REVIEW"]

    header_md = (
        "# ScholarLocal Auditable Literature Synthesis\n\n"
        f"**Inclusion Criteria:** {state['inclusion_criteria']}\n\n"
        "## PRISMA Screening & Verification Summary (Deterministic)\n"
        f"- **Total Screened:** {funnel['total_screened']}\n"
        f"- **Included:** {funnel['included']} | **Excluded:** {funnel['excluded']}\n"
        f"- **Verified Grounded:** {funnel['verified']} | **Escalated (HITL):** {funnel['escalated_hitl']}\n"
        f"- **Verification Pass Rate:** {funnel['verification_pass_rate_pct']}% | "
        f"**Self-Correction Retries:** {funnel['total_retries']}\n\n"
    )

    if verified:
        table_lines = [
            f"- {r.extraction.title} ({r.extraction.year}): Method={r.extraction.method}; "
            f"Dataset={r.extraction.dataset}; Metric={r.extraction.key_metric} "
            f"[Page {r.extraction.evidence_page}]"
            for r in verified
        ]
        synth_prompt = (
            "Write a concise Markdown literature synthesis strictly from the verified records and "
            "deterministic Pandas statistics below. Do NOT invent counts or papers.\n"
            "Include these 3 sections:\n"
            "1. ## Method & Dataset Trends\n"
            "2. ## Actionable Research Gaps & Contradictions (cite exact counts from the stats)\n"
            "3. ## Recommendations for Future Work\n\n"
            f"DETERMINISTIC PANDAS STATS:\n{json.dumps(gap_stats, indent=2)}\n\n"
            f"VERIFIED PAPERS:\n" + "\n".join(table_lines)
        )
        body_md = llm.invoke(synth_prompt).content
    else:
        body_md = "No included papers passed verification. Review the exclusion or escalation logs below.\n"

    brief = header_md + body_md

    if excluded:
        exc_lines = "\n".join(f"- `{r.filename}`: {r.exclusion_reason}" for r in excluded)
        brief += f"\n\n## PRISMA Exclusion Log\n{exc_lines}\n"

    if escalated:
        esc_lines = "\n".join(f"- `{r.filename}`: {r.errors_caught[-1]}" for r in escalated)
        brief += f"\n\n## Escalation Gate (Needs Human Review)\n{esc_lines}\n"

    export_artifacts(records, gap_stats, brief, state["inclusion_criteria"])
    return {"gap_stats": gap_stats, "final_brief": brief}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("ingest", ingest_node)
    g.add_node("screen", screen_node)
    g.add_node("extract", extract_node)
    g.add_node("verify", verify_node)
    g.add_node("synthesize", synthesize_node)

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "screen")
    g.add_conditional_edges(
        "screen",
        route_after_screen,
        {
            "extract": "extract",
            "next_paper": "ingest",
            "synthesize": "synthesize",
        },
    )
    g.add_edge("extract", "verify")
    g.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "retry_extract": "extract",
            "next_paper": "ingest",
            "synthesize": "synthesize",
        },
    )
    g.add_edge("synthesize", END)
    return g.compile()