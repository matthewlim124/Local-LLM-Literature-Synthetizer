from typing import List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field


class ScreeningDecision(BaseModel):
    title: str = Field(..., description="Paper title from page 1")
    year: str = Field(..., description="Publication year (YYYY or Unknown)")
    decision: Literal["INCLUDE", "EXCLUDE"] = Field(
        ..., description="INCLUDE if the paper meets inclusion criteria, otherwise EXCLUDE"
    )
    exclusion_reason: str = Field(
        ...,
        description="Brief concrete reason if EXCLUDE; otherwise 'Meets inclusion criteria'",
    )


class PaperExtraction(BaseModel):
    title: str = Field(..., description="Exact title of the paper")
    authors: str = Field(..., description="First author et al. or full author list")
    year: str = Field(..., description="Publication year (YYYY or Unknown)")
    research_question: str = Field(..., description="Core problem addressed in 1-2 sentences")
    method: str = Field(..., description="Model, architecture, or methodology used")
    dataset: str = Field(..., description="Datasets evaluated in the paper")
    key_metric: str = Field(..., description="Primary quantitative result reported")
    evidence_quote: str = Field(
        ...,
        description="A verbatim 8-25 word excerpt copied directly from the paper supporting the key_metric",
    )
    evidence_page: int = Field(..., description="1-based page number where evidence_quote appears")


class AuditRecord(BaseModel):
    filename: str
    screening_decision: str  # "INCLUDE" or "EXCLUDE"
    exclusion_reason: str = ""
    status: str  # "VERIFIED", "EXCLUDED", "NEEDS_HUMAN_REVIEW", or "UNVERIFIED_V1"
    retries_used: int = 0
    errors_caught: List[str] = Field(default_factory=list)
    extraction: Optional[PaperExtraction] = None


class AgentState(TypedDict):
    mode: str  # "v1" (no screening/verifier) or "v2" (PRISMA + verification loop)
    inclusion_criteria: str
    pdf_paths: List[str]
    current_idx: int
    current_pages: List[dict]
    current_screening: Optional[ScreeningDecision]
    current_extraction: Optional[PaperExtraction]
    verification_errors: List[str]
    all_errors_for_paper: List[str]
    retries: int
    audit_records: List[AuditRecord]
    gap_stats: dict
    final_brief: str