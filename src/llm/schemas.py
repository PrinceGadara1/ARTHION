"""
src/llm/schemas.py

Pydantic v2 output schemas for structured LLM stock analysis (Step 2.4-S6).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class StockAnalysis(BaseModel):
    """Structured equity-research summary generated strictly from grounded context."""

    macro_context: str
    company_developments: str
    risk_adjusted_view: str
    stance: Literal["BUY", "HOLD", "SELL"]
    confidence_pct: float = Field(ge=0.0, le=100.0)
    key_risks: list[str] = Field(max_length=3)
    cited_article_ids: list[str]


class NiftyDriver(BaseModel):
    """Single top SHAP feature contribution for a NIFTY prediction."""

    feature: str
    direction: Literal["up", "down"]


class NiftyNarrative(BaseModel):
    """Structured plain-English explanation of a NIFTY next-day model prediction."""

    headline: str
    explanation: str
    key_drivers: list[NiftyDriver] = Field(max_length=3)
    caveat: str
