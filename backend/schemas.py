"""
Shared Pydantic models for the Universal History AI System.
Used across Level2+ for structured extraction, tool calling, and validation.
"""

from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Era(str, Enum):
    ancient      = "ancient"       # before 500 CE
    medieval     = "medieval"      # 500–1500 CE
    early_modern = "early_modern"  # 1500–1800 CE
    modern       = "modern"        # 1800+ CE


class HistoricalEvent(BaseModel):
    name:         str
    date:         str                          # e.g. "476 CE" or "3200 BCE"
    era:          Era
    region:       str
    causes:       list[str] = Field(min_length=1, max_length=5)
    effects:      list[str] = Field(min_length=1, max_length=5)
    key_figures:  list[str] = Field(default_factory=list)
    significance: str                          # one-sentence summary


class Empire(BaseModel):
    name:                  str
    founding_date:         str
    collapse_date:         Optional[str]  = None
    capital:               str
    peak_territory_km2:    Optional[int]  = None
    government_type:       str
    major_achievements:    list[str]
    collapse_reasons:      Optional[list[str]] = None


class HistoricalFigure(BaseModel):
    name:          str
    birth_date:    Optional[str] = None
    death_date:    Optional[str] = None
    civilization:  str
    role:          str                     # "emperor", "philosopher", "general"…
    key_actions:   list[str]
    legacy:        str                     # one-sentence legacy


class CausalityChain(BaseModel):
    """A chain of historical causality linking a trigger to an outcome."""
    trigger_event:       str
    intermediate_steps:  list[str] = Field(min_length=1, max_length=6)
    final_outcome:       str
    time_span:           str               # e.g. "~300 years"
    confidence:          float = Field(ge=0.0, le=1.0, description="0=speculative, 1=consensus")


class CivilizationComparison(BaseModel):
    civilization_a:     str
    civilization_b:     str
    similarities:       list[str]
    differences:        list[str]
    shared_influences:  list[str]
    verdict:            str                # one-sentence synthesis


class HistoricalAnalysis(BaseModel):
    """Full structured analysis output for a historical question."""
    question:           str
    time_period:        str
    key_events:         list[HistoricalEvent]
    key_figures:        list[HistoricalFigure]
    causality_chain:    Optional[CausalityChain] = None
    conclusion:         str
    confidence:         float = Field(ge=0.0, le=1.0)
    sources_used:       list[str] = Field(default_factory=list)
