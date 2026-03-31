from typing import List, Optional, TypedDict, Dict
from pydantic import BaseModel, Field

class TOCEntry(BaseModel):
    chapter_id: str
    title: str
    summary: str
    start_char: int
    end_char: int

class SyntheticTOC(BaseModel):
    entries: List[TOCEntry]
    topology: str

class AgentState(TypedDict):
    raw_text: str
    query: str
    synthetic_toc: Optional[SyntheticTOC]
    selected_chapter_id: Optional[str]
    vector_context: Optional[str]
    final_answer: Optional[str]
    is_verified: bool
