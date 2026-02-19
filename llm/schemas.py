from pydantic import BaseModel


class DecomposedQuery(BaseModel):
    sub_queries: list[str]  # 2-5 items, each self-contained and searchable
    reasoning: str  # one sentence explaining the decomposition


class ReportSection(BaseModel):
    heading: str
    content: str  # 100-200 words
    source_indices: list[int]  # which sources this section draws from


class SourceCitation(BaseModel):
    index: int
    title: str
    url: str
    relevance_score: float


class ResearchReport(BaseModel):
    title: str
    summary: str  # 2-3 sentence executive summary
    sections: list[ReportSection]
    sources: list[SourceCitation]
    confidence: float  # 0-1, how well sources covered the query
