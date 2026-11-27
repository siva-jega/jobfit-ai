"""HTTP API.

uvicorn jobfit.api:app --reload
open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from jobfit import __version__
from jobfit.extract import Extraction, ExtractionError, get_extractor
from jobfit.match import MatchResult, match

ExtractorName = Literal["dictionary", "lexical", "llm"]

app = FastAPI(title="JobFit", version=__version__, description="Resume-to-job skill matching with explainable scores.")


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)
    extractor: ExtractorName = "lexical"


class MatchRequest(BaseModel):
    resume_text: str = Field(min_length=1, max_length=50_000)
    job_text: str = Field(min_length=1, max_length=50_000)
    extractor: ExtractorName = "lexical"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/extract", response_model=Extraction)
def extract(req: ExtractRequest) -> Extraction:
    try:
        return get_extractor(req.extractor).extract(req.text)
    except ExtractionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/match", response_model=MatchResult)
def match_endpoint(req: MatchRequest) -> MatchResult:
    try:
        return match(req.resume_text, req.job_text, extractor=get_extractor(req.extractor))
    except ExtractionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
