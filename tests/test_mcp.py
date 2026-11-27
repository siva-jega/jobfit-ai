import os

import anyio

os.environ.setdefault("JOBFIT_EMBEDDINGS", "tfidf")

from jobfit.mcp_server import server  # noqa: E402


def test_tools_are_registered():
    names = {t.name for t in anyio.run(server.list_tools)}
    assert {"extract_skills", "match_resume_to_job", "skill_gap_report", "read_resume_file"} <= names


def test_extract_skills_tool():
    async def call():
        return await server.call_tool("extract_skills", {"text": "RAG with LangGraph on AWS"})

    result = anyio.run(call)
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert "LangGraph" in text and "Retrieval-Augmented Generation" in text
