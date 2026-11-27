from jobfit.embeddings import TfidfSimilarity
from jobfit.extract import LexicalExtractor
from jobfit.match import gap_report, job_requirements, match, requirement_segments

JOB = (
    "AI Engineer. Must have: Python, RAG, Pinecone and FastAPI. "
    "Nice to have: LangGraph and Kubernetes. Experience with MCP is a plus."
)
SIM = TfidfSimilarity()
LEX = LexicalExtractor()


def test_must_and_nice_sections():
    reqs = job_requirements(JOB, LEX)
    assert reqs["Python"] is True and reqs["Pinecone"] is True
    assert reqs["LangGraph"] is False and reqs["Kubernetes"] is False
    assert reqs["Model Context Protocol"] is False  # inline "is a plus"


def test_text_before_any_header_is_must():
    assert requirement_segments("Python and SQL required daily.")[0][1] is True


def test_substitutes_get_partial_credit():
    result = match("Python, RAG and FastAPI with Milvus.", JOB, extractor=LEX, similarity=SIM)
    assert any(s.required == "Pinecone" and s.has == "Milvus" for s in result.substituted)
    assert "Pinecone" not in result.missing_must


def test_strong_resume_beats_unrelated_resume():
    strong = match("Python RAG service on FastAPI with Pinecone, LangGraph and Kubernetes.", JOB, LEX, SIM)
    weak = match("React and Next.js frontend developer.", JOB, LEX, SIM)
    assert strong.score > weak.score + 40
    assert weak.missing_must == ["FastAPI", "Pinecone", "Python", "Retrieval-Augmented Generation"]


def test_gap_report_mentions_missing_must_haves():
    report = gap_report(match("Python and FastAPI.", JOB, LEX, SIM))
    assert "Missing must-haves" in report and "Pinecone" in report
