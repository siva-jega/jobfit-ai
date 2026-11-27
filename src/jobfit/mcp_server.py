"""MCP server: lets Claude Desktop, Claude Code or any MCP-capable agent call JobFit as tools.

Run over stdio:
    jobfit mcp

Claude Desktop config (claude_desktop_config.json):
    {"mcpServers": {"jobfit": {"command": "jobfit", "args": ["mcp"]}}}
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from jobfit.extract import LexicalExtractor
from jobfit.match import gap_report, match
from jobfit.parsing import read_document

server = MCPServer(
    name="jobfit",
    version="0.1.0",
    instructions=(
        "Tools for comparing a resume to a job description. Use match_resume_to_job for a fit score "
        "and skill gaps, extract_skills to list skills in any text, and read_resume_file to load a "
        "resume from a local PDF, DOCX or text file."
    ),
)
_extractor = LexicalExtractor()


@server.tool()
def extract_skills(text: str) -> list[str]:
    """List the technical skills mentioned in a resume or job description."""
    return sorted(_extractor.extract(text).names())


@server.tool()
def match_resume_to_job(resume_text: str, job_text: str) -> dict:
    """Score how well a resume fits a job (0-100) and list matched, substitutable and missing skills."""
    return match(resume_text, job_text, extractor=_extractor).model_dump()


@server.tool()
def skill_gap_report(resume_text: str, job_text: str) -> str:
    """Plain-language summary of a resume's fit for a job: score, matches and missing must-haves."""
    return gap_report(match(resume_text, job_text, extractor=_extractor))


@server.tool()
def read_resume_file(path: str) -> str:
    """Read the text of a local resume or job description file (.pdf, .docx, .txt, .md)."""
    return read_document(path)


def main() -> None:
    server.run("stdio")
