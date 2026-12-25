"""The explicit record of one check. The verdict, score and report come from this and nothing else."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Status = Literal["running", "done", "error"]


class Usage(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class ToolRecord(BaseModel):
    ref: str | None
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    result: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    ref: str
    text: str
    where: str = ""


class RepoValue(BaseModel):
    """A value for a setting found in the released config, where the paper gives none."""
    value: str
    path: str
    ref: str


class SettingFinding(BaseModel):
    key: str
    status: Literal["stated", "vague", "missing"]
    value: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    decided_by: Literal["model", "scan"] = "model"


class ArtifactFinding(BaseModel):
    kind: str
    status: str
    note: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    decided_by: Literal["model", "scan"] = "model"


class Problem(BaseModel):
    category: str
    severity: Literal["high", "medium", "low"]
    what: str
    claim: list[Evidence] = Field(default_factory=list)  # what the paper says
    evidence: list[Evidence] = Field(default_factory=list)  # what speaks against it
    open_question: str = ""
    decided_by: Literal["model", "scan"] = "model"


class Rejected(BaseModel):
    what: str
    reason: str


class AuditState(BaseModel):
    model: str = ""
    status: Status = "running"
    stop_reason: str = ""

    paper_id: str | None = None
    title: str | None = None
    coverage: str | None = None
    out_of_scope: bool = False
    links: list[str] = Field(default_factory=list)

    tools: list[ToolRecord] = Field(default_factory=list)
    settings: dict[str, SettingFinding] = Field(default_factory=dict)
    artifacts: dict[str, ArtifactFinding] = Field(default_factory=dict)
    problems: list[Problem] = Field(default_factory=list)
    dismissed: list[Problem] = Field(default_factory=list)  # accusations the second reader threw out
    rejected: list[Rejected] = Field(default_factory=list)
    open_items: list[str] = Field(default_factory=list)  # settings or artifacts nothing could back up
    # Rejected attempts at a hard problem. Trying and failing to record one is doubt, not a clean result.
    hard_attempts: dict[str, int] = Field(default_factory=dict)
    unresolved_flags: list[str] = Field(default_factory=list)
    repo_values: dict[str, RepoValue] = Field(default_factory=dict)
    unchecked: list[str] = Field(default_factory=list)
    summary: str = ""
    usage: Usage = Field(default_factory=Usage)

    def tool_by_ref(self, ref: str) -> ToolRecord | None:
        return next((record for record in self.tools if record.ref == ref), None)

    def undecided(self) -> list[str]:
        return [key for key in self.open_items if key not in self.settings and key not in self.artifacts]
