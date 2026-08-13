import json
from datetime import datetime, timezone
from typing import List, Optional
from pydantic import BaseModel, Field
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

# ---------------------------------------------------------------------------
# SQLAlchemy Database Model
# ---------------------------------------------------------------------------
class Labs(db.Model):
    __tablename__ = 'labs'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String(255), nullable=False, unique=True)
    description = db.Column(db.Text, nullable=True)
    aliases = db.Column(db.Text, nullable=True)          # JSON array of strings
    refined_query = db.Column(db.Text, nullable=True)
    search_text = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def get_aliases_list(self) -> List[str]:
        if not self.aliases:
            return []
        try:
            return json.loads(self.aliases)
        except Exception:
            return [self.aliases]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description or "",
            "aliases": self.get_aliases_list(),
            "refined_query": self.refined_query or "",
            "search_text": self.search_text or ""
        }


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class LabTest(BaseModel):
    id: int
    name: str
    aliases: List[str] = Field(default_factory=list)
    description: str = ""
    refined_query: str = ""
    search_text: str = ""


class RefinedLabQuery(BaseModel):
    original_query: str
    refined_query: str
    aliases: List[str] = Field(default_factory=list)
    description: str = ""


class LabQueryResult(BaseModel):
    original_query: str
    refined_query: str
    aliases: List[str] = Field(default_factory=list)
    description: str = ""
    fuzzy_results: List[dict] = Field(default_factory=list)
    semantic_results: List[dict] = Field(default_factory=list)


class MatchedLab(BaseModel):
    original_query: str
    lab_id: int
    canonical_name: str
    confidence: float
    reason: str


class LabResponse(BaseModel):
    labs: List[MatchedLab] = Field(default_factory=list)