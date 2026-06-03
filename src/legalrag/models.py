"""Definiert die Klassen der Datenmodelle."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Query:
    q_id: str
    text: str
    split: str


@dataclass(frozen=True)
class Qrel:
    q_id: str
    case_id: str
    split: str


@dataclass
class Case:
    case_id: str
    text: str
    slug: str | None = None


@dataclass(frozen=True)
class RankedResult:
    case_id: str
    score: float
    rank: int
