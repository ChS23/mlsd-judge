"""Схемы задания и ответа.

Задание повторяет то, что центр платформы выдаёт судье: работа на
коммите и критерии со способом проверки. О курсе судья ничего не знает
(ФТ-9): всё, что нужно для решения, приходит в задании.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Check(BaseModel):
    find: str = ""
    good: str = ""
    bad: str = ""


class Criterion(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=4000)
    check: Check = Check()


class Repo(BaseModel):
    """Работа в git: сервис сам берёт её на нужном коммите."""

    url: str = Field(pattern=r"^https://")
    commit: str = Field(default="HEAD", max_length=64)


class Work(BaseModel):
    """Работа файлами или ссылкой на репозиторий, одно из двух."""

    files: dict[str, str] | None = None
    repo: Repo | None = None

    @model_validator(mode="after")
    def one_source(self) -> Work:
        if (self.files is None) == (self.repo is None):
            raise ValueError("нужно одно из двух: files или repo")
        return self


class Task(BaseModel):
    work: Work
    criteria: list[Criterion] = Field(min_length=1, max_length=100)


class State(StrEnum):
    closed = "closed"
    open = "open"
    unsure = "unsure"


class Quote(BaseModel):
    path: str
    line: int
    text: str


class Verdict(BaseModel):
    criterion: str
    state: State
    reason: str = ""
    quotes: list[Quote] = []
    # «не уверен» первой модели решила модель сильнее
    escalated: bool = False
    tokens_in: int = 0
    tokens_out: int = 0


Status = Literal["queued", "running", "done", "to_human"]


class CheckView(BaseModel):
    id: str
    status: Status
    attempt: int
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    verdicts: list[Verdict] = []
