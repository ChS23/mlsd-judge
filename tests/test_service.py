"""Сервис судьи: ручки, очередь с повторами, правило решения, клиент модели."""

import asyncio
import json
import os
import subprocess
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from judge.service.engine import B0
from judge.service.llm import Limited, OpenAICompatible, Reply
from judge.service.models import State, Task, Verdict
from judge.service.queue import Checks

WORK = {
    "README.md": "# Проект\n\nГлоссарий команды лежит в docs/glossary.md\n",
    "docs/glossary.md": "Глоссарий\n\nСдача: pull request по работе на коммите\n",
}
CRITERIA = [
    {"id": "glossary", "text": "В репозитории есть глоссарий команды"},
    {"id": "ci", "text": "Настроена проверка на CI", "check": {"bad": "нет workflow"}},
]


def task() -> Task:
    return Task.model_validate({"work": {"files": WORK}, "criteria": CRITERIA})


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("STUB_MEDIAN", "0.01")
    from judge.service.app import app

    with TestClient(app) as c:
        yield c


def test_check_goes_from_queue_to_verdicts(client):
    r = client.post("/v1/checks", json={"work": {"files": WORK}, "criteria": CRITERIA})
    assert r.status_code == 202
    cid = r.json()["id"]
    for _ in range(200):
        view = client.get(f"/v1/checks/{cid}").json()
        if view["status"] == "done":
            break
        time.sleep(0.02)
    assert view["status"] == "done"
    assert [v["criterion"] for v in view["verdicts"]] == ["glossary", "ci"]
    assert {v["state"] for v in view["verdicts"]} <= {"closed", "open", "unsure"}
    metrics = client.get("/metrics").text
    assert 'judge_checks_total{status="done"} 1' in metrics


def test_task_needs_exactly_one_source(client):
    both = {"files": WORK, "repo": {"url": "https://example.org/r.git"}}
    r = client.post("/v1/checks", json={"work": both, "criteria": CRITERIA})
    assert r.status_code == 422
    assert client.get("/v1/checks/nope").status_code == 404
    assert client.get("/health").json()["ok"] is True


class Broken:
    def __init__(self, delay: float = 0) -> None:
        self.calls, self.delay = 0, delay

    async def judge(self, task, work):
        self.calls += 1
        await asyncio.sleep(self.delay)
        raise RuntimeError("модель упала")


async def wait(checks: Checks, item_id: str) -> None:
    for _ in range(500):
        if checks.items[item_id].status in ("done", "to_human"):
            return
        await asyncio.sleep(0.01)
    raise AssertionError("проверка не закончилась")


async def test_three_failures_go_to_human_not_lost():
    engine = Broken()
    checks = Checks(engine, workers=2, deadline=5, backoff=(0.01, 0.01))
    checks.start()
    item = checks.submit(task())
    await wait(checks, item.id)
    await checks.stop()
    assert engine.calls == 3
    assert item.status == "to_human"
    assert [v.state for v in item.verdicts] == [State.unsure, State.unsure]
    assert checks.totals.retries == 2


async def test_deadline_cuts_a_hanging_check():
    checks = Checks(Broken(delay=10), workers=1, deadline=0.05, backoff=(0.01,))
    checks.start()
    item = checks.submit(task())
    await wait(checks, item.id)
    await checks.stop()
    assert item.status == "to_human"
    assert "TimeoutError" in (item.error or "")


async def test_path_outside_work_is_refused():
    class Ok:
        async def judge(self, task, work):
            return []

    bad = Task.model_validate(
        {"work": {"files": {"../escape.txt": "x"}}, "criteria": CRITERIA}
    )
    checks = Checks(Ok(), workers=1, deadline=5, backoff=(0.01,))
    checks.start()
    item = checks.submit(bad)
    await wait(checks, item.id)
    await checks.stop()
    assert item.status == "to_human"
    assert "путь вне работы" in (item.error or "")


class Scripted(Limited):
    """Модель с заранее заданными ответами по имени модели."""

    def __init__(self, answers: dict[str, list[dict]]) -> None:
        super().__init__(limit=4)
        self.answers = {k: list(v) for k, v in answers.items()}

    async def _call(self, model, system, user):
        return Reply(json.dumps(self.answers[model].pop(0), ensure_ascii=False), 10, 2)


async def judge_one(llm, **kw) -> Verdict:
    one = Task.model_validate({"work": {"files": WORK}, "criteria": CRITERIA[:1]})
    from judge.service.engine import checkout

    async with checkout(one.work) as w:
        return (await B0(llm, model="m", **kw).judge(one, w))[0]


async def test_closed_without_real_quote_is_unsure():
    fake = {"state": "closed", "quotes": [{"chunk": 1, "text": "этого текста нет"}]}
    v = await judge_one(Scripted({"m": [fake]}))
    assert v.state == State.unsure


async def test_closed_with_quote_from_work_keeps_quote():
    good = {
        "state": "closed",
        "quotes": [{"chunk": 1, "text": "Глоссарий команды лежит"}],
    }
    v = await judge_one(Scripted({"m": [good]}))
    assert v.state == State.closed
    assert v.quotes and v.quotes[0].path == "README.md"


async def test_samples_that_disagree_give_unsure():
    answers = [{"state": "open"}, {"state": "unsure"}, {"state": "closed"}]
    v = await judge_one(Scripted({"m": answers}), samples=3)
    assert v.state == State.unsure


async def test_unsure_goes_to_strong_model():
    llm = Scripted({"m": [{"state": "unsure"}], "strong": [{"state": "open"}]})
    v = await judge_one(llm, escalate_model="strong")
    assert v.state == State.open and v.escalated
    assert v.tokens_in == 20


async def test_strong_model_unsure_keeps_first_answer():
    llm = Scripted({"m": [{"state": "unsure"}], "strong": [{"state": "unsure"}]})
    v = await judge_one(llm, escalate_model="strong")
    assert v.state == State.unsure and not v.escalated


async def test_limit_caps_concurrent_calls():
    class Slow(Limited):
        peak = 0

        async def _call(self, model, system, user):
            Slow.peak = max(Slow.peak, self.stats.inflight)
            await asyncio.sleep(0.01)
            return Reply("{}")

    llm = Slow(limit=3)
    await asyncio.gather(*(llm.ask("m", "", "") for _ in range(20)))
    assert Slow.peak == 3


async def test_429_is_retried_then_answer_comes():
    codes = iter([429, 429, 200])

    def handler(request):
        code = next(codes)
        if code != 200:
            return httpx.Response(code)
        body = {"choices": [{"message": {"content": "{}"}}], "usage": {}}
        return httpx.Response(200, json=body)

    llm = OpenAICompatible(
        "https://llm.test", "k", limit=1, pause=0.001,
        transport=httpx.MockTransport(handler),
    )  # fmt: skip
    reply = await llm.ask("m", "s", "u")
    await llm.aclose()
    assert reply.content == "{}"
    assert llm.stats.calls == {"429": 2, "200": 1}


async def test_replay_repeats_prod_check_through_model_client():
    from pathlib import Path

    from judge.service.replay import Replay, load_trace

    trace = load_trace(Path("data/eda/runs.csv"))
    assert len(trace) > 100
    asks = []

    class Echo(Limited):
        async def _call(self, model, system, user):
            asks.append(json.loads(user))
            return Reply('{"state": "open"}', 7, 1)

    verdicts = await Replay(Echo(limit=2), [(600.0, 1000, 100)], calls=4).judge(
        task(), Path()
    )
    assert [a["seconds"] for a in asks] == [150.0] * 4
    assert [v.state for v in verdicts] == [State.open, State.open]
    assert verdicts[0].tokens_in == 28


@pytest.fixture
def stuck(monkeypatch):
    """Сервис без обработчиков и с очередью на одну проверку."""
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("JUDGE_WORKERS", "0")
    monkeypatch.setenv("JUDGE_MAX_QUEUE", "1")
    from judge.service.app import app

    with TestClient(app) as c:
        yield c


def test_full_queue_says_when_to_come_back(stuck):
    body = {"work": {"files": WORK}, "criteria": CRITERIA}
    assert stuck.post("/v1/checks", json=body).status_code == 202
    r = stuck.post("/v1/checks", json=body)
    assert r.status_code == 503
    assert r.headers["retry-after"] == "30"
    assert stuck.get("/ready").status_code == 503


def test_git_option_in_commit_is_refused(stuck):
    repo = {
        "url": "https://github.com/ChS23/mlsd-judge",
        "commit": "--pathspec-from-file=/etc/passwd",
    }
    r = stuck.post("/v1/checks", json={"work": {"repo": repo}, "criteria": CRITERIA})
    assert r.status_code == 422


def test_repo_only_from_allowed_hosts(stuck):
    repo = {"url": "https://10.0.0.1/internal.git"}
    r = stuck.post("/v1/checks", json={"work": {"repo": repo}, "criteria": CRITERIA})
    assert r.status_code == 422


def test_huge_body_is_cut_before_parsing(stuck):
    r = stuck.post(
        "/v1/checks",
        content=b"x" * 9_000_000,
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 413


def test_huge_body_without_length_is_cut_too(stuck):
    # тело генератором уходит частями, без Content-Length
    parts = (b"x" * 1_000_000 for _ in range(9))
    r = stuck.post(
        "/v1/checks", content=parts, headers={"content-type": "application/json"}
    )
    assert "content-length" not in r.request.headers
    assert r.status_code == 413


def test_small_body_in_parts_is_accepted(stuck):
    body = json.dumps({"work": {"files": WORK}, "criteria": CRITERIA}).encode()
    parts = (body[i : i + 10] for i in range(0, len(body), 10))
    r = stuck.post(
        "/v1/checks", content=parts, headers={"content-type": "application/json"}
    )
    assert r.status_code == 202


@pytest.fixture
def origin(tmp_path, monkeypatch):
    """Репозиторий на диске вместо GitHub: три файла, один коммит."""
    from judge.service import engine

    monkeypatch.setitem(engine.GIT_ENV, "GIT_ALLOW_PROTOCOL", "file")
    repo = tmp_path / "origin"
    (repo / "docs").mkdir(parents=True)
    (repo / "README.md").write_text("проект")
    (repo / "docs" / "a.md").write_text("текст " * 100)
    (repo / "photo.png").write_bytes(os.urandom(300_000))
    who = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
    for args in (("init", "-q"), ("add", "."), (*who, "commit", "-qm", "x")):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    return repo.as_uri()


async def test_repo_within_limits_is_checked_out(origin, tmp_path):
    from judge.service.engine import _fetch

    root = tmp_path / "work"
    await _fetch(root, origin, "HEAD")
    assert (root / "docs" / "a.md").read_text().startswith("текст")


@pytest.mark.parametrize(
    ("name", "value", "why"),
    [
        ("MAX_FILES", 2, "файлов"),
        ("MAX_CHARS", 100, "символов"),
        ("MAX_REPO_BYTES", 100_000, "МБ"),
    ],
)
async def test_big_repo_is_refused(origin, tmp_path, monkeypatch, name, value, why):
    from judge.service import engine

    monkeypatch.setattr(engine, name, value)
    root = tmp_path / "work"
    with pytest.raises(engine.TooBig, match=why):
        await engine._fetch(root, origin, "HEAD")
    if name == "MAX_FILES":
        assert not (root / "README.md").exists()  # отказ до выгрузки


async def test_big_repo_goes_to_human_without_retries():
    from judge.service.engine import TooBig

    class Big:
        async def judge(self, task, work):
            raise TooBig("больше потолка")

    checks = Checks(Big(), workers=1, deadline=5, backoff=(0, 0))
    checks.start()
    item = checks.submit(task())
    await wait(checks, item.id)
    await checks.stop()
    assert (item.status, item.attempt) == ("to_human", 1)


async def test_check_seconds_do_not_include_queue():
    class Fast:
        async def judge(self, task, work):
            return []

    checks = Checks(Fast(), workers=1, deadline=5)
    item = checks.submit(task())
    item.created_at -= 100  # как будто долго ждала
    checks.start()
    await wait(checks, item.id)
    await checks.stop()
    assert checks.totals.waited[0] >= 100
    assert checks.totals.seconds[0] < 5


def test_symlinks_from_repo_are_dropped(tmp_path):
    from judge.service.engine import _drop_links

    (tmp_path / "secret").write_text("ключ сервера")
    work = tmp_path / "work"
    (work / "docs").mkdir(parents=True)
    (work / "docs" / "notes.md").symlink_to(tmp_path / "secret")
    (work / "README.md").write_text("проект")
    _drop_links(work)
    assert sorted(p.name for p in work.rglob("*")) == ["README.md", "docs"]


async def test_retry_waits_for_room_in_full_queue():
    checks = Checks(Broken(), workers=0, deadline=5, max_queue=1)
    checks.queue.put_nowait("first")
    later = asyncio.create_task(checks._requeue("again", 0))
    await asyncio.sleep(0.01)
    assert not later.done()
    assert checks.queue.get_nowait() == "first"
    await later
    assert checks.queue.get_nowait() == "again"


async def test_finished_checks_are_forgotten_after_keep():
    class Ok:
        async def judge(self, task, work):
            return []

    checks = Checks(Ok(), workers=1, deadline=5, keep=0)
    checks.start()
    item = checks.submit(task())
    for _ in range(200):
        if item.id not in checks.items:
            break
        await asyncio.sleep(0.01)
    await checks.stop()
    assert item.status == "done"
    assert item.id not in checks.items


async def test_cancel_while_waiting_does_not_leak_metric():
    class Hang(Limited):
        async def _call(self, model, system, user):
            await asyncio.sleep(10)

    llm = Hang(limit=1)
    first = asyncio.create_task(llm.ask("m", "", ""))
    second = asyncio.create_task(llm.ask("m", "", ""))
    await asyncio.sleep(0.01)
    assert llm.stats.waiting == 1
    second.cancel()
    first.cancel()
    await asyncio.gather(first, second, return_exceptions=True)
    assert llm.stats.waiting == 0
    assert llm.stats.inflight == 0


async def test_failed_criterion_stops_the_others():
    class Mixed(Limited):
        started = 0

        async def _call(self, model, system, user):
            Mixed.started += 1
            if "глоссарий" in user:
                raise RuntimeError("модель упала")
            await asyncio.sleep(10)
            return Reply("{}")

    from judge.service.engine import checkout

    t = task()
    async with checkout(t.work) as w:
        with pytest.raises(ExceptionGroup):
            await asyncio.wait_for(B0(Mixed(limit=4), model="m").judge(t, w), 2)
