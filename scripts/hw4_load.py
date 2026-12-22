"""Нагрузочный тест сервиса судьи, два опыта. Ключей и сети не нужно.

``http``: сам сервис по HTTP в Docker с лимитами раннера (2 CPU, 1 ГБ).
B0 на заглушке модели с короткой задержкой; клиенты в цикле ставят
проверку и опрашивают её до конца, три серии на ступень. Вердикты
сверяются с эталоном той же проверки. Нужен собранный образ:
``docker build -t mlsd-judge:hw4 .``

``wave``: волна сдач перед дедлайном. Все сдачи потока приходят разом,
каждая проверка повторяет по времени и токенам случайную проверку прода
(``data/eda/runs.csv``), подставная модель держит квоту как у тарифа и
отвечает 429 сверх неё. Время ускорено в ``SCALE`` раз и в отчёте
пересчитано обратно в минуты.

    uv run python scripts/hw4_load.py http reports/hw4
    uv run python scripts/hw4_load.py wave reports/hw4
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
SCALE = 120
FAKE, SERVICE = 8091, 8092
TASK = {
    "work": {
        "files": {
            "README.md": "# Проект\n\nКак запустить: make run\n",
            "docs/glossary.md": "Глоссарий\n\nСдача: pull request по работе\n",
        }
    },
    "criteria": [
        {"id": f"c{i}", "text": t}
        for i, t in enumerate(
            [
                "В README описано, как запустить проект",
                "В репозитории есть глоссарий команды",
                "Настроена проверка на CI",
                "Есть тесты на основную логику",
            ]
        )
    ],
}


def q(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    if len(xs) == 1:
        return xs[0]
    return statistics.quantiles(xs, n=100, method="inclusive")[round(p * 100) - 1]


@contextmanager
def server(app: str, port: int, env: dict[str, str], app_dir: str = "src"):
    cmd = [sys.executable, "-m", "uvicorn", app, "--app-dir", app_dir]
    cmd += ["--port", str(port), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env})  # noqa: S603
    try:
        for _ in range(100):
            try:
                httpx.get(f"http://127.0.0.1:{port}/docs", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.1)
        yield proc
    finally:
        proc.terminate()
        proc.wait(10)


async def poll(c: httpx.AsyncClient, cid: str, every: float) -> dict:
    while True:
        view = (await c.get(f"/v1/checks/{cid}")).json()
        if view["status"] in ("done", "to_human"):
            return view
        await asyncio.sleep(every)


# опыт 1: сервис по HTTP


def verdicts_of(view: dict) -> list[tuple[str, str]]:
    return [(v["criterion"], v["state"]) for v in view["verdicts"]]


async def http_step(clients: int, seconds: float, expected: list) -> dict:
    """Ступень: ``clients`` в цикле ставят проверку и ждут её конца.

    В пропускную способность идут только проверки, законченные внутри
    окна; успех это не код 200, а вердикты, совпавшие с эталоном.
    """
    submit, total, codes = [], [], {}
    t0 = time.monotonic()
    stop = t0 + seconds
    done_in_window = wrong = 0

    async def client(c: httpx.AsyncClient) -> None:
        nonlocal done_in_window, wrong
        while time.monotonic() < stop:
            t = time.monotonic()
            r = await c.post("/v1/checks", json=TASK)
            submit.append(time.monotonic() - t)
            codes[r.status_code] = codes.get(r.status_code, 0) + 1
            if r.status_code != 202:
                await asyncio.sleep(float(r.headers.get("retry-after", "1")) / 30)
                continue
            view = await poll(c, r.json()["id"], 0.1)
            end = time.monotonic()
            total.append(end - t)
            codes[view["status"]] = codes.get(view["status"], 0) + 1
            if end <= stop:
                done_in_window += 1
            if verdicts_of(view) != expected:
                wrong += 1

    base = f"http://127.0.0.1:{SERVICE}"
    limits = httpx.Limits(max_connections=clients + 4)
    async with httpx.AsyncClient(base_url=base, timeout=60, limits=limits) as c:
        await asyncio.gather(*(client(c) for _ in range(clients)))
    return {
        "clients": clients,
        "checks_per_s": round(done_in_window / seconds, 2),
        "submit_p50_ms": round(q(submit, 0.5) * 1000, 1),
        "submit_p95_ms": round(q(submit, 0.95) * 1000, 1),
        "submit_p99_ms": round(q(submit, 0.99) * 1000, 1),
        "check_p50_s": round(q(total, 0.5), 2),
        "check_p95_s": round(q(total, 0.95), 2),
        "check_p99_s": round(q(total, 0.99), 2),
        "wrong_verdicts": wrong,
        "codes": codes,
    }


@contextmanager
def container(env: dict[str, str], cpus: str = "2", memory: str = "1g"):
    """Сервис в Docker с лимитами раннера из docker-compose.yml."""
    name = "hw4-load"
    args = ["docker", "run", "-d", "--rm", "--name", name, "--cpus", cpus]
    args += ["--memory", memory, "-p", f"{SERVICE}:8000"]
    for k, v in env.items():
        args += ["-e", f"{k}={v}"]
    subprocess.run([*args, "mlsd-judge:hw4"], check=True, capture_output=True)  # noqa: S603
    try:
        for _ in range(100):
            try:
                httpx.get(f"http://127.0.0.1:{SERVICE}/health", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.2)
        yield name
    finally:
        subprocess.run(  # noqa: S603
            ["docker", "stop", name],  # noqa: S607
            check=False,
            capture_output=True,
        )


class Sampler:
    """Раз в секунду CPU и память контейнера, пока идёт ступень."""

    def __init__(self, name: str) -> None:
        self.name, self.cpu, self.mem = name, [], []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        fmt = "{{.CPUPerc}} {{.MemUsage}}"
        while not self._stop.is_set():
            out = subprocess.run(  # noqa: S603
                ["docker", "stats", "--no-stream", "--format", fmt, self.name],  # noqa: S607
                capture_output=True,
                text=True,
                check=False,
            ).stdout.split()
            if out:
                self.cpu.append(float(out[0].rstrip("%")))
                mem = out[1]
                self.mem.append(float(mem[:-3]) * (1024 if mem.endswith("GiB") else 1))

    def __enter__(self) -> Sampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


def run_http(out: Path, series: int = 3, seconds: float = 20) -> list[dict]:
    env = {
        "JUDGE_ENGINE": "b0",
        "STUB_MEDIAN": "0.3",
        "JUDGE_WORKERS": "16",
        "JUDGE_LLM_LIMIT": "32",
        "JUDGE_MAX_QUEUE": "200",
    }
    steps = []
    with container(env) as name:
        # эталон: та же проверка одна; заглушка детерминирована по запросу
        with httpx.Client(base_url=f"http://127.0.0.1:{SERVICE}") as c:
            cid = c.post("/v1/checks", json=TASK).json()["id"]
            while (view := c.get(f"/v1/checks/{cid}").json())["status"] != "done":
                time.sleep(0.1)
        expected = verdicts_of(view)
        for clients in (1, 4, 16, 64, 256):
            for n in range(series):
                with Sampler(name) as s:
                    step = asyncio.run(http_step(clients, seconds, expected))
                step |= {
                    "series": n,
                    "cpu_p50": round(statistics.median(s.cpu), 1) if s.cpu else 0,
                    "mem_max_mb": round(max(s.mem), 1) if s.mem else 0,
                }
                print(step, flush=True)
                steps.append(step)
    save(
        out / "http.json",
        {
            "env": env,
            "limits": {"cpus": 2, "memory": "1g"},
            "seconds_per_step": seconds,
            "expected": expected,
            "steps": steps,
        },
    )
    return steps


# опыт 2: волна сдач


async def wave(n: int) -> dict:
    base = f"http://127.0.0.1:{SERVICE}"
    async with httpx.AsyncClient(base_url=base, timeout=30) as c:
        t0 = time.time()
        ids = [(await c.post("/v1/checks", json=TASK)).json()["id"] for _ in range(n)]
        views = await asyncio.gather(*(poll(c, i, 0.05) for i in ids))
        metrics = (await c.get("/metrics")).text
    to_min = SCALE / 60
    total = [(v["finished_at"] - v["created_at"]) * to_min for v in views]
    wait = [(v["started_at"] - v["created_at"]) * to_min for v in views]
    tokens = sum(sum(x["tokens_in"] for x in v["verdicts"]) for v in views)
    retries = next(
        float(line.split()[-1])
        for line in metrics.splitlines()
        if line.startswith("judge_check_retries_total")
    )
    return {
        "n": n,
        "wave_minutes": round((max(v["finished_at"] for v in views) - t0) * to_min, 1),
        "check_p50_min": round(q(total, 0.5), 1),
        "check_p95_min": round(q(total, 0.95), 1),
        "wait_p50_min": round(q(wait, 0.5), 1),
        "wait_p95_min": round(q(wait, 0.95), 1),
        "done": sum(v["status"] == "done" for v in views),
        "to_human": sum(v["status"] == "to_human" for v in views),
        "check_retries": int(retries),
        "tokens_in_m": round(tokens / 1e6, 1),
        "per_check_min": sorted(round(x, 2) for x in total),
    }


def wave_run(n: int, quota: int, workers: int, limit: int, retries: int = 5) -> dict:
    fake_env = {"FAKE_QUOTA": str(quota), "FAKE_SCALE": str(SCALE)}
    env = {
        "JUDGE_ENGINE": "replay",
        "LLM_BASE_URL": f"http://127.0.0.1:{FAKE}",
        "LLM_API_KEY": "fake",
        "JUDGE_WORKERS": str(workers),
        "JUDGE_LLM_LIMIT": str(limit),
        # потолки и паузы ускорены вместе со временем модели
        "JUDGE_DEADLINE": str(45 * 60 / SCALE),
        "JUDGE_BACKOFF": f"{30 / SCALE},{120 / SCALE}",
        "LLM_RETRY_PAUSE": str(2 / SCALE),
        "LLM_RETRIES": str(retries),
    }
    with (
        server("fake_llm:app", FAKE, fake_env, app_dir="scripts"),
        server("judge.service.app:app", SERVICE, env),
    ):
        res = asyncio.run(wave(n))
        res["llm"] = httpx.get(f"http://127.0.0.1:{FAKE}/stats").json()
    res |= {"quota": quota, "workers": workers, "limit": limit, "retries": retries}
    short = {k: v for k, v in res.items() if k != "per_check_min"}
    print(short, flush=True)
    return res


def run_wave(out: Path) -> list[dict]:
    runs = []
    # ограничитель: обработчиков больше квоты, потолок равен квоте или снят
    # пять повторов это около минуты ожидания при 429, десять около 34 минут
    for limit, retries in ((6, 5), (64, 5), (64, 10)):
        run = wave_run(40, quota=6, workers=12, limit=limit, retries=retries)
        runs.append(run | {"exp": "limit"})
    # масштаб: квота и обработчики растут вместе, волна одного и трёх потоков
    for n in (40, 120):
        for quota in (6, 12, 24, 48):
            runs.append(wave_run(n, quota, quota, quota) | {"exp": "scale"})
    save(out / "wave.json", {"scale": SCALE, "runs": runs})
    return runs


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    what, out = sys.argv[1], Path(sys.argv[2])
    if what in ("http", "all"):
        run_http(out)
    if what in ("wave", "all"):
        run_wave(out)
