# Сервис судьи: B0 и заглушка модели без закрытого кода платформы
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
# след прода для JUDGE_ENGINE=replay, обезличенный, лежит в репозитории
COPY data/eda/runs.csv ./data/eda/runs.csv
RUN uv sync --frozen --no-dev
# работа студента недоверенная: сервис не работает от root
RUN useradd --create-home judge
USER judge
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uv", "run", "--no-sync", "uvicorn", "judge.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
