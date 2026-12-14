.PHONY: check eda data serve load

check:
	uv run pre-commit run --all-files

eda:
	uv sync --group eda
	cd notebooks && uv run python -m nbconvert --to notebook --execute --inplace eda.ipynb

# нужна закрытая выгрузка из платформы, у ревьюеров её нет
data:
	uv run python scripts/anonymize_eda.py data/raw/eda/export.json data/eda

# сервис судьи на заглушке модели: http://localhost:8000/docs
serve:
	uv run uvicorn judge.service.app:app --port 8000

# нагрузочный тест без ключей: сервис на заглушке и волна по следу прода,
# около 25 минут; числа и графики в reports/hw4
load:
	docker build -q -t mlsd-judge:hw4 .
	uv run python scripts/hw4_load.py all reports/hw4
	uv run --group load python scripts/hw4_plots.py reports/hw4
