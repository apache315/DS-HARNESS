.PHONY: check doctor data bench

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -q

doctor:
	uv run python cli.py doctor

data:
	uv run python -m benchmarks.make_benchmarks

bench: data
	uv run python -m benchmarks.run_benchmark
