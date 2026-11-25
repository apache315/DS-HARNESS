.PHONY: check doctor ui data bench pipeline bench-pipeline bench-evaluator bench-general bench-real bench-public bench-relational bench-pii bench-large bench-hidden bench-toolbox

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -q

ui:
	uv run python cli.py ui

doctor:
	uv run python cli.py doctor

data:
	uv run python -m benchmarks.make_benchmarks

bench: data
	uv run python -m benchmarks.run_benchmark

pipeline:
	uv run python cli.py run --data data/credit_g.csv --goal "Prevedi se un richiedente di prestito sarà un cattivo pagatore (class = bad). Metrica ROC-AUC, soglia 0.75."

bench-pipeline: data
	uv run python -m benchmarks.run_pipeline_benchmark

bench-evaluator:
	uv run python -m benchmarks.run_evaluator_benchmark

bench-general:
	uv run python -m benchmarks.make_general
	uv run python -m benchmarks.run_general

bench-real:
	uv run python -m benchmarks.make_real
	uv run python -m benchmarks.run_real

bench-public:
	uv run python -m benchmarks.make_public
	uv run python -m benchmarks.run_real --data-dir benchmarks/data/public --expected-dir benchmarks/expected_public

bench-relational:
	uv run python -m benchmarks.make_relational
	uv run python -m benchmarks.run_real --data-dir benchmarks/data/relational --expected-dir benchmarks/expected_relational

bench-pii:
	uv run python -m benchmarks.make_pii
	uv run python -m benchmarks.run_real --data-dir benchmarks/data/pii --expected-dir benchmarks/expected_pii

bench-large:
	uv run python -m benchmarks.make_large
	uv run python -m benchmarks.run_real --data-dir benchmarks/data/large --expected-dir benchmarks/expected_large

bench-toolbox:
	uv run python -m benchmarks.make_toolbox
	uv run python -m benchmarks.run_real --data-dir benchmarks/data/toolbox --expected-dir benchmarks/expected_toolbox

bench-hidden:
	uv run python -m benchmarks.make_hidden
	uv run python -m benchmarks.run_real --data-dir benchmarks/data/hidden --expected-dir benchmarks/expected_hidden
