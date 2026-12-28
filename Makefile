ARG := $(word 2, $(MAKECMDGOALS))
$(eval $(ARG):;@:)

sources = src tests
# Zensical needs Python 3.11 or later. A different environment keeps the Python version of `.venv`.
docs_run = UV_PROJECT_ENVIRONMENT=.venv-docs uv run --python 3.12 --no-default-groups --all-extras --group docs

clean-folders:
	rm -rf __pycache__ */__pycache__ */**/__pycache__ \
		.pytest_cache */.pytest_cache */**/.pytest_cache \
		.ruff_cache */.ruff_cache */**/.ruff_cache \
		.mypy_cache */.mypy_cache */**/.mypy_cache \
		site build dist htmlcov .coverage .tox

lint:
	uvx ruff version
	uvx ruff format $(sources)
	uvx ruff check $(sources) --fix
	uvx ruff clean
	# uv tool run rumdl check .

test:
	uv run --all-extras --group testing pytest tests src --doctest-modules --cov=src --cov=tests --cov-fail-under=95 -n auto

typing:
	uv run --group typing --all-extras ty check $(sources)
	uv run --group typing --all-extras pyrefly check $(sources)
	uv run --group typing --all-extras mypy $(sources)
	uv run --group typing --all-extras pyright $(sources)

check: lint test typing clean-folders

docs-serve:
	$(docs_run) zensical serve

# `--strict` ignores the examples that fail, so the output is checked also.
docs-build:
	@output=$$($(docs_run) zensical build --clean --strict 2>&1); status=$$?; \
	printf '%s\n' "$$output"; \
	if printf '%s\n' "$$output" | grep -q "markdown_exec:"; then \
		echo "A documentation example failed."; exit 1; \
	fi; \
	exit $$status

pypi-push:
	rm -rf dist
	uv build
	uv publish

get-version :
	@echo $(shell grep -m 1 version pyproject.toml | tr -s ' ' | tr -d '"' | tr -d "'" | cut -d' ' -f3)
