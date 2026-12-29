ARG := $(word 2, $(MAKECMDGOALS))
$(eval $(ARG):;@:)

sources = src tests docs/snippets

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
	uv run --all-extras --group docs zensical serve

# `--strict` ignores the examples that fail, so the output is checked also.
docs-build:
	@output=$$(uv run --all-extras --group docs zensical build --clean --strict 2>&1); status=$$?; \
	printf '%s\n' "$$output"; \
	if printf '%s\n' "$$output" | grep -q "markdown_exec:"; then \
		echo "A documentation example failed."; exit 1; \
	fi; \
	exit $$status

# The pushed tag starts the workflow that publishes to PyPI.
setup-release:
	python bump-version.py $(ARG)
	gh pr create --title "$$(git log -1 --format=%s)" --body "Bump version" --base main

get-version :
	@echo $(shell grep -m 1 version pyproject.toml | tr -s ' ' | tr -d '"' | tr -d "'" | cut -d' ' -f3)
