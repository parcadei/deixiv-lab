.PHONY: verify artifacts pdf test

PYTHON ?= /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC ?= /opt/homebrew/bin/tectonic

artifacts:
	SOURCE_DATE_EPOCH=0 PYTHONDONTWRITEBYTECODE=1 $(PYTHON) code/generate_artifacts.py

pdf: artifacts
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -W error -o cache_dir=/tmp/pytest_2026_0017 -v tests/
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -O -m pytest -W error -W "ignore::pytest.PytestConfigWarning" -o cache_dir=/tmp/pytest_2026_0017 -q tests/

verify: artifacts pdf test
