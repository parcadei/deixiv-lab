.PHONY: verify build test

PYTHON ?= /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC ?= /opt/homebrew/bin/tectonic

verify:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) code/generate_artifacts.py
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -q -W error
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -O -m pytest -q -W error -W ignore::pytest.PytestConfigWarning

build:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) code/generate_artifacts.py
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -q -W error
