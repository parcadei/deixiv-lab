PYTHON ?= /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC ?= /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test

verify: artifacts pdf test

artifacts:
	SOURCE_DATE_EPOCH=0 $(PYTHON) code/generate_artifacts.py

pdf: artifacts
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	$(PYTHON) -m pytest -W error tests/
	$(PYTHON) -O -m pytest -W error -W ignore::pytest.PytestConfigWarning tests/
