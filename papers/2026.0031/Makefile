PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test

verify: artifacts test pdf

artifacts:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) code/generate_artifacts.py

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -W error -p no:cacheprovider -v tests/test_receipts.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper
