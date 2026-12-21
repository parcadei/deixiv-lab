PY := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test clean

artifacts:
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SOURCE_DATE_EPOCH=0 $(PY) code/generate_artifacts.py

pdf: artifacts
	cd paper && $(TECTONIC) --keep-logs main.tex

test:
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -q -o addopts= -p no:cacheprovider code/test_artifacts.py

verify: artifacts pdf test
