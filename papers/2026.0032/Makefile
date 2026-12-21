PYTHON := /opt/homebrew/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test

verify: artifacts pdf test

artifacts:
	SOURCE_DATE_EPOCH=0 $(PYTHON) scripts/build_artifacts.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper
	cp paper/main.pdf deixiv/main.pdf

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -o cache_dir=/tmp/pytest_cache_0032 -W error -v tests/
