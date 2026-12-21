PYTHON := /opt/homebrew/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf pandoc test

verify: artifacts pdf pandoc test

artifacts:
	SOURCE_DATE_EPOCH=0 $(PYTHON) code/generate_artifacts.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper
	cp paper/main.pdf deixiv/main.pdf

pandoc:
	(cd paper && pandoc --from=latex --to=html5 --mathml main.tex --output=/tmp/check_0034.html)

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -o cache_dir=/tmp/pytest_cache_0034 -W error -v tests/
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -O -m pytest -o cache_dir=/tmp/pytest_cache_0034 -W error -W ignore::pytest.PytestConfigWarning -v tests/
