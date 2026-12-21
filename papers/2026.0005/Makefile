PY := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic
export SOURCE_DATE_EPOCH := 1766170560
export MPLBACKEND := Agg
export PYTHONHASHSEED := 0
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: all extract artifacts pdf test verify

all: verify

extract:
	$(PY) code/extract_receipts.py

artifacts:
	$(PY) code/generate_artifacts.py

pdf:
	$(TECTONIC) paper/main.tex
	$(PY) code/generate_artifacts.py

test:
	$(PY) -m pytest -p no:cacheprovider -q code/tests

verify: artifacts
	$(TECTONIC) paper/main.tex
	$(PY) code/generate_artifacts.py
	$(PY) -m pytest -p no:cacheprovider -q code/tests
	@shasum -a 256 code/data/receipts.json paper/generated_macros.tex paper/generated_tables.tex paper/figures/*.pdf deixiv/fig*.png deixiv/metadata.json deixiv/citation.bib
