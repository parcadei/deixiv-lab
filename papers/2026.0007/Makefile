PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test clean

verify: artifacts pdf test
	@shasum -a 256 code/data/receipts.json paper/figures/*.pdf paper/main.pdf

artifacts:
	MPLBACKEND=Agg PYTHONHASHSEED=0 SOURCE_DATE_EPOCH=1797638400 $(PYTHON) code/generate_artifacts.py

pdf:
	cd paper && SOURCE_DATE_EPOCH=1797638400 $(TECTONIC) main.tex

test:
	$(PYTHON) -m pytest -q -p no:cacheprovider code/tests/test_paper_invariants.py

clean:
	rm -f paper/main.pdf paper/generated_macros.tex paper/figures/*.pdf deixiv/fig*.png deixiv/metadata.json deixiv/citation.bib
