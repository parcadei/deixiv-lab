PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test clean

verify: artifacts test pdf
	@$(PYTHON) -c 'import json, re, subprocess; out = subprocess.check_output(["/opt/homebrew/bin/pdfinfo", "paper/main.pdf"], text=True); pages = int(re.search(r"Pages:\s+(\d+)", out).group(1)); p = "deixiv/metadata.json"; d = json.load(open(p)); assert d["pages"] == pages, "pages mismatch: metadata=" + str(d["pages"]) + " vs pdf=" + str(pages); print(f"PDF page count verified: {pages}")'

artifacts:
	PYTHONDONTWRITEBYTECODE=1 SOURCE_DATE_EPOCH=0 $(PYTHON) code/generate_artifacts.py

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -q -p no:cacheprovider code/tests

pdf:
	cd paper && SOURCE_DATE_EPOCH=0 $(TECTONIC) --keep-logs main.tex

clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/main.pdf
	rm -f paper/figures/fig*.pdf deixiv/fig*.png deixiv/metadata.json deixiv/citation.bib
	rm -f paper/generated_macros.tex paper/generated_tables.tex
