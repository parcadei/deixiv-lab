PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic
export SOURCE_DATE_EPOCH := 0
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: verify receipts artifacts pdf test hashes

verify: receipts artifacts pdf test hashes

receipts:
	$(PYTHON) code/extract_receipts.py

artifacts:
	$(PYTHON) code/generate_artifacts.py

pdf:
	cd paper && SOURCE_DATE_EPOCH=0 $(TECTONIC) main.tex
	@cp paper/main.pdf deixiv/main.pdf
	@PAGES=$$(pdfinfo paper/main.pdf | awk '/^Pages:/ {print $$2}') && \
	$(PYTHON) -c "import json, pathlib; p=pathlib.Path('deixiv/metadata.json'); d=json.loads(p.read_text()); d['pages']=int('$$PAGES'); p.write_text(json.dumps(d, indent=2)+'\n')"

test:
	$(PYTHON) -m pytest -q tests

hashes:
	@shasum -a 256 code/data/receipts.json paper/generated_macros.tex deixiv/metadata.json deixiv/citation.bib paper/figures/*.pdf deixiv/fig*.png paper/main.pdf
