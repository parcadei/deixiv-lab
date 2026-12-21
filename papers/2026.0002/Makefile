PY := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test clean

artifacts:
	PYTHONDONTWRITEBYTECODE=1 SOURCE_DATE_EPOCH=0 $(PY) code/generate_artifacts.py

pdf: artifacts
	cd paper && SOURCE_DATE_EPOCH=0 $(TECTONIC) main.tex

test:
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -p no:cacheprovider -q tests

verify: artifacts
	cd paper && SOURCE_DATE_EPOCH=0 $(TECTONIC) main.tex
	PYTHONDONTWRITEBYTECODE=1 $(PY) -m pytest -p no:cacheprovider -q tests

clean:
	rm -f paper/main.pdf paper/generated_macros.tex paper/figures/*.pdf deixiv/fig*.png
