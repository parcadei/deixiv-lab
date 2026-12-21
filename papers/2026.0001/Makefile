PY := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: all artifacts pdf verify clean

all: verify

artifacts:
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 $(PY) code/generate_artifacts.py

pdf: paper/main.tex paper/references.bib paper/generated_macros.tex
	$(TECTONIC) paper/main.tex
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 $(PY) code/generate_artifacts.py

verify: artifacts pdf
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 $(PY) -m pytest -q code/test_receipts.py
	@H1=$$(shasum -a 256 code/data/receipts.json | awk '{print $$1}'); \
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 $(PY) code/generate_artifacts.py > /dev/null; \
	H2=$$(shasum -a 256 code/data/receipts.json | awk '{print $$1}'); \
	test "$$H1" = "$$H2" && echo "Determinism OK: receipts.json SHA-256 $$H1" || (echo "NON-DETERMINISTIC RECEIPTS"; exit 1)

clean:
	rm -f paper/main.pdf paper/figures/fig*.pdf deixiv/fig*.png
