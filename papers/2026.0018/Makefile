PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test clean

verify: artifacts pdf test
	@shasum -a 256 code/data/frontier_scaleup_0018_wta_sisa_14b.json code/data/op3_sisa_erasure_receipt.json code/data/op3b_wta_sisa_receipt.json code/data/key_margin_audit.json code/data/op3c_paraphrase_sisa_receipt.json code/FrozenEncoderSisaProofs.lean paper/generated_macros.tex deixiv/metadata.json deixiv/citation.bib paper/figures/*.pdf deixiv/fig*.png paper/main.pdf

artifacts:
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-2026-0018 SOURCE_DATE_EPOCH=0 $(PYTHON) code/generate_artifacts.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -W error -p no:cacheprovider -p no:asyncio -q tests
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -O -m pytest -W error -W ignore::pytest.PytestConfigWarning -p no:cacheprovider -p no:asyncio -q tests

clean:
	rm -f paper/main.aux paper/main.bbl paper/main.blg paper/main.log paper/main.out
