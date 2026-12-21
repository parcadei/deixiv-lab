PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test clean

verify: artifacts pdf test
	@shasum -a 256 code/data/op5_kfac_kuranishi_receipt.json code/data/frontier_scaleup_0021_oas_kfac_merge_14b.json paper/generated_macros.tex deixiv/metadata.json deixiv/explainer.json deixiv/citation.bib paper/figures/*.pdf deixiv/fig*.png paper/main.pdf

artifacts:
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-2026-0021 SOURCE_DATE_EPOCH=0 $(PYTHON) code/generate_artifacts.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -W error -q -p no:cacheprovider tests
	# Under -O pytest still rewrites test assertions; exempt only its startup notice.
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -O -m pytest -W error -W "ignore:assertions not in test modules or plugins:pytest.PytestConfigWarning" -q -p no:cacheprovider tests

clean:
	rm -f paper/main.aux paper/main.bbl paper/main.blg paper/main.log paper/main.out
