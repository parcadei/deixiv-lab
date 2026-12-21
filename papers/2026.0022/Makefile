PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test clean

verify: artifacts pdf test
	@shasum -a 256 code/data/op6_phase_z2_receipt.json code/Op6PhaseTensorZ2Genomics.lean paper/generated_macros.tex paper/generated_part_b_rows.tex paper/generated_part_a_kl_rows.tex paper/generated_part_a_drift_rows.tex paper/generated_per_model_rows.tex deixiv/metadata.json deixiv/citation.bib paper/figures/*.pdf deixiv/fig*.png paper/main.pdf

artifacts:
	PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-2026-0022 SOURCE_DATE_EPOCH=0 $(PYTHON) code/generate_artifacts.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -q -p no:cacheprovider tests

clean:
	rm -f paper/main.aux paper/main.bbl paper/main.blg paper/main.log paper/main.out
