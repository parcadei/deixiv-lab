.PHONY: verify artifacts pdf test

PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

artifacts:
	$(PYTHON) code/generate_artifacts.py

pdf: artifacts
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	printf '%s\n' '5433651287a4a7d208eef60e3866ded38b73b503276e754422c3a02a1ff838cd  code/data/frontier_scaleup_0030_huginn_latent_thought.json' 'c5cd316bb52b169fc3af6e2e4aa8c55d1901af379c80c31a7bd25c4d733b03ba  code/data/v3_5_continuous_thought_receipt.json' | shasum -a 256 -c
	$(PYTHON) -m pytest -W error -v tests
	$(PYTHON) -O -m pytest -W error -W "ignore:assertions not in test modules or plugins:pytest.PytestConfigWarning" -v tests

verify: artifacts pdf test
