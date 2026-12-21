PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: all assets artifacts pdf test verify

all: assets pdf

assets: artifacts

artifacts:
	$(PYTHON) code/build_assets.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	$(PYTHON) -m pytest -W error
	$(PYTHON) -O -m pytest -W error -W 'ignore:assertions not in test modules or plugins:pytest.PytestConfigWarning'

verify: artifacts pdf test
	shasum -a 256 code/data/v3_2_agent_kv_receipt.json code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json paper/generated_macros.tex deixiv/metadata.json paper/main.pdf
