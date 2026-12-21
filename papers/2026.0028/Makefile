PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf lean test

verify: artifacts pdf lean test

artifacts:
	SOURCE_DATE_EPOCH=0 $(PYTHON) code/generate_artifacts.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

lean:
	cat code/lean/WorldModelSurgery.lean | ~/.elan/bin/lean --stdin

test:
	printf '%s\n' \
	  '0cd03b56bb907dad19c9940f43a1df378bdc5d89124f91bc1047d156bb6c0825  code/data/v3_3_world_model_surgery_receipt.json' \
	  '771a90fe8957bcaf0c44b33a52a520cd9c858ef79785735195e506551ed6339c  code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json' | shasum -a 256 -c -
	$(PYTHON) -m pytest -W error
	$(PYTHON) -O -m pytest -W error -W 'ignore:assertions not in test modules or plugins will be ignored:pytest.PytestConfigWarning'
