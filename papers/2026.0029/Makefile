PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: all verify artifacts pdf test

all: verify

artifacts:
	$(PYTHON) code/generate_artifacts.py

pdf: artifacts
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	printf '%s\n' '771a90fe8957bcaf0c44b33a52a520cd9c858ef79785735195e506551ed6339c  code/data/frontier_scaleup_0027_0028_0029_agent_surgery_intent_14b.json' \
	  '7d9731bfd949bade8442f340ab42d13ff279d929cf3584c515af4dbaeaced635  code/data/v3_4_intent_abstraction_receipt.json' \
	  '65f8a5f09a68725172356c4167580fdd097033d23389f929f704eccbc2c5ab6b  code/data/IntentCausalAbstraction.lean' | shasum -a 256 -c -
	$(PYTHON) -m pytest -W error -v tests/
	$(PYTHON) -O -m pytest -W error -W "ignore:assertions not in test modules or plugins:pytest.PytestConfigWarning" -v tests/

verify: pdf test
