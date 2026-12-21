PYTHON := /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC := /opt/homebrew/bin/tectonic

.PHONY: verify artifacts pdf test

verify: artifacts pdf test

artifacts:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) code/generate_artifacts.py

test:
	printf '%s\n' 'dda63ffc354a18400ce7095f5e0440a8382c811e53625cc7115920d1c23400ad  code/data/frontier_scaleup_0025_0026_transcoder_darkmatter_14b.json' | shasum -a 256 -c -
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -W error -p no:cacheprovider -v tests/test_receipts.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -O -m pytest -W error -W "ignore:assertions not in test modules or plugins:pytest.PytestConfigWarning" -p no:cacheprovider -v tests/test_receipts.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper
