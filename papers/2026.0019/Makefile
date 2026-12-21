.PHONY: verify artifacts pdf test

PYTHON ?= /opt/homebrew/opt/python@3.14/bin/python3.14
TECTONIC ?= /opt/homebrew/bin/tectonic

artifacts:
	SOURCE_DATE_EPOCH=0 PYTHONDONTWRITEBYTECODE=1 $(PYTHON) code/generate_artifacts.py

pdf: artifacts
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test:
	shasum -a 256 code/data/receipts.json code/data/frontier_scaleup_0019_rlvr_obf_cot_8b.json
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m pytest -W error -o cache_dir=/tmp/pytest_2026_0019 -v tests/
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -O -m pytest -W error -W "default:assertions not in test modules or plugins:pytest.PytestConfigWarning" -o cache_dir=/tmp/pytest_2026_0019 -v tests/

verify: artifacts pdf test
