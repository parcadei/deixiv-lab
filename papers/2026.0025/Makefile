PYTHON ?= python3.14
TECTONIC ?= /opt/homebrew/bin/tectonic
FRONTIER = code/data/frontier_scaleup_0025_0026_transcoder_darkmatter_14b.json
FRONTIER_SHA256 = dda63ffc354a18400ce7095f5e0440a8382c811e53625cc7115920d1c23400ad
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: verify artifacts assets pdf test check-receipts

verify: artifacts pdf test

check-receipts:
	printf '%s  %s\n' $(FRONTIER_SHA256) $(FRONTIER) | shasum -a 256 -c -

assets: artifacts

artifacts: check-receipts
	$(PYTHON) code/build_paper_assets.py

pdf:
	SOURCE_DATE_EPOCH=0 $(TECTONIC) -X compile paper/main.tex --outdir paper

test: check-receipts
	$(PYTHON) -m pytest -W error -v tests/
	$(PYTHON) -O -m pytest -W error -W "ignore:assertions not in test modules or plugins will be ignored:pytest.PytestConfigWarning" -v tests/
