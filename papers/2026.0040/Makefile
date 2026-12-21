export PYTHONDONTWRITEBYTECODE=1
export PYTEST_ADDOPTS=-p no:cacheprovider
.PHONY: verify
verify:
	lean -DwarningAsError=true lean/CryptoThreeLayer.lean
	python3.14 code/make_figures.py
	python3.14 code/plates.py
	/opt/homebrew/bin/tectonic paper/main.tex
	cp paper/main.pdf deixiv/main.pdf
	pytest -q -W error
