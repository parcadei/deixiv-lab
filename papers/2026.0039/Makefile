export PYTHONDONTWRITEBYTECODE=1
.PHONY: verify
verify:
	lean -DwarningAsError=true -DautoImplicit=false lean/InterlinguaAlgebra.lean
	lean -DwarningAsError=true -DautoImplicit=false lean/BelnapDoorwayGap.lean
	python3.14 code/make_figures.py
	/opt/homebrew/bin/tectonic paper/main.tex
	cp paper/main.pdf deixiv/main.pdf
	python3.14 code/make_figures.py --metadata
	pytest -q -W error
