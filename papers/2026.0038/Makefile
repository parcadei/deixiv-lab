export PYTHONDONTWRITEBYTECODE = 1
.PHONY: verify
verify:
	lean lean/LegibleReasoning.lean
	lean lean/HybridWorldlineReset.lean
	uv run --no-project --with matplotlib python code/make_figures.py
	/opt/homebrew/bin/tectonic paper/main.tex
	cp paper/main.pdf deixiv/main.pdf
	pytest -q -W error
