PY := .venv/bin/python

.PHONY: test analyze mock paper

test:
	$(PY) -m pytest -q

analyze:
	$(PY) scripts/analyze.py

# Five mock sessions on fake backends (skips sessions that already exist), then analysis.
mock:
	for i in 1 2 3 4 5; do \
	  ls data/mock/raw/M0$$i__* >/dev/null 2>&1 || \
	  $(PY) scripts/submit_session.py --session-id M0$$i --session-index $$i --mock; \
	done
	$(PY) scripts/analyze.py --mock

# Copies the current figures from results/ and builds paper/main.pdf.
paper:
	mkdir -p paper/figures
	cp results/figures/*.pdf paper/figures/
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
