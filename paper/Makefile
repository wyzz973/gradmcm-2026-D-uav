# 论文编译：make（完整编译）、make quick（只编译一次）、make clean
MAIN = main
all:
	xelatex -interaction=nonstopmode -halt-on-error $(MAIN).tex >/dev/null
	-bibtex $(MAIN) >/dev/null
	xelatex -interaction=nonstopmode -halt-on-error $(MAIN).tex >/dev/null
	xelatex -interaction=nonstopmode -halt-on-error $(MAIN).tex >/dev/null
	@grep -E "^!|LaTeX Warning: (Reference|Citation)|undefined" $(MAIN).log | sort -u | head -20 || true
quick:
	xelatex -interaction=nonstopmode -halt-on-error $(MAIN).tex >/dev/null
tables:
	cd .. && uv run python paper/tools/make_tables.py
clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.synctex.gz sections/*.aux
.PHONY: all quick tables clean
