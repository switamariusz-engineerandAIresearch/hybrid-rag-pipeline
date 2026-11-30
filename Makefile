.PHONY: test eval

PYTHON ?= python

test:
	$(PYTHON) -m pytest -q

eval:
	$(PYTHON) -m hybrid_rag eval
