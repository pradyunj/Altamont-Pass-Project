PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: check demo

check:
	$(PYTHON) -m py_compile config.py main.py model.py backend.py frontend.py research.py test.py
	$(PYTHON) -m unittest discover -v

demo:
	$(PYTHON) main.py demo --headless
