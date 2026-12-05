.PHONY: help install dev test demo models clean

help:
	@echo "make install   install the package and its dependencies"
	@echo "make dev       install with test dependencies"
	@echo "make test      run the test suite"
	@echo "make demo      run the pipeline on the bundled sample image"
	@echo "make models    download the recognition model (39 MB)"

install:
	python -m pip install -e .

dev:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

demo:
	python -m facelab demo -o out

models:
	python -m facelab models --download recognition

clean:
	rm -rf out .pytest_cache **/__pycache__ *.egg-info
