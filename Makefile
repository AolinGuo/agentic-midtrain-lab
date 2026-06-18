.PHONY: demo test clean

demo:
	PYTHONPATH=src python -m agentic_midtrain_lab run-all --config configs/pipeline.json

test:
	PYTHONPATH=src python -m unittest discover -s tests

clean:
	rm -rf outputs .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

