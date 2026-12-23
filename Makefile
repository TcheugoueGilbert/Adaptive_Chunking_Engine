.PHONY: install demo test serve docker
install:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
demo:
	python main.py
test:
	python -m pytest -q
serve:
	uvicorn api:app --host 0.0.0.0 --port 8000
docker:
	docker build -t adaptive-chunking . && docker run --rm -p 8000:8000 adaptive-chunking
