install:
	pip install -r requirements.txt -r requirements-dev.txt
train:
	python scripts/train.py
app:
	python app.py
test:
	pytest -q
