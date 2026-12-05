.PHONY: run test

run:
	docker build -t yubi-challenge-2 .
	docker run --rm yubi-challenge-2

test:
	docker build -t yubi-challenge-2 .
	docker run --rm yubi-challenge-2 python -m pytest -v
