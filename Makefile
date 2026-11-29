.PHONY: setup download tokenizer tokenize train judge sft serve test all

setup:
	pip install torch --index-url https://download.pytorch.org/whl/cu121
	pip install -r requirements.txt
	pip install -e .
	pip install datasets ollama
	ollama pull qwen2.5:3b

download:
	python scripts/download_data.py

tokenizer:
	python -m nanogpt.tokenizers train --vocab-size 10000 --data-path data/raw

tokenize:
	python -m nanogpt.tokenizers encode --input-dir data/raw/ --output-dir data/tokenized/

train:
	python -m nanogpt.train_base

judge:
	python -m nanogpt.judge --instruct-data data/raw/TinyStories-Instruct.json --output data/sft/aligned_pairs.json --max-samples 500
	python -m nanogpt.judge1 --instruct-data data/raw/TinyStories-Instruct.json --output data/sft/aligned_pairs_1000.json --max-samples 500
	python -m nanogpt.merge_data

sft:
	python -m nanogpt.train_sft --config configs/sft_33M.yaml

serve:
	uvicorn app.main:app --host 127.0.0.1 --port 8000

test:
	pytest -q

all:
	$(MAKE) setup
	$(MAKE) download
	$(MAKE) tokenizer
	$(MAKE) tokenize
	$(MAKE) train
	$(MAKE) judge
	$(MAKE) sft
	$(MAKE) serve