PYTHON ?= python

.DEFAULT_GOAL := help

.PHONY: help setup download tokenizer tokenize train judge sft judge-dpo dpo-v1 targeted-dpo dpo-v2 evaluate benchmark serve test all

help:
	@echo "FireLM - Training and Development Pipeline"
	@echo "make setup       Install dependencies"
	@echo "make all         Run complete training pipeline"
	@echo "make benchmark   Compare all four checkpoints"
	@echo "make serve       Start inference server"
	@echo "make test        Run unit tests"

setup:
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cu121
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .
	$(PYTHON) -m pip install datasets ollama pytest
	ollama pull qwen2.5:3b

download:
	$(PYTHON) scripts/download_data.py

tokenizer:
	$(PYTHON) -m nanogpt.tokenizers train \
		--vocab-size 10000 \
		--data-path data/raw

tokenize:
	$(PYTHON) -m nanogpt.tokenizers encode \
		--input-dir data/raw/ \
		--output-dir data/tokenized/

train:
	$(PYTHON) -m nanogpt.train_base

judge:
	$(PYTHON) -m nanogpt.judge \
		--instruct-data data/raw/TinyStories-Instruct.json \
		--output data/sft/aligned_pairs.json \
		--max-samples 1000

	$(PYTHON) -m nanogpt.judge1 \
		--instruct-data data/raw/TinyStories-Instruct.json \
		--output data/sft/aligned_pairs_1000.json \
		--max-samples 500

	$(PYTHON) -m nanogpt.merge_data

sft:
	$(PYTHON) -m nanogpt.train_sft \
		--config configs/sft_33M.yaml

judge-dpo:
	$(PYTHON) -m nanogpt.judge_dpo \
		--sft-checkpoint checkpoints/sft_model_33M.pt \
		--seed-data data/sft/merged_pairs.json \
		--output data/dpo/dpo_pairs.json \
		--max-pairs 500

dpo-v1:
	$(PYTHON) -m nanogpt.train_dpo \
		--sft-checkpoint checkpoints/sft_model_33M.pt \
		--dpo-data data/dpo/dpo_pairs.json \
		--save-path checkpoints/dpo_model_33M_v1.pt \
		--epochs 1 \
		--batch-size 2 \
		--grad-accum 4 \
		--lr 2e-6 \
		--beta 0.1

targeted-dpo:
	$(PYTHON) -m nanogpt.generate_targeted_dpo \
		--model-path checkpoints/dpo_model_33M_v1.pt \
		--seed-data data/sft/merged_pairs.json \
		--output data/dpo/targeted_dpo_pairs.json \
		--max-stories 100

dpo-v2:
	$(PYTHON) -m nanogpt.train_dpo \
		--sft-checkpoint checkpoints/dpo_model_33M_v1.pt \
		--dpo-data data/dpo/targeted_dpo_pairs.json \
		--save-path checkpoints/dpo_model_33M_v2.pt \
		--epochs 1 \
		--batch-size 2 \
		--grad-accum 4 \
		--lr 1e-6 \
		--beta 0.08

evaluate:
	$(PYTHON) -m nanogpt.evaluate \
		--checkpoint checkpoints/dpo_model_33M_v2.pt \
		--data-dir data/tokenized \
		--tokenizer-path tokenizer.json \
		--batch-size 16 \
		--iters 50

benchmark:
	$(PYTHON) evaluation/benchmark.py

serve:
	$(PYTHON) -m uvicorn app.main:app \
		--host 127.0.0.1 \
		--port 8000

test:
	$(PYTHON) -m pytest tests/ -v

all:
	$(MAKE) setup
	$(MAKE) download
	$(MAKE) tokenizer
	$(MAKE) tokenize
	$(MAKE) train
	$(MAKE) judge
	$(MAKE) sft
	$(MAKE) judge-dpo
	$(MAKE) dpo-v1
	$(MAKE) targeted-dpo
	$(MAKE) dpo-v2
	$(MAKE) evaluate
	$(MAKE) benchmark
	$(MAKE) test