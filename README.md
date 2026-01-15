# RL-based Query Rewriting for BM25 Retrieval

This repository contains code for training a query rewriting model using Reinforcement Learning (REINFORCE) to optimize queries for BM25 retrieval on the MS MARCO dataset.

## Overview

The project implements:
1. **Policy Model**: T5-small for query rewriting with log-probability extraction
2. **REINFORCE Algorithm**: Training loop with moving-average baseline
3. **MS MARCO Evaluation**: Comprehensive evaluation using BM25 retrieval with metrics (MRR, Recall@k, NDCG@k)

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

The MS MARCO dataset is **not included** in this repository. You need to download it separately.

### Automatic Download (Recommended)

Use the provided script to download the dataset automatically:

```bash
python download_dataset.py --output_dir ./data --subset dev
```

This will download and save:
- `msmarco-dev-queries.tsv` - Development queries
- `msmarco-docs.tsv` - Full document corpus
- `msmarco-dev-qrels.tsv` - Relevance judgments

### Manual Download

If automatic download fails, you can download manually:

1. Visit: https://microsoft.github.io/msmarco/
2. Download:
   - `msmarco-docdev-queries.tsv.gz` (queries)
   - `msmarco-docdev-qrels.tsv.gz` (relevance judgments)
   - `msmarco-docs.tsv.gz` (document corpus)
3. Extract the files:
   ```bash
   gunzip msmarco-docdev-queries.tsv.gz
   gunzip msmarco-docdev-qrels.tsv.gz
   gunzip msmarco-docs.tsv.gz
   ```

**File Formats:**
- **Queries**: `qid\tquery_text` (one query per line)
- **Corpus**: `docid\tdocument_text` (one document per line)
- **QRELS**: `qid\tQ0\tdocid\trelevance_score` (one judgment per line)

**Note**: The full corpus is very large (~20GB uncompressed). For faster experimentation, you can use `--max_docs` to limit the number of documents loaded.

## Usage

### 0. Download Dataset

First, download the MS MARCO dataset:

```bash
python download_dataset.py --output_dir ./data --subset dev
```

This creates the required files in `./data/` directory.

### 1. Evaluate Baseline

First, evaluate the baseline performance using original queries:

```bash
python evaluate_baseline.py \
    --queries_path ./data/msmarco-dev-queries.tsv \
    --corpus_path ./data/msmarco-docs.tsv \
    --qrels_path ./data/msmarco-dev-qrels.tsv \
    --max_docs 10000 \
    --max_queries 1000 \
    --top_k 100 \
    --output_path baseline_results.json
```

### 2. Train RL Model

Train the RL-based query rewriting model:

```bash
python main.py \
    --queries_path ./data/msmarco-dev-queries.tsv \
    --corpus_path ./data/msmarco-docs.tsv \
    --qrels_path ./data/msmarco-dev-qrels.tsv \
    --batch_size 4 \
    --num_epochs 10 \
    --learning_rate 1e-5 \
    --baseline_alpha 0.9 \
    --reward_metric MRR \
    --max_docs 10000 \
    --max_train_queries 1000 \
    --max_eval_queries 100 \
    --eval_every 50 \
    --save_dir ./checkpoints \
    --device cuda
```

**Key Parameters:**
- `--reward_metric`: Metric to optimize (MRR, Recall@10, Recall@50, NDCG@10, NDCG@50)
- `--baseline_alpha`: Smoothing factor for moving-average baseline (0.9 recommended)
- `--use_per_query_reward`: Use per-query rewards (slower but more accurate)
- `--max_docs`: Limit documents for faster experimentation
- `--max_train_queries`: Number of training queries
- `--max_eval_queries`: Number of evaluation queries

### 3. Evaluate Trained Model

Evaluate a trained model checkpoint:

```bash
python evaluate_model.py \
    --queries_path ./data/msmarco-dev-queries.tsv \
    --corpus_path ./data/msmarco-docs.tsv \
    --qrels_path ./data/msmarco-dev-qrels.tsv \
    --checkpoint_path ./checkpoints/final_model.pt \
    --max_docs 10000 \
    --max_queries 1000 \
    --top_k 100 \
    --output_path model_results.json
```

## Architecture

### Policy Model (`policy_model.py`)

- **Model**: T5-small (can be changed to t5-base, t5-large, etc.)
- **Functionality**:
  - Generate rewritten queries
  - Extract log-probabilities for REINFORCE
  - Support for sampling and beam search

### REINFORCE Trainer (`train_reinforce.py`)

- **Algorithm**: REINFORCE with moving-average baseline
- **Features**:
  - Per-batch or per-query reward computation
  - Gradient clipping for stability
  - Automatic checkpointing
  - Training statistics tracking

### Evaluator (`evaluate.py`)

- **Retrieval**: BM25 using `rank-bm25`
- **Metrics**:
  - MRR (Mean Reciprocal Rank)
  - Recall@k (k = 1, 5, 10, 50, 100)
  - NDCG@k (k = 1, 5, 10, 50, 100)

## How REINFORCE Works

1. **Policy**: T5-small generates rewritten queries
2. **Reward**: BM25 retrieval performance (MRR, Recall@k, etc.)
3. **Baseline**: Moving-average baseline reduces variance
4. **Update**: Gradient update using `-log_prob * (reward - baseline)`

The moving-average baseline helps stabilize training by:
- Reducing variance in gradient estimates
- Providing a reference point for rewards
- Improving convergence speed

## Log-Probabilities

The policy model computes log-probabilities in two ways:

1. **During Generation**: Extracts log-probs from generation scores
2. **Post-Generation**: Computes log-probs via forward pass (more accurate)

The `get_log_probs_for_sequences()` method allows computing log-probs for specific input-output pairs.

## Example Output

```
Epoch 1 Summary:
  Average Reward: 0.2341
  Average Loss: -0.1234
  Average Baseline: 0.2300

Evaluating at step 50...
Eval metrics: {'MRR': 0.2456, 'Recall@10': 0.3421, 'NDCG@10': 0.2789}
```

## Tips for Training

1. **Start Small**: Use `--max_docs 10000` and `--max_train_queries 100` for initial experiments
2. **Monitor Baseline**: The baseline should gradually increase, indicating learning
3. **Reward Metric**: Start with MRR, then try Recall@10 or NDCG@10
4. **Per-Query Rewards**: Use `--use_per_query_reward` for more accurate but slower training
5. **Checkpointing**: Models are saved every `eval_every` steps

## File Structure

```
rl_query_rewrite/
├── policy_model.py          # T5-small policy model with log-prob extraction
├── evaluate.py              # MS MARCO evaluation with BM25
├── train_reinforce.py       # REINFORCE training loop
├── main.py                  # Main training script
├── evaluate_baseline.py     # Baseline evaluation script
├── evaluate_model.py        # Trained model evaluation script
├── download_dataset.py      # Dataset download script
├── example_usage.py         # Example usage script
├── requirements.txt         # Python dependencies
├── .gitignore              # Git ignore file
└── README.md               # This file
```

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{rl_query_rewrite,
  title={RL-based Query Rewriting for BM25 Retrieval},
  author={Your Name},
  year={2024}
}
```

## License

MIT License

