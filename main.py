"""
Main training script for RL-based query rewriting
"""

import argparse
import torch
from torch.utils.data import DataLoader
import json
import os

from policy_model import QueryRewritingPolicy
from evaluate import MSMARCOEvaluator, load_msmarco_data
from train_reinforce import REINFORCETrainer, QueryRewritingDataset


def main():
    parser = argparse.ArgumentParser(description="Train RL-based query rewriting model")
    
    # Data paths
    parser.add_argument("--queries_path", type=str, required=True,
                        help="Path to MS MARCO queries file (TSV: qid\\tquery)")
    parser.add_argument("--corpus_path", type=str, required=True,
                        help="Path to MS MARCO corpus file (TSV: docid\\ttext)")
    parser.add_argument("--qrels_path", type=str, required=True,
                        help="Path to MS MARCO qrels file (TSV: qid\\tQ0\\tdocid\\trelevance)")
    
    # Training parameters
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for training")
    parser.add_argument("--num_epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-5,
                        help="Learning rate")
    parser.add_argument("--baseline_alpha", type=float, default=0.9,
                        help="Smoothing factor for moving-average baseline")
    parser.add_argument("--reward_metric", type=str, default="MRR",
                        choices=["MRR", "Recall@10", "Recall@50", "NDCG@10", "NDCG@50"],
                        help="Metric to use as reward")
    
    # Model parameters
    parser.add_argument("--model_name", type=str, default="t5-small",
                        help="T5 model name")
    parser.add_argument("--max_length", type=int, default=64,
                        help="Maximum length of generated queries")
    
    # Data limits (for faster experimentation)
    parser.add_argument("--max_docs", type=int, default=None,
                        help="Maximum number of documents to load")
    parser.add_argument("--max_train_queries", type=int, default=1000,
                        help="Maximum number of training queries")
    parser.add_argument("--max_eval_queries", type=int, default=100,
                        help="Maximum number of evaluation queries")
    
    # Training settings
    parser.add_argument("--eval_every", type=int, default=50,
                        help="Evaluate every N steps")
    parser.add_argument("--save_dir", type=str, default="./checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--use_per_query_reward", action="store_true",
                        help="Use per-query rewards (slower but more accurate)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("RL-based Query Rewriting Training")
    print("=" * 80)
    print(f"Device: {args.device}")
    print(f"Model: {args.model_name}")
    print(f"Reward Metric: {args.reward_metric}")
    print("=" * 80)
    
    # Load MS MARCO data
    print("\nLoading MS MARCO dataset...")
    corpus, queries, qrels = load_msmarco_data(
        args.queries_path,
        args.corpus_path,
        args.qrels_path,
        max_docs=args.max_docs,
        max_queries=None  # We'll split manually
    )
    
    # Split queries into train and eval
    query_ids = list(queries.keys())
    train_query_ids = query_ids[:args.max_train_queries]
    eval_query_ids = query_ids[args.max_train_queries:args.max_train_queries + args.max_eval_queries]
    
    train_queries = [queries[qid] for qid in train_query_ids]
    eval_queries = [queries[qid] for qid in eval_query_ids]
    
    print(f"Training queries: {len(train_queries)}")
    print(f"Evaluation queries: {len(eval_queries)}")
    
    # Initialize evaluator
    print("\nInitializing evaluator...")
    evaluator = MSMARCOEvaluator(corpus, queries, qrels)
    
    # Evaluate baseline
    print("\nEvaluating baseline (original queries)...")
    baseline_metrics = evaluator.evaluate_baseline(train_query_ids[:100], top_k=100)
    print("Baseline Metrics:")
    for metric, value in baseline_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Initialize policy model
    print(f"\nInitializing policy model ({args.model_name})...")
    policy_model = QueryRewritingPolicy(
        model_name=args.model_name,
        device=args.device
    )
    
    # Initialize trainer
    print("\nInitializing REINFORCE trainer...")
    trainer = REINFORCETrainer(
        policy_model=policy_model,
        evaluator=evaluator,
        device=args.device,
        learning_rate=args.learning_rate,
        baseline_alpha=args.baseline_alpha,
        reward_metric=args.reward_metric
    )
    
    # Resume from checkpoint if specified
    if args.resume_from:
        print(f"\nResuming from checkpoint: {args.resume_from}")
        trainer.load_checkpoint(args.resume_from)
    
    # Create dataset and dataloader
    train_dataset = QueryRewritingDataset(train_queries, train_query_ids)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )
    
    # Train
    print("\nStarting training...")
    trainer.train(
        train_loader=train_loader,
        num_epochs=args.num_epochs,
        eval_every=args.eval_every,
        eval_queries=eval_queries,
        eval_query_ids=eval_query_ids,
        save_dir=args.save_dir,
        use_per_query_reward=args.use_per_query_reward
    )
    
    # Final evaluation
    print("\n" + "=" * 80)
    print("Final Evaluation")
    print("=" * 80)
    final_metrics = trainer.evaluate(eval_queries, eval_query_ids)
    print("Final Metrics:")
    for metric, value in final_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save final model
    final_checkpoint_path = os.path.join(args.save_dir, "final_model.pt")
    trainer.save_checkpoint(final_checkpoint_path, args.num_epochs, -1)
    print(f"\nFinal model saved to {final_checkpoint_path}")


if __name__ == "__main__":
    main()

