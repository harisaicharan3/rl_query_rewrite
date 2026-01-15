"""
Model evaluation script
Evaluates trained RL model on MS MARCO dataset
"""

import argparse
import torch
from policy_model import QueryRewritingPolicy
from evaluate import MSMARCOEvaluator, load_msmarco_data
from train_reinforce import REINFORCETrainer
import json


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained RL model on MS MARCO")
    
    # Data paths
    parser.add_argument("--queries_path", type=str, required=True,
                        help="Path to MS MARCO queries file (TSV: qid\\tquery)")
    parser.add_argument("--corpus_path", type=str, required=True,
                        help="Path to MS MARCO corpus file (TSV: docid\\ttext)")
    parser.add_argument("--qrels_path", type=str, required=True,
                        help="Path to MS MARCO qrels file (TSV: qid\\tQ0\\tdocid\\trelevance)")
    
    # Model parameters
    parser.add_argument("--checkpoint_path", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--model_name", type=str, default="t5-small",
                        help="T5 model name")
    
    # Evaluation parameters
    parser.add_argument("--max_docs", type=int, default=None,
                        help="Maximum number of documents to load")
    parser.add_argument("--max_queries", type=int, default=None,
                        help="Maximum number of queries to evaluate")
    parser.add_argument("--top_k", type=int, default=100,
                        help="Number of top documents to retrieve")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to save evaluation results (JSON)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("RL Model Evaluation on MS MARCO")
    print("=" * 80)
    print(f"Device: {args.device}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print("=" * 80)
    
    # Load MS MARCO data
    print("\nLoading MS MARCO dataset...")
    corpus, queries, qrels = load_msmarco_data(
        args.queries_path,
        args.corpus_path,
        args.qrels_path,
        max_docs=args.max_docs,
        max_queries=args.max_queries
    )
    
    # Initialize evaluator
    print("\nInitializing evaluator...")
    evaluator = MSMARCOEvaluator(corpus, queries, qrels)
    
    # Initialize policy model
    print(f"\nInitializing policy model ({args.model_name})...")
    policy_model = QueryRewritingPolicy(
        model_name=args.model_name,
        device=args.device
    )
    
    # Initialize trainer (to load checkpoint)
    trainer = REINFORCETrainer(
        policy_model=policy_model,
        evaluator=evaluator,
        device=args.device
    )
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint_path}...")
    trainer.load_checkpoint(args.checkpoint_path)
    
    # Evaluate
    print("\nEvaluating model...")
    query_ids = list(queries.keys())
    eval_queries = [queries[qid] for qid in query_ids]
    
    metrics = trainer.evaluate(eval_queries, query_ids)
    
    # Print results
    print("\n" + "=" * 80)
    print("Model Evaluation Results")
    print("=" * 80)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    print("=" * 80)
    
    # Save results
    if args.output_path:
        results = {
            "metrics": metrics,
            "num_queries": len(query_ids),
            "num_docs": len(corpus),
            "top_k": args.top_k,
            "checkpoint": args.checkpoint_path
        }
        with open(args.output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    main()

