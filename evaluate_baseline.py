"""
Baseline evaluation script
Evaluates original queries on MS MARCO dataset using BM25
"""

import argparse
from evaluate import MSMARCOEvaluator, load_msmarco_data
import json


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline on MS MARCO")
    
    # Data paths
    parser.add_argument("--queries_path", type=str, required=True,
                        help="Path to MS MARCO queries file (TSV: qid\\tquery)")
    parser.add_argument("--corpus_path", type=str, required=True,
                        help="Path to MS MARCO corpus file (TSV: docid\\ttext)")
    parser.add_argument("--qrels_path", type=str, required=True,
                        help="Path to MS MARCO qrels file (TSV: qid\\tQ0\\tdocid\\trelevance)")
    
    # Evaluation parameters
    parser.add_argument("--max_docs", type=int, default=None,
                        help="Maximum number of documents to load")
    parser.add_argument("--max_queries", type=int, default=None,
                        help="Maximum number of queries to evaluate")
    parser.add_argument("--top_k", type=int, default=100,
                        help="Number of top documents to retrieve")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to save evaluation results (JSON)")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Baseline Evaluation on MS MARCO")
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
    
    # Evaluate baseline
    print("\nEvaluating baseline (original queries)...")
    query_ids = list(queries.keys())
    metrics = evaluator.evaluate_baseline(query_ids, top_k=args.top_k)
    
    # Print results
    print("\n" + "=" * 80)
    print("Baseline Evaluation Results")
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
            "top_k": args.top_k
        }
        with open(args.output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    main()

