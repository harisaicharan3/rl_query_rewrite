"""
Example usage script demonstrating how to use the RL query rewriting system
"""

import torch
from policy_model import QueryRewritingPolicy
from evaluate import MSMARCOEvaluator
from train_reinforce import REINFORCETrainer, QueryRewritingDataset
from torch.utils.data import DataLoader

# Example 1: Initialize and test policy model
print("=" * 80)
print("Example 1: Testing Policy Model")
print("=" * 80)

device = "cuda" if torch.cuda.is_available() else "cpu"
policy = QueryRewritingPolicy(model_name="t5-small", device=device)

# Test query rewriting
test_queries = [
    "what is machine learning",
    "how does neural network work"
]

print("\nOriginal queries:")
for q in test_queries:
    print(f"  - {q}")

rewritten, log_probs = policy.generate_with_log_probs(
    test_queries,
    max_length=64,
    num_beams=1,
    temperature=1.0
)

print("\nRewritten queries:")
for i, (orig, rew) in enumerate(zip(test_queries, rewritten)):
    print(f"  Original: {orig}")
    print(f"  Rewritten: {rew}")
    print(f"  Log-prob: {log_probs[i].item():.4f}")
    print()

# Example 2: Get log-probs for specific sequences
print("=" * 80)
print("Example 2: Computing Log-probs for Specific Sequences")
print("=" * 80)

input_queries = ["what is AI"]
generated_queries = ["what is artificial intelligence"]

log_probs = policy.get_log_probs_for_sequences(input_queries, generated_queries)
print(f"\nInput: {input_queries[0]}")
print(f"Generated: {generated_queries[0]}")
print(f"Log-probability: {log_probs[0].item():.4f}")

print("\n" + "=" * 80)
print("Note: For full training and evaluation, use:")
print("  - python evaluate_baseline.py ...")
print("  - python main.py ...")
print("  - python evaluate_model.py ...")
print("=" * 80)

