"""
REINFORCE Training Loop with Moving-Average Baseline
Trains T5-small policy model for query rewriting using REINFORCE algorithm
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
import numpy as np
from tqdm import tqdm
import json
import os
from collections import deque

from policy_model import QueryRewritingPolicy
from evaluate import MSMARCOEvaluator


class QueryRewritingDataset(Dataset):
    """Dataset for query rewriting"""
    
    def __init__(self, queries: List[str], query_ids: List[str]):
        self.queries = queries
        self.query_ids = query_ids
    
    def __len__(self):
        return len(self.queries)
    
    def __getitem__(self, idx):
        return {
            "query": self.queries[idx],
            "query_id": self.query_ids[idx]
        }


class MovingAverageBaseline:
    """Moving average baseline for REINFORCE"""
    
    def __init__(self, alpha: float = 0.9):
        """
        Args:
            alpha: Smoothing factor for moving average (0 < alpha <= 1)
        """
        self.alpha = alpha
        self.baseline = 0.0
        self.count = 0
    
    def update(self, reward: float):
        """Update baseline with new reward"""
        self.count += 1
        if self.count == 1:
            self.baseline = reward
        else:
            self.baseline = self.alpha * self.baseline + (1 - self.alpha) * reward
    
    def get_baseline(self) -> float:
        """Get current baseline value"""
        return self.baseline
    
    def reset(self):
        """Reset baseline"""
        self.baseline = 0.0
        self.count = 0


class REINFORCETrainer:
    """
    REINFORCE trainer with moving-average baseline for query rewriting.
    """
    
    def __init__(
        self,
        policy_model: QueryRewritingPolicy,
        evaluator: MSMARCOEvaluator,
        device: str = "cuda",
        learning_rate: float = 1e-5,
        baseline_alpha: float = 0.9,
        reward_metric: str = "MRR",
        gamma: float = 1.0
    ):
        """
        Initialize REINFORCE trainer.
        
        Args:
            policy_model: Policy model (T5-small)
            evaluator: MS MARCO evaluator
            device: Device to use
            learning_rate: Learning rate for optimizer
            baseline_alpha: Smoothing factor for moving-average baseline
            reward_metric: Metric to use as reward (MRR, Recall@10, NDCG@10, etc.)
            gamma: Discount factor (typically 1.0 for episodic tasks)
        """
        self.policy_model = policy_model
        self.evaluator = evaluator
        self.device = device
        self.reward_metric = reward_metric
        self.gamma = gamma
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.policy_model.parameters(),
            lr=learning_rate
        )
        
        # Moving-average baseline
        self.baseline = MovingAverageBaseline(alpha=baseline_alpha)
        
        # Training statistics
        self.training_stats = {
            "rewards": [],
            "baselines": [],
            "losses": [],
            "policy_losses": []
        }
    
    def compute_reward(
        self,
        query_ids: List[str],
        rewritten_queries: List[str],
        original_queries: List[str]
    ) -> torch.Tensor:
        """
        Compute reward for rewritten queries.
        
        Args:
            query_ids: List of query IDs
            rewritten_queries: List of rewritten queries
            original_queries: List of original queries
            
        Returns:
            Tensor of rewards for each query
        """
        # Create query dictionary
        rewritten_dict = {
            qid: rewritten 
            for qid, rewritten in zip(query_ids, rewritten_queries)
        }
        
        # Evaluate rewritten queries
        metrics = self.evaluator.evaluate_rewritten(
            query_ids,
            rewritten_dict,
            top_k=100
        )
        
        # Get reward metric
        reward_value = metrics.get(self.reward_metric, 0.0)
        
        # Return same reward for all queries in batch (can be modified for per-query rewards)
        rewards = torch.full(
            (len(query_ids),),
            reward_value,
            device=self.device
        )
        
        return rewards
    
    def compute_per_query_reward(
        self,
        query_ids: List[str],
        rewritten_queries: List[str]
    ) -> torch.Tensor:
        """
        Compute per-query reward (more accurate but slower).
        
        Args:
            query_ids: List of query IDs
            rewritten_queries: List of rewritten queries
            
        Returns:
            Tensor of rewards for each query
        """
        rewards = []
        
        for qid, rewritten in zip(query_ids, rewritten_queries):
            # Evaluate single query
            metrics = self.evaluator.evaluate_rewritten(
                [qid],
                {qid: rewritten},
                top_k=100
            )
            
            reward_value = metrics.get(self.reward_metric, 0.0)
            rewards.append(reward_value)
        
        return torch.tensor(rewards, device=self.device)
    
    def train_step(
        self,
        batch_queries: List[str],
        batch_query_ids: List[str],
        use_per_query_reward: bool = False
    ) -> Dict[str, float]:
        """
        Perform one training step using REINFORCE.
        
        Args:
            batch_queries: List of input queries
            batch_query_ids: List of query IDs
            use_per_query_reward: Whether to compute per-query rewards (slower but more accurate)
            
        Returns:
            Dictionary with training statistics
        """
        self.policy_model.train()
        self.optimizer.zero_grad()
        
        # Generate rewritten queries and get log-probabilities
        rewritten_queries, log_probs = self.policy_model.generate_with_log_probs(
            batch_queries,
            max_length=64,
            num_beams=1,
            temperature=1.0,
            num_return_sequences=1
        )
        
        # Flatten log_probs if needed (batch_size, 1) -> (batch_size,)
        if log_probs.dim() > 1:
            log_probs = log_probs.squeeze(1)
        
        # Compute rewards
        if use_per_query_reward:
            rewards = self.compute_per_query_reward(batch_query_ids, rewritten_queries)
        else:
            rewards = self.compute_reward(
                batch_query_ids,
                rewritten_queries,
                batch_queries
            )
        
        # Update baseline
        avg_reward = rewards.mean().item()
        self.baseline.update(avg_reward)
        baseline_value = self.baseline.get_baseline()
        
        # Compute advantages (rewards - baseline)
        advantages = rewards - baseline_value
        
        # REINFORCE loss: -log_prob * advantage
        # We want to maximize reward, so we minimize -log_prob * advantage
        policy_loss = -(log_probs * advantages).mean()
        
        # Backward pass
        policy_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), max_norm=1.0)
        
        # Update parameters
        self.optimizer.step()
        
        # Statistics
        stats = {
            "policy_loss": policy_loss.item(),
            "avg_reward": avg_reward,
            "baseline": baseline_value,
            "avg_log_prob": log_probs.mean().item(),
            "avg_advantage": advantages.mean().item()
        }
        
        # Update training statistics
        self.training_stats["rewards"].append(avg_reward)
        self.training_stats["baselines"].append(baseline_value)
        self.training_stats["losses"].append(policy_loss.item())
        self.training_stats["policy_losses"].append(policy_loss.item())
        
        return stats
    
    def train(
        self,
        train_loader: DataLoader,
        num_epochs: int = 10,
        eval_every: int = 100,
        eval_queries: Optional[List[str]] = None,
        eval_query_ids: Optional[List[str]] = None,
        save_dir: str = "./checkpoints",
        use_per_query_reward: bool = False
    ):
        """
        Main training loop.
        
        Args:
            train_loader: DataLoader for training data
            num_epochs: Number of training epochs
            eval_every: Evaluate every N steps
            eval_queries: Optional queries for evaluation
            eval_query_ids: Optional query IDs for evaluation
            save_dir: Directory to save checkpoints
            use_per_query_reward: Whether to use per-query rewards
        """
        os.makedirs(save_dir, exist_ok=True)
        
        global_step = 0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            epoch_stats = {
                "rewards": [],
                "losses": [],
                "baselines": []
            }
            
            for batch_idx, batch in enumerate(tqdm(train_loader, desc="Training")):
                queries = batch["query"]
                query_ids = batch["query_id"]
                
                # Training step
                stats = self.train_step(
                    queries,
                    query_ids,
                    use_per_query_reward=use_per_query_reward
                )
                
                epoch_stats["rewards"].append(stats["avg_reward"])
                epoch_stats["losses"].append(stats["policy_loss"])
                epoch_stats["baselines"].append(stats["baseline"])
                
                global_step += 1
                
                # Evaluation
                if global_step % eval_every == 0 and eval_queries is not None:
                    print(f"\nEvaluating at step {global_step}...")
                    eval_stats = self.evaluate(eval_queries, eval_query_ids)
                    print(f"Eval metrics: {eval_stats}")
                    
                    # Save checkpoint
                    self.save_checkpoint(
                        os.path.join(save_dir, f"checkpoint_step_{global_step}.pt"),
                        epoch,
                        global_step
                    )
            
            # Epoch summary
            avg_reward = np.mean(epoch_stats["rewards"])
            avg_loss = np.mean(epoch_stats["losses"])
            avg_baseline = np.mean(epoch_stats["baselines"])
            
            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"  Average Reward: {avg_reward:.4f}")
            print(f"  Average Loss: {avg_loss:.4f}")
            print(f"  Average Baseline: {avg_baseline:.4f}")
    
    def evaluate(
        self,
        queries: List[str],
        query_ids: List[str],
        num_samples: int = 1
    ) -> Dict[str, float]:
        """
        Evaluate policy model.
        
        Args:
            queries: List of queries to evaluate
            query_ids: List of query IDs
            num_samples: Number of samples to generate per query
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.policy_model.eval()
        
        rewritten_queries = []
        with torch.no_grad():
            for query in queries:
                generated, _ = self.policy_model.generate_with_log_probs(
                    [query],
                    max_length=64,
                    num_beams=1,
                    temperature=1.0,
                    num_return_sequences=num_samples
                )
                rewritten_queries.append(generated[0])
        
        rewritten_dict = {
            qid: rewritten 
            for qid, rewritten in zip(query_ids, rewritten_queries)
        }
        
        metrics = self.evaluator.evaluate_rewritten(
            query_ids,
            rewritten_dict,
            top_k=100
        )
        
        return metrics
    
    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        step: int
    ):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "step": step,
            "model_state_dict": self.policy_model.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "baseline": self.baseline.baseline,
            "training_stats": self.training_stats
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_model.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.baseline.baseline = checkpoint.get("baseline", 0.0)
        self.training_stats = checkpoint.get("training_stats", {
            "rewards": [],
            "baselines": [],
            "losses": [],
            "policy_losses": []
        })
        print(f"Checkpoint loaded from {path}")

