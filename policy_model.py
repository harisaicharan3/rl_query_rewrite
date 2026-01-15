"""
Policy Model: T5-small for Query Rewriting
Provides functionality to get log-probabilities for generated queries
"""

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration, T5Tokenizer
from typing import List, Tuple, Optional


class QueryRewritingPolicy(nn.Module):
    """
    Policy model based on T5-small for query rewriting.
    Takes a query and generates a rewritten query optimized for BM25 retrieval.
    """
    
    def __init__(self, model_name: str = "t5-small", device: str = "cuda"):
        super().__init__()
        self.device = device
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model.to(device)
        self.model.train()
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model"""
        return self.model(input_ids=input_ids, attention_mask=attention_mask)
    
    def generate_with_log_probs(
        self, 
        queries: List[str], 
        max_length: int = 64,
        num_beams: int = 1,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        num_return_sequences: int = 1
    ) -> Tuple[List[str], torch.Tensor]:
        """
        Generate rewritten queries and return log-probabilities.
        
        Args:
            queries: List of input queries to rewrite
            max_length: Maximum length of generated sequence
            num_beams: Number of beams for beam search (1 for sampling)
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            num_return_sequences: Number of sequences to generate per query
            
        Returns:
            Tuple of (generated_queries, log_probs)
            - generated_queries: List of rewritten queries
            - log_probs: Tensor of shape (batch_size, num_return_sequences) with log probabilities
        """
        # Tokenize input queries
        inputs = self.tokenizer(
            queries, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=128
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        
        # Generate sequences
        with torch.no_grad():
            generate_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_length": max_length,
                "num_return_sequences": num_return_sequences,
                "return_dict_in_generate": True,
                "output_scores": True,
            }
            
            if num_beams == 1:
                # Sampling
                generate_kwargs.update({
                    "do_sample": True,
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p
                })
            else:
                # Beam search
                generate_kwargs.update({
                    "num_beams": num_beams,
                    "do_sample": False
                })
            
            outputs = self.model.generate(**generate_kwargs)
        
        generated_ids = outputs.sequences
        generated_queries = self.tokenizer.batch_decode(
            generated_ids, 
            skip_special_tokens=True
        )
        
        # Calculate log-probabilities
        log_probs = self._compute_log_probs(
            input_ids, 
            attention_mask, 
            generated_ids,
            outputs.scores if hasattr(outputs, 'scores') and outputs.scores else None
        )
        
        return generated_queries, log_probs
    
    def _compute_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        generated_ids: torch.Tensor,
        scores: Optional[Tuple[torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Compute log-probabilities of generated sequences.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Input attention mask
            generated_ids: Generated token IDs
            scores: Optional pre-computed scores from generation
            
        Returns:
            Log probabilities tensor of shape (batch_size, num_return_sequences)
        """
        batch_size = input_ids.size(0)
        num_return_sequences = generated_ids.size(0) // batch_size
        
        # If we have scores from generation, use them
        if scores is not None and len(scores) > 0:
            # scores is a tuple of tensors, one per generation step
            # Each tensor has shape (batch_size * num_beams, vocab_size)
            log_probs_list = []
            for step_scores in scores:
                # Apply log_softmax to get log probabilities
                step_log_probs = torch.log_softmax(step_scores, dim=-1)
                log_probs_list.append(step_log_probs)
            
            # Extract log probs for generated tokens
            # This is a simplified version - in practice, you'd need to track
            # which tokens were selected at each step
            pass
        
        # Alternative: Compute log-probs using forward pass
        # This is more accurate but slower
        log_probs = []
        
        for i in range(batch_size):
            batch_log_probs = []
            for j in range(num_return_sequences):
                idx = i * num_return_sequences + j
                gen_seq = generated_ids[idx:idx+1]
                
                # Get the generated tokens (excluding input)
                gen_tokens = gen_seq[:, input_ids.size(1):]
                
                # Forward pass to get logits
                with torch.no_grad():
                    outputs = self.model(
                        input_ids=input_ids[i:i+1],
                        attention_mask=attention_mask[i:i+1],
                        labels=gen_seq
                    )
                    
                    # Get logits for generated tokens
                    logits = outputs.logits
                    
                    # Extract logits for generated sequence
                    seq_log_probs = []
                    for t in range(gen_tokens.size(1)):
                        if t < logits.size(1):
                            token_id = gen_tokens[0, t].item()
                            logit = logits[0, t, :]
                            log_prob = torch.log_softmax(logit, dim=-1)[token_id]
                            seq_log_probs.append(log_prob)
                    
                    # Sum log probs for the sequence
                    if seq_log_probs:
                        total_log_prob = sum(seq_log_probs)
                    else:
                        total_log_prob = torch.tensor(0.0, device=self.device)
                    
                    batch_log_probs.append(total_log_prob)
            
            log_probs.extend(batch_log_probs)
        
        log_probs_tensor = torch.stack(log_probs)
        log_probs_tensor = log_probs_tensor.view(batch_size, num_return_sequences)
        
        return log_probs_tensor
    
    def get_log_probs_for_sequences(
        self,
        input_queries: List[str],
        generated_queries: List[str]
    ) -> torch.Tensor:
        """
        Compute log-probabilities for given input-output pairs.
        Useful for computing log-probs of specific sequences.
        
        Args:
            input_queries: Original queries
            generated_queries: Rewritten queries
            
        Returns:
            Log probabilities tensor of shape (batch_size,)
        """
        # Tokenize inputs
        inputs = self.tokenizer(
            input_queries,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        
        # Tokenize outputs
        outputs = self.tokenizer(
            generated_queries,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )
        output_ids = outputs["input_ids"].to(self.device)
        
        # Create labels (shifted by 1 for T5)
        labels = output_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        # Forward pass
        model_outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        # Extract log-probabilities
        logits = model_outputs.logits
        log_probs = torch.log_softmax(logits, dim=-1)
        
        # Compute sequence-level log-probs
        batch_log_probs = []
        for i in range(labels.size(0)):
            seq_log_probs = []
            for t in range(labels.size(1)):
                if labels[i, t] != -100:
                    token_id = labels[i, t].item()
                    seq_log_probs.append(log_probs[i, t, token_id])
            
            if seq_log_probs:
                total_log_prob = sum(seq_log_probs)
            else:
                total_log_prob = torch.tensor(0.0, device=self.device)
            
            batch_log_probs.append(total_log_prob)
        
        return torch.stack(batch_log_probs)

