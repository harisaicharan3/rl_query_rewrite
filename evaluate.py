"""
Evaluation script for MS MARCO dataset
Evaluates query rewriting performance using BM25 retrieval
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from rank_bm25 import BM25Okapi
from tqdm import tqdm
import json
from collections import defaultdict


class MSMARCOEvaluator:
    """
    Evaluator for MS MARCO dataset using BM25 retrieval.
    """
    
    def __init__(
        self,
        corpus: List[str],
        queries: Dict[str, str],
        qrels: Dict[str, Dict[str, int]],
        tokenizer=None
    ):
        """
        Initialize evaluator.
        
        Args:
            corpus: List of document texts
            queries: Dictionary mapping query_id to query text
            qrels: Dictionary mapping query_id to {doc_id: relevance_score}
            tokenizer: Optional tokenizer for BM25 (defaults to simple whitespace)
        """
        self.corpus = corpus
        self.queries = queries
        self.qrels = qrels
        
        # Tokenize corpus for BM25
        if tokenizer is None:
            tokenizer = lambda x: x.lower().split()
        
        tokenized_corpus = [tokenizer(doc) for doc in tqdm(corpus, desc="Tokenizing corpus")]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.tokenizer = tokenizer
        
        # Create doc_id to index mapping
        self.doc_id_to_idx = {i: i for i in range(len(corpus))}
        
    def evaluate_baseline(
        self,
        query_ids: List[str],
        top_k: int = 100
    ) -> Dict[str, float]:
        """
        Evaluate baseline (original queries) performance.
        
        Args:
            query_ids: List of query IDs to evaluate
            top_k: Number of top documents to retrieve
            
        Returns:
            Dictionary with evaluation metrics (MRR, Recall@k, NDCG@k)
        """
        return self._evaluate_queries(query_ids, self.queries, top_k)
    
    def evaluate_rewritten(
        self,
        query_ids: List[str],
        rewritten_queries: Dict[str, str],
        top_k: int = 100
    ) -> Dict[str, float]:
        """
        Evaluate rewritten queries performance.
        
        Args:
            query_ids: List of query IDs to evaluate
            rewritten_queries: Dictionary mapping query_id to rewritten query
            top_k: Number of top documents to retrieve
            
        Returns:
            Dictionary with evaluation metrics (MRR, Recall@k, NDCG@k)
        """
        return self._evaluate_queries(query_ids, rewritten_queries, top_k)
    
    def _evaluate_queries(
        self,
        query_ids: List[str],
        query_dict: Dict[str, str],
        top_k: int = 100
    ) -> Dict[str, float]:
        """
        Internal method to evaluate queries.
        
        Args:
            query_ids: List of query IDs to evaluate
            query_dict: Dictionary mapping query_id to query text
            top_k: Number of top documents to retrieve
            
        Returns:
            Dictionary with evaluation metrics
        """
        mrr_scores = []
        recall_scores = {1: [], 5: [], 10: [], 50: [], 100: []}
        ndcg_scores = {1: [], 5: [], 10: [], 50: [], 100: []}
        
        for qid in tqdm(query_ids, desc="Evaluating queries"):
            if qid not in query_dict:
                continue
                
            query_text = query_dict[qid]
            
            # Get relevant documents for this query
            if qid not in self.qrels:
                continue
                
            relevant_docs = self.qrels[qid]
            relevant_doc_indices = set([
                int(doc_id) for doc_id in relevant_docs.keys() 
                if int(doc_id) < len(self.corpus)
            ])
            
            if len(relevant_doc_indices) == 0:
                continue
            
            # Retrieve documents using BM25
            tokenized_query = self.tokenizer(query_text)
            scores = self.bm25.get_scores(tokenized_query)
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            # Compute MRR
            mrr = 0.0
            for rank, idx in enumerate(top_indices, 1):
                if idx in relevant_doc_indices:
                    mrr = 1.0 / rank
                    break
            mrr_scores.append(mrr)
            
            # Compute Recall@k
            for k in recall_scores.keys():
                if k <= top_k:
                    retrieved_relevant = set(top_indices[:k]) & relevant_doc_indices
                    recall = len(retrieved_relevant) / len(relevant_doc_indices) if len(relevant_doc_indices) > 0 else 0.0
                    recall_scores[k].append(recall)
            
            # Compute NDCG@k
            for k in ndcg_scores.keys():
                if k <= top_k:
                    ndcg = self._compute_ndcg(
                        top_indices[:k],
                        relevant_doc_indices,
                        relevant_docs
                    )
                    ndcg_scores[k].append(ndcg)
        
        # Aggregate metrics
        metrics = {
            "MRR": np.mean(mrr_scores) if mrr_scores else 0.0,
        }
        
        for k in recall_scores.keys():
            if recall_scores[k]:
                metrics[f"Recall@{k}"] = np.mean(recall_scores[k])
        
        for k in ndcg_scores.keys():
            if ndcg_scores[k]:
                metrics[f"NDCG@{k}"] = np.mean(ndcg_scores[k])
        
        return metrics
    
    def _compute_ndcg(
        self,
        retrieved_indices: np.ndarray,
        relevant_indices: set,
        relevance_scores: Dict[str, int],
        k: Optional[int] = None
    ) -> float:
        """
        Compute NDCG@k.
        
        Args:
            retrieved_indices: Indices of retrieved documents
            relevant_indices: Set of relevant document indices
            relevance_scores: Dictionary mapping doc_id to relevance score
            k: Optional cutoff (uses length of retrieved_indices if None)
            
        Returns:
            NDCG score
        """
        if k is not None:
            retrieved_indices = retrieved_indices[:k]
        
        # Compute DCG
        dcg = 0.0
        for rank, idx in enumerate(retrieved_indices, 1):
            if idx in relevant_indices:
                # Get relevance score (default to 1 if not found)
                doc_id = str(idx)
                rel_score = relevance_scores.get(doc_id, 1)
                dcg += rel_score / np.log2(rank + 1)
        
        # Compute IDCG (ideal DCG)
        ideal_scores = sorted([
            relevance_scores.get(str(idx), 1) 
            for idx in relevant_indices
        ], reverse=True)
        
        idcg = sum(score / np.log2(rank + 2) for rank, score in enumerate(ideal_scores))
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def batch_retrieve(
        self,
        queries: List[str],
        top_k: int = 100
    ) -> List[List[int]]:
        """
        Batch retrieve documents for multiple queries.
        
        Args:
            queries: List of query texts
            top_k: Number of top documents to retrieve per query
            
        Returns:
            List of lists, where each inner list contains top_k document indices
        """
        results = []
        for query in queries:
            tokenized_query = self.tokenizer(query)
            scores = self.bm25.get_scores(tokenized_query)
            top_indices = np.argsort(scores)[::-1][:top_k].tolist()
            results.append(top_indices)
        
        return results


def load_msmarco_data(
    queries_path: str,
    corpus_path: str,
    qrels_path: str,
    max_docs: Optional[int] = None,
    max_queries: Optional[int] = None
) -> Tuple[List[str], Dict[str, str], Dict[str, Dict[str, int]]]:
    """
    Load MS MARCO dataset.
    
    Args:
        queries_path: Path to queries file (TSV format: qid\tquery)
        corpus_path: Path to corpus file (TSV format: docid\ttext)
        qrels_path: Path to qrels file (TSV format: qid\tQ0\tdocid\trelevance)
        max_docs: Optional limit on number of documents
        max_queries: Optional limit on number of queries
        
    Returns:
        Tuple of (corpus, queries_dict, qrels_dict)
    """
    # Load corpus
    corpus = []
    print(f"Loading corpus from {corpus_path}...")
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_docs and i >= max_docs:
                break
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                corpus.append(parts[1])
    
    # Load queries
    queries = {}
    print(f"Loading queries from {queries_path}...")
    with open(queries_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_queries and i >= max_queries:
                break
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                queries[parts[0]] = parts[1]
    
    # Load qrels
    qrels = defaultdict(dict)
    print(f"Loading qrels from {qrels_path}...")
    with open(qrels_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                qid, _, docid, relevance = parts[0], parts[1], parts[2], int(parts[3])
                qrels[qid][docid] = relevance
    
    print(f"Loaded {len(corpus)} documents, {len(queries)} queries, {len(qrels)} query-document pairs")
    
    return corpus, queries, dict(qrels)

