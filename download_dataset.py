"""
Script to download and prepare MS MARCO dataset
"""

import argparse
import os
from pathlib import Path
import ir_datasets


def download_msmarco(output_dir: str = "./data", subset: str = "dev"):
    """
    Download MS MARCO dataset using ir_datasets.
    
    Args:
        output_dir: Directory to save the dataset files
        subset: Which subset to download ('dev' or 'train')
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("Downloading MS MARCO Dataset")
    print("=" * 80)
    
    try:
        # Load MS MARCO dataset
        if subset == "dev":
            dataset = ir_datasets.load("msmarco-document/dev")
        else:
            dataset = ir_datasets.load("msmarco-document/train")
        
        print(f"\nDataset loaded: {dataset.dataset_id()}")
        
        # Save queries
        queries_path = output_path / f"msmarco-{subset}-queries.tsv"
        print(f"\nSaving queries to {queries_path}...")
        with open(queries_path, 'w', encoding='utf-8') as f:
            for query in dataset.queries_iter():
                f.write(f"{query.query_id}\t{query.text}\n")
        print(f"Saved queries: {queries_path}")
        
        # Save corpus (documents)
        corpus_path = output_path / f"msmarco-docs.tsv"
        print(f"\nSaving corpus to {corpus_path}...")
        print("Note: This may take a while as the corpus is large...")
        
        # Check document structure by inspecting first document
        docs_iter = dataset.docs_iter()
        first_doc = next(docs_iter)
        
        # MS MARCO documents have: title, body, url (not text)
        # We'll combine title and body
        if hasattr(first_doc, 'body'):
            print("Using 'title' and 'body' attributes for documents")
            use_body = True
        elif hasattr(first_doc, 'text'):
            print("Using 'text' attribute for documents")
            use_body = False
        else:
            available_attrs = [attr for attr in dir(first_doc) if not attr.startswith('_')]
            raise ValueError(f"Unknown document structure. Available attributes: {available_attrs}")
        
        doc_count = 0
        with open(corpus_path, 'w', encoding='utf-8') as f:
            # Write first document (already fetched)
            if use_body:
                title = getattr(first_doc, 'title', '')
                body = getattr(first_doc, 'body', '')
                doc_text = f"{title} {body}".strip()
            else:
                doc_text = first_doc.text
            
            # Escape tabs and newlines in text
            doc_text = doc_text.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ')
            f.write(f"{first_doc.doc_id}\t{doc_text}\n")
            doc_count += 1
            
            # Process remaining documents
            for doc in docs_iter:
                if use_body:
                    title = getattr(doc, 'title', '')
                    body = getattr(doc, 'body', '')
                    doc_text = f"{title} {body}".strip()
                else:
                    doc_text = doc.text
                
                # Escape tabs and newlines in text
                doc_text = doc_text.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ')
                f.write(f"{doc.doc_id}\t{doc_text}\n")
                doc_count += 1
                if doc_count % 100000 == 0:
                    print(f"  Processed {doc_count} documents...")
        print(f"Saved corpus with {doc_count} documents: {corpus_path}")
        
        # Save qrels (relevance judgments)
        qrels_path = output_path / f"msmarco-{subset}-qrels.tsv"
        print(f"\nSaving qrels to {qrels_path}...")
        with open(qrels_path, 'w', encoding='utf-8') as f:
            for qrel in dataset.qrels_iter():
                f.write(f"{qrel.query_id}\tQ0\t{qrel.doc_id}\t{qrel.relevance}\n")
        print(f"Saved qrels: {qrels_path}")
        
        print("\n" + "=" * 80)
        print("Dataset download complete!")
        print("=" * 80)
        print(f"\nFiles saved to: {output_path}")
        print(f"  - Queries: {queries_path}")
        print(f"  - Corpus: {corpus_path}")
        print(f"  - QRELS: {qrels_path}")
        print("\nYou can now use these paths in the training/evaluation scripts.")
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nIf ir_datasets fails, you can manually download from:")
        print("  https://microsoft.github.io/msmarco/")
        print("\nOr use the manual download instructions in the README.")


def download_manual_instructions():
    """Print manual download instructions"""
    print("=" * 80)
    print("Manual MS MARCO Dataset Download Instructions")
    print("=" * 80)
    print("""
1. Go to: https://microsoft.github.io/msmarco/

2. Download the following files:

   For Development Set:
   - Queries: msmarco-docdev-queries.tsv.gz
   - QRELS: msmarco-docdev-qrels.tsv.gz
   
   For Full Corpus:
   - Documents: msmarco-docs.tsv.gz (or msmarco-docs-lookup.tsv.gz)

3. Extract the files:
   ```bash
   gunzip msmarco-docdev-queries.tsv.gz
   gunzip msmarco-docdev-qrels.tsv.gz
   gunzip msmarco-docs.tsv.gz
   ```

4. Place them in a data/ directory or specify paths when running scripts.

5. File formats:
   - Queries: qid\\tquery_text
   - Corpus: docid\\tdocument_text
   - QRELS: qid\\tQ0\\tdocid\\trelevance_score
""")


def main():
    parser = argparse.ArgumentParser(description="Download MS MARCO dataset")
    parser.add_argument("--output_dir", type=str, default="./data",
                        help="Directory to save dataset files")
    parser.add_argument("--subset", type=str, default="dev",
                        choices=["dev", "train"],
                        help="Which subset to download")
    parser.add_argument("--manual", action="store_true",
                        help="Show manual download instructions")
    
    args = parser.parse_args()
    
    if args.manual:
        download_manual_instructions()
    else:
        download_msmarco(args.output_dir, args.subset)


if __name__ == "__main__":
    main()

