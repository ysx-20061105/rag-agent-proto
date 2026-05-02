#!/usr/bin/env python3
"""
Perform hybrid search query using Qdrant + BM25 + RRF fusion.
"""

import sys
import argparse
from pathlib import Path

from langchain_skills.rag.config import get_config
from langchain_skills.rag.pipeline import HybridRAGPipeline

# Add project root to path
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR))


def show_usage():
    print("Usage: search.py [options] <query>")
    print("")
    print("Perform hybrid search using Qdrant + BM25 + RRF fusion.")
    print("")
    print("Arguments:")
    print("  query    Search query (use quotes for multi-word)")
    print("")
    print("Options:")
    print("  -k N     Number of results (default: 10)")
    print("  -n       Skip query rewrite")


def main():
    parser = argparse.ArgumentParser(description="Hybrid RAG search")
    parser.add_argument("-k", "--top-k", type=int, default=10, help="Number of results (default: 10)")
    parser.add_argument("-n", "--no-rewrite", action="store_true", help="Skip query rewrite")
    parser.add_argument("query", nargs="?", help="Search query")
    args = parser.parse_args()

    if not args.query:
        show_usage()
        sys.exit(1)

    config = get_config()
    config.search.top_k = args.top_k

    pipeline = HybridRAGPipeline(config)
    use_rewrite = not args.no_rewrite

    print("[OK]")
    print("")
    print(f"## Search Results for: \"{args.query}\"")
    print("")

    results = pipeline.search(args.query, top_k=args.top_k, use_rewrite=use_rewrite)

    if not results:
        print("No results found.")
        print("")
        print("Tip: Make sure documents are indexed first.")
        sys.exit(0)

    for i, r in enumerate(results, 1):
        title = f"{r.h1_title}"
        if r.h2_title:
            title += f" > {r.h2_title}"
        print(f"{i}. {title}")
        print(f"   Score: {r.fused_score:.3f} (vector: {r.vector_score or 0:.3f}, bm25: {r.bm25_score or 0:.3f})")
        print(f"   ---")
        excerpt = r.content[:200].replace("\n", " ")
        if len(r.content) > 200:
            excerpt += "..."
        print(f"   {excerpt}")
        print("")

    rewrite_status = "No" if args.no_rewrite else "Yes (LLM expanded)"
    print(f"Query variants used: {rewrite_status}")


if __name__ == "__main__":
    main()
