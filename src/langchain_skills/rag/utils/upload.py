#!/usr/bin/env python3
"""
Upload a Markdown document for indexing into Hybrid RAG.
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
    print("Usage: upload.py <file>")
    print("")
    print("Upload and index a Markdown document for hybrid RAG search.")
    print("")
    print("Arguments:")
    print("  file    Path to Markdown file (.md)")
    print("")
    print("Requirements:")
    print("  - File must be .md format")
    print("  - File size must be under 10MB")
    print("  - Document must have at least one H1 heading (# Title)")


def main():
    parser = argparse.ArgumentParser(description="Upload and index a Markdown document")
    parser.add_argument("file", nargs="?", help="Path to Markdown file (.md)")
    args = parser.parse_args()

    # if not args.file:
    #     show_usage()
    #     sys.exit(1)

    # file_path = Path(args.file)
    file_path=Path(r"/README.md")

    if not file_path.exists():
        print(f"[FAILED] File not found: {file_path}")
        sys.exit(1)

    if not file_path.suffix == ".md":
        print(f"[FAILED] Unsupported file format: {file_path}")
        print("Only .md files are supported.")
        sys.exit(1)

    # Check file size (10MB = 10485760 bytes)
    MAX_SIZE = 10 * 1024 * 1024
    file_size = file_path.stat().st_size

    if file_size > MAX_SIZE:
        print(f"[FAILED] File too large: {file_path}")
        print(f"Size: {file_size / 1024 / 1024:.1f}MB, Limit: 10MB")
        sys.exit(1)

    # Upload using Pipeline
    pipeline = HybridRAGPipeline(get_config())
    result = pipeline.upload(str(file_path))

    if result.status == "indexed":
        print("[OK]")
        print("")
        print(f"Document: {result.h1_title}")
        print(f"Chunks: {result.chunk_count}")
        print(f"ID: {result.doc_id}")
        sys.exit(0)
    else:
        print(f"[FAILED] {result.error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
