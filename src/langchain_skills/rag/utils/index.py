#!/usr/bin/env python3
"""
Index all Markdown documents in a directory for Hybrid RAG.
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
    print("Usage: index.py <directory>")
    print("")
    print("Index all Markdown files in a directory for hybrid RAG search.")
    print("")
    print("Arguments:")
    print("  directory    Directory containing .md files")
    print("")
    print("Environment:")
    print("  QDRANT_HOST     Qdrant server host (default: localhost)")
    print("  QDRANT_PORT     Qdrant server port (default: 6333)")


def main():
    parser = argparse.ArgumentParser(description="Index Markdown documents")
    parser.add_argument("directory", nargs="?", help="Directory containing .md files")
    args = parser.parse_args()

    if not args.directory:
        show_usage()
        sys.exit(1)

    dir_path = Path(args.directory)

    if not dir_path.exists():
        print(f"[FAILED] Directory not found: {dir_path}")
        sys.exit(1)

    if not dir_path.is_dir():
        print(f"[FAILED] Not a directory: {dir_path}")
        sys.exit(1)

    # Find all markdown files
    md_files = list(dir_path.glob("**/*.md"))

    if not md_files:
        print(f"[FAILED] No Markdown files found in {dir_path}")
        sys.exit(1)

    print("[OK]")
    print("")
    print("## Indexing Documents")
    print("")
    print(f"Directory: {dir_path}")
    print("")

    indexed = 0
    failed = 0
    pipeline = HybridRAGPipeline(get_config())

    for file_path in md_files:
        print(f"Indexing: {file_path}")

        try:
            result = pipeline.upload(str(file_path))

            if result.status == "indexed":
                print(f"  [OK] {result.h1_title} ({result.chunk_count} chunks)")
                indexed += 1
            else:
                print(f"  [FAILED] {result.error}")
                failed += 1
        except Exception as e:
            print(f"  [FAILED] {str(e)}")
            failed += 1

    print("")
    print("## Indexing Complete")
    print("")
    print(f"Indexed: {indexed}")
    print(f"Failed: {failed}")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
