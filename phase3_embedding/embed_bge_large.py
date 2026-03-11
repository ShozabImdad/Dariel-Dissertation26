#!/usr/bin/env python3
"""
Phase 3a: Primary Embedding — BAAI/bge-large-en-v1.5
=====================================================
Generates 1024-dimensional embeddings from cleaned job descriptions.

CRITICAL DIFFERENCES from client's embed_parallel.py:
  1. Uses bge-large-en-v1.5 (1024-dim) NOT bge-base-en-v1.5 (768-dim)
  2. Reads JOB_DESCRIPTION_CLEAN NOT JOB_DESCRIPTION
  3. No hardcoded character truncation (model handles at 512 tokens)

Input:  enriched_clean/*.parquet  (JOB_HASH, JOB_DESCRIPTION_CLEAN, ...)
Output: embeddings_bge_large/*.npz  (arrays: embeddings (N,1024), job_hashes (N,))

Author: Muhammad Shozab Imdad (for Dariel Bobadilla PhD dissertation)
"""

import argparse
import gc
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-large-en-v1.5"
EMBEDDING_DIM = 1024
BATCH_SIZE = 64       # Reduce to 32 if OOM on V100
COLUMNS_NEEDED = ["JOB_HASH", "JOB_DESCRIPTION_CLEAN"]


def embed_file(
    input_path: Path,
    output_path: Path,
    model: SentenceTransformer,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Embed all cleaned job descriptions in one parquet file."""
    if output_path.exists():
        log.info(f"  Skipping (exists): {output_path.name}")
        return 0

    df = pl.read_parquet(input_path, columns=COLUMNS_NEEDED)

    # Drop rows with null/empty descriptions
    df = df.filter(
        pl.col("JOB_DESCRIPTION_CLEAN").is_not_null()
        & (pl.col("JOB_DESCRIPTION_CLEAN").str.len_chars() > 50)
    )

    if len(df) == 0:
        log.warning(f"  No valid rows in {input_path.name}")
        return 0

    texts = df["JOB_DESCRIPTION_CLEAN"].to_list()
    job_hashes = df["JOB_HASH"].to_list()

    log.info(f"  Embedding {len(texts):,} descriptions...")

    # NOTE: No truncation here. SentenceTransformer handles the 512-token limit
    # internally via its tokenizer. Long text is naturally truncated at tokenization.
    # This is the correct approach — NOT pre-truncating to 8000 chars.
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,   # L2-normalize (required for cosine similarity)
        convert_to_numpy=True,
    )

    assert embeddings.shape == (len(texts), EMBEDDING_DIM), (
        f"Expected ({len(texts)}, {EMBEDDING_DIM}), got {embeddings.shape}"
    )

    np.savez_compressed(
        output_path,
        embeddings=embeddings.astype(np.float32),
        job_hashes=np.array(job_hashes, dtype=str),
    )

    log.info(f"  Saved {embeddings.shape} → {output_path.name}")

    del embeddings, texts, job_hashes, df
    gc.collect()

    return len(texts)


def main():
    parser = argparse.ArgumentParser(description="Phase 3a: bge-large embedding")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory with enriched_clean parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for NPZ embedding files",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Encoding batch size (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--worker-id",
        type=int,
        default=0,
        help="Worker ID for parallel execution (0-indexed)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Total number of parallel workers",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load model — MUST be bge-large not bge-base
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Loading {MODEL_NAME} on {device}...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    actual_dim = model.get_sentence_embedding_dimension()
    assert actual_dim == EMBEDDING_DIM, (
        f"Model dimension mismatch: expected {EMBEDDING_DIM}, got {actual_dim}. "
        f"Make sure you loaded bge-large not bge-base."
    )
    log.info(f"Model loaded. Embedding dim: {actual_dim}")

    all_files = sorted(args.input_dir.glob("*.parquet"))
    my_files = [f for i, f in enumerate(all_files) if i % args.num_workers == args.worker_id]

    log.info(f"Worker {args.worker_id}/{args.num_workers}: {len(my_files)} files")

    total = 0
    for i, f in enumerate(my_files):
        output_path = args.output_dir / f.with_suffix(".npz").name
        log.info(f"[{i+1}/{len(my_files)}] {f.name}")
        try:
            n = embed_file(f, output_path, model, args.batch_size)
            total += n
        except Exception as e:
            log.error(f"  FAILED {f.name}: {e}")
            continue

    log.info(f"Done. Total embeddings: {total:,}")


if __name__ == "__main__":
    main()
