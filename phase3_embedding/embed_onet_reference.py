#!/usr/bin/env python3
"""
Phase 3b: O*NET Reference Embeddings — V_O*NET
===============================================
Embeds O*NET occupation descriptions to produce reference vectors V_O*NET.
These are used in Phase 4 to compute the Gap Score:

    G = 1 − cos(V_market, V_O*NET)

Where:
  V_market  = mean embedding of all job postings for a given occupation + year
  V_O*NET   = embedding of the O*NET occupation description text

O*NET text construction:
  We concatenate the occupation title + task statements + knowledge/skills/abilities
  to form a rich, representative description for each occupation code.

  Source: O*NET v29.1 (1,016 occupations)
  Download: https://www.onetcenter.org/database.html
  Files needed:
    - "Occupation Data.txt"  (SOC code, title, description)
    - "Task Statements.txt"  (task text per occupation)
    - "Knowledge.txt"        (knowledge requirements)

Input:
  O*NET v29.1 text files (see paths above)

Output:
  onet_reference_embeddings.npz
    Arrays:
      embeddings   shape=(N_occ, 1024)  — V_O*NET per occupation
      onet_codes   shape=(N_occ,)       — corresponding ONET_OCCUPATION_CODE strings
      onet_titles  shape=(N_occ,)       — human-readable occupation titles

Author: Muhammad Shozab Imdad (for Dariel Bobadilla PhD dissertation)

PENDING: Requires O*NET v29.1 files from client (see Q5 in client message).
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
MAX_TEXT_LENGTH = 2000   # chars for O*NET description text (well within 512 tokens)


def load_onet_occupation_data(onet_dir: Path) -> pd.DataFrame:
    """Load and merge O*NET occupation data files into one text per occupation."""

    # File 1: Occupation Data (title + description per SOC code)
    occ_file = onet_dir / "Occupation Data.txt"
    occ_df = pd.read_csv(occ_file, sep="\t", dtype=str)
    # Columns: O*NET-SOC Code, Title, Description
    occ_df = occ_df.rename(columns={
        "O*NET-SOC Code": "onet_code",
        "Title": "title",
        "Description": "description",
    })
    log.info(f"Loaded {len(occ_df):,} occupation records")

    # File 2: Task Statements (multiple tasks per occupation)
    task_file = onet_dir / "Task Statements.txt"
    if task_file.exists():
        task_df = pd.read_csv(task_file, sep="\t", dtype=str)
        task_df = task_df.rename(columns={"O*NET-SOC Code": "onet_code", "Task": "task"})
        # Aggregate tasks per occupation
        tasks_agg = task_df.groupby("onet_code")["task"].apply(
            lambda x: ". ".join(x.dropna().tolist())
        ).reset_index()
        tasks_agg.columns = ["onet_code", "tasks_text"]
        occ_df = occ_df.merge(tasks_agg, on="onet_code", how="left")
        log.info(f"Merged task statements for {len(tasks_agg):,} occupations")
    else:
        log.warning("Task Statements.txt not found — using occupation descriptions only")
        occ_df["tasks_text"] = ""

    # Construct rich text representation for each occupation
    def build_onet_text(row):
        parts = [row["title"]]
        if pd.notna(row.get("description", "")):
            parts.append(row["description"])
        if pd.notna(row.get("tasks_text", "")) and row.get("tasks_text", ""):
            parts.append(f"Tasks: {row['tasks_text']}")
        return " ".join(parts)[:MAX_TEXT_LENGTH]

    occ_df["onet_text"] = occ_df.apply(build_onet_text, axis=1)

    return occ_df


def embed_onet_occupations(onet_df: pd.DataFrame, model: SentenceTransformer) -> tuple:
    """Generate embeddings for all O*NET occupations."""
    texts = onet_df["onet_text"].tolist()
    codes = onet_df["onet_code"].tolist()
    titles = onet_df["title"].tolist()

    log.info(f"Embedding {len(texts)} O*NET occupations...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    assert embeddings.shape == (len(texts), EMBEDDING_DIM)
    log.info(f"Embedding shape: {embeddings.shape}")

    return embeddings.astype(np.float32), np.array(codes, dtype=str), np.array(titles, dtype=str)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Phase 3b: O*NET reference embeddings")
    parser.add_argument(
        "--onet-dir",
        type=Path,
        required=True,
        help="Directory containing O*NET v29.1 text files",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Output NPZ file (e.g., onet_reference_embeddings.npz)",
    )
    args = parser.parse_args()

    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    # Load O*NET data
    onet_df = load_onet_occupation_data(args.onet_dir)

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Loading {MODEL_NAME} on {device}...")
    model = SentenceTransformer(MODEL_NAME, device=device)

    # Embed
    embeddings, codes, titles = embed_onet_occupations(onet_df, model)

    # Save
    np.savez_compressed(
        args.output_file,
        embeddings=embeddings,
        onet_codes=codes,
        onet_titles=titles,
    )
    log.info(f"Saved {embeddings.shape} → {args.output_file}")
    log.info(f"Loading example:")
    log.info("  data = np.load('onet_reference_embeddings.npz', allow_pickle=True)")
    log.info("  emb = data['embeddings']   # (N_occ, 1024)")
    log.info("  codes = data['onet_codes'] # O*NET-SOC codes")


if __name__ == "__main__":
    main()
