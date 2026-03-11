#!/usr/bin/env python3
"""
Phase 4: Gap Score Computation — G = 1 − cos(V_market, V_O*NET)
================================================================
Computes the Gap Score for each O*NET occupation per year:

    G(o, t) = 1 − cos(V_market(o,t), V_O*NET(o))

Where:
  V_market(o,t) = mean embedding of all job postings for occupation o in year t
  V_O*NET(o)    = reference embedding of O*NET occupation o description (from Phase 3b)

Also computes:
  Temporal divergence: D_t = G(o,t) − G(o,t0)
    (how much the gap has grown/shrunk since baseline year t0)

  Velocity:  dG/dt  (first derivative — rate of gap change)
  Acceleration: d²G/dt² (second derivative — regime transition detection)

Outputs:
  gap_scores_annual.parquet  — (ONET_CODE, YEAR, GAP_SCORE, TEMPORAL_DIVERGENCE)
  gap_scores_summary.json    — summary statistics per occupation

Author: Muhammad Shozab Imdad (for Dariel Bobadilla PhD dissertation)

PENDING: Requires output of Phase 3b (onet_reference_embeddings.npz)
         which requires O*NET v29.1 files from client (Q5 in client message).
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial.distance import cosine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


def load_onet_reference(npz_path: Path) -> dict:
    """Load O*NET reference embeddings as a dict: onet_code → embedding vector."""
    data = np.load(npz_path, allow_pickle=True)
    codes = data["onet_codes"]
    embeddings = data["embeddings"]
    titles = data["onet_titles"]

    ref = {}
    for code, emb, title in zip(codes, embeddings, titles):
        ref[str(code)] = {
            "embedding": emb,
            "title": str(title),
        }

    log.info(f"Loaded {len(ref):,} O*NET reference embeddings (dim={embeddings.shape[1]})")
    return ref


def build_market_centroids(
    enriched_dir: Path,
    embeddings_dir: Path,
    onet_codes: list,
    min_year: int = 2014,
    min_jobs: int = 50,
) -> dict:
    """
    Build mean market embedding per (occupation, year).

    Returns: dict[(onet_code, year)] → centroid vector (1024-dim)
    """
    log.info(f"Building market centroids for {len(onet_codes)} occupations...")

    # Collect job hashes per (onet_code, year) from enriched metadata
    hash_to_info = {}  # job_hash → (onet_code, year)

    for parquet_file in sorted(enriched_dir.glob("*.parquet")):
        df = pl.read_parquet(
            parquet_file,
            columns=["JOB_HASH", "ONET_OCCUPATION_CODE", "YEAR"],
        )
        df = df.filter(
            pl.col("ONET_OCCUPATION_CODE").is_in(onet_codes)
            & pl.col("YEAR").is_not_null()
            & (pl.col("YEAR") >= min_year)
        )
        for row in df.iter_rows(named=True):
            hash_to_info[row["JOB_HASH"]] = (row["ONET_OCCUPATION_CODE"], int(row["YEAR"]))

    log.info(f"Collected {len(hash_to_info):,} relevant job hashes")

    # Load embeddings and group by (onet_code, year)
    embeddings_by_group = defaultdict(list)

    for npz_file in sorted(embeddings_dir.glob("*.npz")):
        data = np.load(npz_file, allow_pickle=True)
        job_hashes = data["job_hashes"]
        embeddings = data["embeddings"]

        for i, jh in enumerate(job_hashes):
            if jh in hash_to_info:
                onet_code, year = hash_to_info[jh]
                embeddings_by_group[(onet_code, year)].append(embeddings[i])

        del data, embeddings, job_hashes

    log.info(f"Grouped embeddings into {len(embeddings_by_group):,} (occ, year) buckets")

    # Compute centroids
    centroids = {}
    for (onet_code, year), emb_list in embeddings_by_group.items():
        if len(emb_list) >= min_jobs:
            centroid = np.vstack(emb_list).mean(axis=0)
            # Re-normalize centroid
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            centroids[(onet_code, year)] = centroid

    log.info(f"Computed {len(centroids):,} centroids (min {min_jobs} jobs)")
    return centroids


def compute_gap_scores(
    centroids: dict,
    onet_reference: dict,
    baseline_year: int = 2014,
) -> list:
    """
    Compute G(o, t) = 1 − cos(V_market(o,t), V_O*NET(o))
    and temporal divergence D_t = G(o,t) − G(o,t0).

    Returns list of dicts with fields:
      onet_code, onet_title, year, gap_score, temporal_divergence,
      velocity (dG/dt), acceleration (d²G/dt²)
    """
    results = []

    # Group centroids by occupation
    by_occ = defaultdict(dict)  # onet_code → year → centroid
    for (onet_code, year), centroid in centroids.items():
        if onet_code in onet_reference:
            by_occ[onet_code][year] = centroid

    for onet_code, year_centroids in by_occ.items():
        ref_emb = onet_reference[onet_code]["embedding"]
        title = onet_reference[onet_code]["title"]

        years = sorted(year_centroids.keys())

        # Compute gap score per year
        gap_scores_by_year = {}
        for year in years:
            g = cosine(year_centroids[year], ref_emb)   # cosine distance = 1 - cos_sim
            gap_scores_by_year[year] = float(g)

        # Baseline gap (earliest year or specified baseline)
        baseline_g = gap_scores_by_year.get(
            baseline_year,
            gap_scores_by_year[years[0]],  # fallback to earliest year
        )

        # Temporal divergence, velocity, acceleration
        gap_values = [gap_scores_by_year[y] for y in years]

        for i, year in enumerate(years):
            g = gap_scores_by_year[year]
            temporal_divergence = g - baseline_g

            # Velocity (1st derivative): rate of change from previous year
            velocity = None
            if i > 0:
                velocity = g - gap_scores_by_year[years[i - 1]]

            # Acceleration (2nd derivative): change in velocity
            acceleration = None
            if i > 1:
                v_prev = gap_scores_by_year[years[i - 1]] - gap_scores_by_year[years[i - 2]]
                v_curr = velocity
                acceleration = v_curr - v_prev

            results.append({
                "onet_code": onet_code,
                "onet_title": title,
                "year": year,
                "gap_score": g,
                "temporal_divergence": temporal_divergence,
                "velocity": velocity,
                "acceleration": acceleration,
                "n_jobs": None,  # Populated separately if needed
            })

    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Gap Score computation")
    parser.add_argument("--enriched-dir", type=Path, required=True)
    parser.add_argument("--embeddings-dir", type=Path, required=True)
    parser.add_argument("--onet-reference", type=Path, required=True,
                        help="onet_reference_embeddings.npz from Phase 3b")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-year", type=int, default=2014)
    parser.add_argument("--baseline-year", type=int, default=2014)
    parser.add_argument("--min-jobs", type=int, default=50,
                        help="Minimum jobs per (occupation, year) to include")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load O*NET reference vectors
    onet_reference = load_onet_reference(args.onet_reference)

    # Load onet codes from reference (all 1016 occupations)
    onet_codes = list(onet_reference.keys())

    # Build market centroids per (occ, year)
    centroids = build_market_centroids(
        enriched_dir=args.enriched_dir,
        embeddings_dir=args.embeddings_dir,
        onet_codes=onet_codes,
        min_year=args.min_year,
        min_jobs=args.min_jobs,
    )

    # Compute gap scores
    results = compute_gap_scores(
        centroids=centroids,
        onet_reference=onet_reference,
        baseline_year=args.baseline_year,
    )

    # Save
    df = pl.DataFrame(results)
    out_parquet = args.output_dir / "gap_scores_annual.parquet"
    df.write_parquet(out_parquet, compression="snappy")
    log.info(f"Saved {len(df):,} gap score records → {out_parquet}")

    # Summary per occupation
    summary = (
        df.group_by("onet_code")
        .agg([
            pl.first("onet_title"),
            pl.col("gap_score").mean().alias("mean_gap_score"),
            pl.col("gap_score").max().alias("max_gap_score"),
            pl.col("gap_score").min().alias("min_gap_score"),
            pl.col("temporal_divergence").max().alias("max_temporal_divergence"),
            pl.col("year").count().alias("years_covered"),
        ])
        .sort("mean_gap_score", descending=True)
    )

    out_summary = args.output_dir / "gap_scores_summary.json"
    summary.write_json(str(out_summary))
    log.info(f"Saved summary → {out_summary}")

    # Print top 20 by mean gap score
    log.info("\nTop 20 occupations by mean Gap Score G = 1 - cos(V_market, V_O*NET):")
    log.info(f"{'Rank':<5} {'Code':<15} {'Title':<45} {'Mean G':>8} {'Max G':>8}")
    for i, row in enumerate(summary.head(20).iter_rows(named=True), 1):
        log.info(
            f"{i:<5} {row['onet_code']:<15} {row['onet_title']:<45} "
            f"{row['mean_gap_score']:>8.4f} {row['max_gap_score']:>8.4f}"
        )


if __name__ == "__main__":
    main()
