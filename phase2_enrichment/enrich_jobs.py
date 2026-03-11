#!/usr/bin/env python3
"""
Phase 2: Job Enrichment
=======================
Joins cleaned job descriptions with all metadata tables to produce
the enriched parquet files used by all downstream phases.

Input:
  - Cleaned parquet files (JOB_HASH, JOB_DESCRIPTION_CLEAN) from Phase 1
  - Raw Lightcast tables: job-records, onet-taxonomy, remote-tag,
    structured-fields, pit-company-ref, company-ticker-ref

Output:
  - Enriched parquet per batch with columns:
    JOB_HASH, JOB_DESCRIPTION_CLEAN, TITLE, COMPANY_NAME, COMPANY_ID,
    CITY, STATE, COUNTRY, CREATED, YEAR, ONET_OCCUPATION_CODE,
    REMOTE_STATUS, COMPENSATION, EMPLOYMENT_TYPE, EXPERIENCE_REQUIRED,
    EDUCATION_REQUIREMENTS, NAICS_CODE, COMPANY_URL, TICKER_SYMBOL

NOTE: This script replaces process_jobs.py which had 2 critical bugs:
  - Bug 1: Read raw JOB_DESCRIPTION instead of JOB_DESCRIPTION_CLEAN
  - Bug 2: Used bge-base for embedding (now moved to Phase 3)

Author: Muhammad Shozab Imdad (for Dariel Bobadilla PhD dissertation)
"""

import argparse
import logging
import sys
from pathlib import Path

import duckdb
import polars as pl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SQL: Join all metadata tables around a batch of cleaned job hashes
# ---------------------------------------------------------------------------
ENRICHMENT_SQL = """
SELECT
    jd.JOB_HASH,
    jd.JOB_DESCRIPTION_CLEAN,
    jr.TITLE,
    jr.COMPANY_NAME,
    jr.COMPANY_ID,
    jr.CITY,
    jr.STATE,
    jr.COUNTRY,
    jr.CREATED,
    EXTRACT(YEAR FROM jr.CREATED)::DOUBLE AS YEAR,
    ot.ONET_OCCUPATION_CODE,
    rt.REMOTE_STATUS,
    sf.COMPENSATION,
    sf.EMPLOYMENT_TYPE,
    sf.EXPERIENCE_REQUIRED,
    sf.EDUCATION_REQUIREMENTS,
    pc.NAICS_CODE,
    pc.COMPANY_URL,
    ct.TICKER_SYMBOL
FROM
    read_parquet('{cleaned_path}') AS jd
LEFT JOIN
    read_parquet('{records_glob}') AS jr
    ON jd.JOB_HASH = jr.JOB_HASH
LEFT JOIN
    read_parquet('{onet_glob}') AS ot
    ON jd.JOB_HASH = ot.JOB_HASH
LEFT JOIN
    read_parquet('{remote_glob}') AS rt
    ON jd.JOB_HASH = rt.JOB_HASH
LEFT JOIN
    read_parquet('{structured_glob}') AS sf
    ON jd.JOB_HASH = sf.JOB_HASH
LEFT JOIN
    read_parquet('{company_glob}') AS pc
    ON jr.COMPANY_ID = pc.COMPANY_ID
LEFT JOIN
    read_parquet('{ticker_glob}') AS ct
    ON jr.COMPANY_ID = ct.COMPANY_ID AND ct.PRIMARY_FLAG = true
WHERE
    ot.ONET_OCCUPATION_CODE != '99-9999.00'
    AND jr.COUNTRY = 'USA'
    AND EXTRACT(YEAR FROM jr.CREATED) >= {min_year}
"""


def enrich_batch(
    cleaned_path: Path,
    records_glob: str,
    onet_glob: str,
    remote_glob: str,
    structured_glob: str,
    company_glob: str,
    ticker_glob: str,
    output_path: Path,
    min_year: int = 2014,
    con: duckdb.DuckDBPyConnection = None,
) -> int:
    """Enrich a single cleaned parquet file by joining metadata tables."""
    if output_path.exists():
        log.info(f"  Skipping (already exists): {output_path.name}")
        return 0

    sql = ENRICHMENT_SQL.format(
        cleaned_path=cleaned_path,
        records_glob=records_glob,
        onet_glob=onet_glob,
        remote_glob=remote_glob,
        structured_glob=structured_glob,
        company_glob=company_glob,
        ticker_glob=ticker_glob,
        min_year=min_year,
    )

    df = con.execute(sql).pl()

    if len(df) == 0:
        log.warning(f"  No rows after join for {cleaned_path.name}")
        return 0

    df.write_parquet(output_path, compression="snappy")
    log.info(f"  Enriched {len(df):,} rows → {output_path.name}")
    return len(df)


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Job Enrichment")
    parser.add_argument(
        "--cleaned-dir",
        type=Path,
        required=True,
        help="Directory with cleaned parquet files from Phase 1",
    )
    parser.add_argument(
        "--dewei-dir",
        type=Path,
        required=True,
        help="Root of raw Lightcast (dewei) data tables",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for enriched parquet files",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=2014,
        help="Minimum posting year to include (default: 2014)",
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

    # Build glob patterns for Lightcast tables
    dewei = args.dewei_dir
    records_glob = str(dewei / "job-records" / "job-records" / "*.parquet")
    onet_glob = str(dewei / "onet-taxonomy" / "onet-taxonomy" / "*.parquet")
    remote_glob = str(dewei / "remote-tag" / "remote-tag" / "*.parquet")
    structured_glob = str(dewei / "structured-fields" / "structured-fields" / "*.parquet")
    company_glob = str(dewei / "pit-company-ref" / "*.parquet")
    ticker_glob = str(dewei / "company-ticker-ref" / "*.parquet")

    # Get all cleaned files assigned to this worker
    all_files = sorted(args.cleaned_dir.glob("*.parquet"))
    my_files = [f for i, f in enumerate(all_files) if i % args.num_workers == args.worker_id]

    log.info(f"Worker {args.worker_id}/{args.num_workers}: processing {len(my_files)} files")

    con = duckdb.connect()
    total_rows = 0

    for i, cleaned_path in enumerate(my_files):
        output_path = args.output_dir / cleaned_path.name
        log.info(f"[{i+1}/{len(my_files)}] {cleaned_path.name}")

        try:
            n = enrich_batch(
                cleaned_path=cleaned_path,
                records_glob=records_glob,
                onet_glob=onet_glob,
                remote_glob=remote_glob,
                structured_glob=structured_glob,
                company_glob=company_glob,
                ticker_glob=ticker_glob,
                output_path=output_path,
                min_year=args.min_year,
                con=con,
            )
            total_rows += n
        except Exception as e:
            log.error(f"  FAILED: {e}")
            continue

    con.close()
    log.info(f"Done. Total enriched rows: {total_rows:,}")


if __name__ == "__main__":
    main()
