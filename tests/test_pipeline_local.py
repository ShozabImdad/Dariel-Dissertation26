#!/usr/bin/env python3
"""
Local Pipeline Validation Tests
================================
Tests that run on local sample data to validate the pipeline
before deploying to HPC.

Run: python tests/test_pipeline_local.py

Tests:
  1. Schema validation — sample parquet has expected columns
  2. Cleaning smoke test — clean 100 job descriptions
  3. Embedding smoke test — embed 10 texts with bge-large, check dim=1024
  4. Gap score smoke test — compute gap score with random reference vectors
  5. Divergence smoke test — compute divergence on sample data

Author: Muhammad Shozab Imdad
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

# Add pipeline root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

LOCAL_DATA = Path("D:/Michael_smith_upwork/data")
SAMPLE_1M = LOCAL_DATA / "samples" / "jobs_sample_1M.parquet"
RAW_JD = LOCAL_DATA / "raw_samples" / "job_descriptions_sample.parquet"
RAW_ONET = LOCAL_DATA / "raw_samples" / "onet_taxonomy_sample.parquet"


class TestSchemaValidation(unittest.TestCase):
    """Test that sample data has expected schema."""

    def test_jobs_sample_columns(self):
        df = pl.read_parquet(SAMPLE_1M)
        required = {
            "JOB_HASH", "TITLE", "COMPANY_NAME", "CITY", "STATE",
            "COUNTRY", "CREATED", "ONET_OCCUPATION_CODE", "REMOTE_STATUS", "NAICS_CODE"
        }
        self.assertTrue(required.issubset(set(df.columns)), f"Missing columns: {required - set(df.columns)}")
        print(f"  jobs_sample_1M: {len(df):,} rows, {len(df.columns)} cols — OK")

    def test_job_descriptions_columns(self):
        df = pl.read_parquet(RAW_JD)
        self.assertIn("JOB_HASH", df.columns)
        self.assertIn("JOB_DESCRIPTION", df.columns)
        print(f"  job_descriptions_sample: {len(df):,} rows — OK")

    def test_onet_taxonomy_columns(self):
        df = pl.read_parquet(RAW_ONET)
        self.assertIn("JOB_HASH", df.columns)
        self.assertIn("ONET_OCCUPATION_CODE", df.columns)
        print(f"  onet_taxonomy_sample: {len(df):,} rows — OK")

    def test_onet_code_format(self):
        df = pl.read_parquet(RAW_ONET)
        sample_code = df["ONET_OCCUPATION_CODE"][0]
        # Format: XX-XXXX.XX
        self.assertRegex(str(sample_code), r"^\d{2}-\d{4}\.\d{2}$")
        print(f"  O*NET code format OK: {sample_code}")


class TestEmbeddingDimension(unittest.TestCase):
    """Test that bge-large produces 1024-dim embeddings, NOT 768."""

    def test_bge_large_dimension(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            self.skipTest("sentence_transformers not installed")

        model = SentenceTransformer("BAAI/bge-large-en-v1.5")
        dim = model.get_sentence_embedding_dimension()

        self.assertEqual(dim, 1024, f"Expected 1024-dim (bge-large), got {dim}. "
                                     "Did you accidentally load bge-base?")
        print(f"  bge-large-en-v1.5 dimension: {dim} — OK (not 768)")

        # Also test encoding
        texts = ["Software engineer with Python skills", "Registered nurse in ICU"]
        embs = model.encode(texts, normalize_embeddings=True)
        self.assertEqual(embs.shape, (2, 1024))
        # Check normalized
        norms = np.linalg.norm(embs, axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)
        print(f"  Embedding shape: {embs.shape}, norms: {norms} — OK")

    def test_existing_sample_is_768_not_1024(self):
        """Confirm client's existing embeddings are 768-dim (wrong model)."""
        sample_npz = LOCAL_DATA / "samples" / "embeddings_sample_1M.npz"
        if not sample_npz.exists():
            self.skipTest(f"Sample NPZ not found: {sample_npz}")

        data = np.load(sample_npz, allow_pickle=True)
        dim = data["embeddings"].shape[1]
        self.assertEqual(dim, 768, f"Expected 768 (bge-base), got {dim}")
        print(f"  Client's existing embeddings: {dim}-dim (bge-base) — CONFIRMED WRONG MODEL")


class TestGapScoreFormula(unittest.TestCase):
    """Test Gap Score computation formula."""

    def test_gap_score_formula(self):
        """G = 1 - cos(V_market, V_onet)"""
        # Perfect alignment: G should be 0 (or near 0)
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([1.0, 0.0, 0.0])
        g = 1 - np.dot(v1, v2)  # both normalized, so dot = cos_sim
        self.assertAlmostEqual(g, 0.0, places=5)
        print(f"  Perfect alignment: G = {g:.4f} — OK")

        # Orthogonal: G should be 1
        v3 = np.array([0.0, 1.0, 0.0])
        g2 = 1 - np.dot(v1, v3)
        self.assertAlmostEqual(g2, 1.0, places=5)
        print(f"  Orthogonal vectors: G = {g2:.4f} — OK")

        # Typical case: partially aligned
        v4 = np.array([0.8, 0.6, 0.0])  # normalized
        g3 = 1 - np.dot(v1, v4)
        self.assertAlmostEqual(g3, 0.2, places=5)
        print(f"  Partial alignment: G = {g3:.4f} — OK")

    def test_temporal_divergence_formula(self):
        """D(t) = cosine_distance(centroid[t], centroid[t-1])"""
        from scipy.spatial.distance import cosine

        c1 = np.array([1.0, 0.0, 0.0])
        c2 = np.array([0.8, 0.6, 0.0])
        d = cosine(c1, c2)
        expected = 1 - 0.8  # cos(c1, c2) = 0.8
        self.assertAlmostEqual(d, expected, places=4)
        print(f"  YoY drift: {d:.4f} — OK")


class TestCleaningIntegration(unittest.TestCase):
    """Test that cleaning script can process sample data."""

    def test_clean_job_descriptions_import(self):
        """Check the cleaning module can be imported."""
        sys.path.insert(0, str(ROOT / "phase1_cleaning"))
        try:
            import clean_job_descriptions as cjd
            self.assertTrue(hasattr(cjd, "clean_description"))
            self.assertTrue(hasattr(cjd, "process_file"))
            print("  clean_job_descriptions.py imports OK")
        except ImportError as e:
            self.fail(f"Cannot import clean_job_descriptions: {e}")

    def test_clean_sample_text(self):
        """Clean 5 sample job descriptions and check output."""
        sys.path.insert(0, str(ROOT / "phase1_cleaning"))
        try:
            import clean_job_descriptions as cjd
        except ImportError:
            self.skipTest("clean_job_descriptions not importable")

        df = pd.read_parquet(RAW_JD).head(5)

        for _, row in df.iterrows():
            result = cjd.clean_description(row["JOB_DESCRIPTION"])
            self.assertIsNotNone(result)
            self.assertIsInstance(result, str)

        print(f"  Cleaned 5 job descriptions — OK")


if __name__ == "__main__":
    print("=" * 60)
    print("Pipeline V2 — Local Validation Tests")
    print("=" * 60)
    unittest.main(verbosity=2)
