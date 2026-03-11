# pipeline_v2 — PhD Dissertation Pipeline (Correct Implementation)

**Dissertation:** A Hybrid Clustering Framework for Real-Time Labor Market Analysis Using AI and NLP
**Author:** Dariel Bobadilla, Stevens Institute of Technology
**Freelancer:** Muhammad Shozab Imdad
**Last Updated:** 2026-02-25

---

## Why This Folder Exists

The client's existing pipeline (`client_work/scripts/pipeline/`) has 4 fundamental scientific errors
that invalidate all preliminary results in Chapter 4:

| # | Error | Impact |
|---|-------|--------|
| 1 | Wrong embedding model (`bge-base` 768-dim) | Dissertation requires `bge-large` 1024-dim |
| 2 | Raw uncleaned text used for embeddings | Section 3.3 requires three-layer cleaning pipeline |
| 3 | Hardcoded 8000-char truncation in multimodel script | Methodologically incorrect; model handles token limit |
| 4 | Gap Score G = 1 − cos(V_market, V_O*NET) never implemented | Core dissertation metric missing |

This folder is a clean rebuild that implements the dissertation methodology correctly.

---

## Pipeline Architecture

```
Phase 1: Text Cleaning
    clean_job_descriptions.py  ← COMPLETED (v4)
    Input:  enriched/*.parquet (JOB_DESCRIPTION)
    Output: cleaned/*.parquet  (JOB_DESCRIPTION_CLEAN)

Phase 2: Enrichment (optional — enriched data already joined)
    enrich_jobs.py
    Input:  raw dewei tables (job-descriptions, job-records, onet-taxonomy, etc.)
    Output: enriched/*.parquet with all metadata + JOB_DESCRIPTION_CLEAN

Phase 3: Embedding Generation
    embed_bge_large.py         ← PRIMARY (bge-large-en-v1.5, 1024-dim)
    embed_e5_large.py          ← VALIDATION (e5-large-v2, 1024-dim)
    embed_onet_reference.py    ← O*NET reference vectors (V_O*NET per occupation)
    Input:  cleaned/*.parquet (JOB_DESCRIPTION_CLEAN)
    Output: embeddings_bge_large/*.npz  shape=(N, 1024)
            embeddings_e5_large/*.npz   shape=(N, 1024)
            onet_reference_embeddings.npz  shape=(1016, 1024)

Phase 4: Gap Score Computation
    compute_gap_scores.py
    Formula: G = 1 − cos(V_market, V_O*NET)
    Input:  embeddings_bge_large/*.npz + onet_reference_embeddings.npz
    Output: gap_scores/*.parquet (JOB_HASH, ONET_CODE, YEAR, GAP_SCORE)

Phase 5: Temporal Divergence Analysis
    compute_temporal_divergence.py
    Formula: D_t = Σ cosine_distance(centroid[t], centroid[t+1])
              JSD = Σ JS_divergence(skill_dist[t], skill_dist[t+1])
    Input:  embeddings_bge_large/*.npz + jobs_sample_1M.parquet
    Output: divergence_results/*.json + divergence_results/*.csv

Phase 6: Skills Extraction (from CLEAN text)
    extract_skills_clean.py
    Input:  cleaned/*.parquet (JOB_DESCRIPTION_CLEAN)
    Output: skills_clean/*.parquet (JOB_HASH, SKILL, SKILL_TYPE, CONFIDENCE)
    NOTE: Uses cleaned text, NOT raw JOB_DESCRIPTION

Phase 7: Clustering
    cluster_embeddings.py
    Algorithms: HDBSCAN (primary) + K-Means k=500
                Mini-Batch K-Means for 95M+ scale
    Input:  embeddings_bge_large/*.npz
    Output: clusters/*.parquet (JOB_HASH, CLUSTER_ID, CLUSTER_LABEL)

Phase 8: Analysis & Robustness Testing
    robustness_comparison.py   ← Spearman/Kendall rank correlation across models
    structural_breaks.py       ← Bai-Perron structural break detection
    Input:  divergence_results/ + gap_scores/
    Output: analysis_results/
```

---

## Key Technical Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Primary embedding model | `BAAI/bge-large-en-v1.5` | Dissertation lines 1893–1895; 1024-dim |
| Validation model | `intfloat/e5-large-v2` | Dissertation robustness testing |
| Text input column | `JOB_DESCRIPTION_CLEAN` | After three-layer cleaning pipeline |
| Max text length | None (model handles 512 tokens) | No hardcoded truncation |
| O*NET reference | Full descriptions from O*NET v29.1 | Needed for Gap Score G = 1 − cos |
| Skills extraction | JobBERT on clean text | Current approach, to be Lightcast-aligned |
| Clustering | HDBSCAN + K-Means k=500 | Dissertation specification |
| Temporal scope | 2014–2025 | Data coverage + methodology |

---

## Data Flow

```
Raw Lightcast Data (on HPC)
        │
        ▼
[Phase 1] clean_job_descriptions.py
        │  JOB_DESCRIPTION_CLEAN
        ▼
[Phase 2] enrich_jobs.py (adds ONET_CODE, YEAR, metadata)
        │  enriched_clean.parquet
        ▼
[Phase 3] embed_bge_large.py
        │  embeddings (N, 1024)
        ▼
      ┌─┴──────────────────────┐
      │                        │
[Phase 4]                  [Phase 5]
compute_gap_scores.py      compute_temporal_divergence.py
G = 1 − cos(V_mkt, V_onet)  YoY centroid drift
      │                        │
      └──────────┬─────────────┘
                 │
           [Phase 8]
     robustness_comparison.py
     structural_breaks.py
```

---

## File Naming Conventions

- Input enriched parquet: `enriched_NNNN.parquet` (matching client convention)
- Output embeddings: `embeddings_NNNN.npz` (keys: `embeddings`, `job_hashes`)
- Output embeddings shape: `(N, 1024)` — NOT 768
- All parquet outputs use Snappy compression
- SLURM logs: `logs/phase{N}_{JOBID}.out`

---

## Pending (Waiting for Client)

- [ ] O*NET v29.1 occupation descriptions text (for Phase 3 + Phase 4)
- [ ] ESCO-O*NET crosswalk file path on HPC
- [ ] Lightcast skills taxonomy CSV path on HPC
- [ ] Clarify: Is Gap Score or YoY divergence the PRIMARY dissertation metric? (Q1)
- [ ] Confirm: Run full 121M or start with 2M/year subset? (Q4)

---

## Status

| Phase | Status | Notes |
|-------|--------|-------|
| Phase 1 — Cleaning | COMPLETE | `clean_job_descriptions.py` v4 |
| Phase 2 — Enrichment | IN PROGRESS | Writing `enrich_jobs.py` |
| Phase 3 — Embedding | PENDING | Waiting on model + path setup |
| Phase 4 — Gap Score | PENDING | Waiting on O*NET descriptions (Q5) |
| Phase 5 — Divergence | PENDING | Ready to write after Q1 answered |
| Phase 6 — Skills | PENDING | Ready to write |
| Phase 7 — Clustering | PENDING | Ready to write |
| Phase 8 — Analysis | PENDING | Waiting on upstream |
