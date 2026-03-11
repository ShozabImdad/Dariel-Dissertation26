#!/bin/bash
#SBATCH --job-name=pipeline_v2
#SBATCH --output=logs/pipeline_v2_%A_%a.out
#SBATCH --error=logs/pipeline_v2_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

# ============================================================================
# pipeline_v2 Master SLURM Script
# PhD Dissertation: A Hybrid Clustering Framework for Labor Market Analysis
# ============================================================================
# Usage:
#   sbatch --array=0-3 run_pipeline_v2.slurm   # Phase 3 embedding (4 workers)
#   sbatch run_pipeline_v2.slurm               # Single worker
#
# PHASES (run sequentially via job dependencies):
#   Phase 1: Cleaning      — already completed locally
#   Phase 2: Enrichment    — join cleaned + metadata
#   Phase 3: Embedding     — bge-large (GPU required)
#   Phase 4: Gap Score     — compare to O*NET references
#   Phase 5: Divergence    — temporal analysis
#   Phase 6: Skills        — extract from clean text
#   Phase 7: Clustering    — HDBSCAN + K-Means
#   Phase 8: Analysis      — robustness + structural breaks
# ============================================================================

set -euo pipefail

# ---- Environment ----
source ~/.bashrc
conda activate phd_env   # Update with actual conda env name

export HPC_HOME="${HOME}"
export PIPELINE_DIR="${HPC_HOME}/pipeline_v2"
export DATA_DIR="${HPC_HOME}/data"
export OUTPUT_DIR="${DATA_DIR}/pipeline_v2"

WORKER_ID=${SLURM_ARRAY_TASK_ID:-0}
NUM_WORKERS=${SLURM_ARRAY_TASK_COUNT:-1}

mkdir -p "${OUTPUT_DIR}" "${PIPELINE_DIR}/logs"

echo "=================================="
echo "Pipeline V2 — Worker ${WORKER_ID}/${NUM_WORKERS}"
echo "SLURM Job: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none')"
echo "=================================="

# ============================================================================
# PHASE: Set via environment variable PIPELINE_PHASE
# Default: phase3_embedding
# ============================================================================
PHASE="${PIPELINE_PHASE:-phase3_embedding}"

case "$PHASE" in

  # --------------------------------------------------------------------------
  phase1_cleaning)
    echo "Phase 1: Text Cleaning"
    python "${PIPELINE_DIR}/phase1_cleaning/clean_job_descriptions.py" \
      --input-dir "${DATA_DIR}/job_analytics/enriched" \
      --output-dir "${OUTPUT_DIR}/cleaned" \
      --worker-id "${WORKER_ID}" \
      --num-workers "${NUM_WORKERS}"
    ;;

  # --------------------------------------------------------------------------
  phase2_enrichment)
    echo "Phase 2: Enrichment"
    python "${PIPELINE_DIR}/phase2_enrichment/enrich_jobs.py" \
      --cleaned-dir "${OUTPUT_DIR}/cleaned" \
      --dewei-dir "${DATA_DIR}/dewei" \
      --output-dir "${OUTPUT_DIR}/enriched_clean" \
      --min-year 2014 \
      --worker-id "${WORKER_ID}" \
      --num-workers "${NUM_WORKERS}"
    ;;

  # --------------------------------------------------------------------------
  phase3_embedding)
    echo "Phase 3a: BGE-Large Embedding"
    python "${PIPELINE_DIR}/phase3_embedding/embed_bge_large.py" \
      --input-dir "${OUTPUT_DIR}/enriched_clean" \
      --output-dir "${OUTPUT_DIR}/embeddings_bge_large" \
      --batch-size 64 \
      --worker-id "${WORKER_ID}" \
      --num-workers "${NUM_WORKERS}"
    ;;

  # --------------------------------------------------------------------------
  phase3_onet_reference)
    echo "Phase 3b: O*NET Reference Embeddings"
    python "${PIPELINE_DIR}/phase3_embedding/embed_onet_reference.py" \
      --onet-dir "${DATA_DIR}/onet_v29.1" \
      --output-file "${OUTPUT_DIR}/onet_reference_embeddings.npz"
    ;;

  # --------------------------------------------------------------------------
  phase4_gap_score)
    echo "Phase 4: Gap Score Computation"
    python "${PIPELINE_DIR}/phase4_gap_score/compute_gap_scores.py" \
      --enriched-dir "${OUTPUT_DIR}/enriched_clean" \
      --embeddings-dir "${OUTPUT_DIR}/embeddings_bge_large" \
      --onet-reference "${OUTPUT_DIR}/onet_reference_embeddings.npz" \
      --output-dir "${OUTPUT_DIR}/gap_scores" \
      --min-year 2014
    ;;

  # --------------------------------------------------------------------------
  phase5_divergence)
    echo "Phase 5: Temporal Divergence"
    python "${PIPELINE_DIR}/phase5_divergence/compute_temporal_divergence.py" \
      --enriched-dir "${OUTPUT_DIR}/enriched_clean" \
      --embeddings-dir "${OUTPUT_DIR}/embeddings_bge_large" \
      --skills-dir "${OUTPUT_DIR}/skills_clean" \
      --onet-codes-yaml "${PIPELINE_DIR}/config/onet_codes.yaml" \
      --output-dir "${OUTPUT_DIR}/divergence_results" \
      --min-year 2014 \
      --max-year 2025
    ;;

  # --------------------------------------------------------------------------
  *)
    echo "ERROR: Unknown phase '${PHASE}'"
    echo "Valid phases: phase1_cleaning, phase2_enrichment, phase3_embedding,"
    echo "              phase3_onet_reference, phase4_gap_score, phase5_divergence"
    exit 1
    ;;

esac

echo "=================================="
echo "Phase '${PHASE}' complete"
echo "=================================="
