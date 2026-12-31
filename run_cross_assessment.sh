#!/bin/bash
#SBATCH --job-name=cross-assess
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-8%9
#SBATCH --output=logs/cross_assess_%A_%a.out
#SBATCH --error=logs/cross_assess_%A_%a.err

# Who assesses a proposal better? Each assessor model rates a sample of stored proposals
# from each proposer's published runs (scripts/cross_assessment.py). No game calls: the
# outcomes are already in the traces. One array task = one assessor x one proposer:
#   task = 3 * assessor_index + proposer_index
#   assessors: 0 qwen3:14b, 1 gemma4:12b, 2 ministral-3:14b
#   proposers: 0 A1 (qwen3:14b), 1 A4 (gemma4:12b), 2 A5 (ministral-3:14b)
# 20 proposals per trace, 50 traces per proposer -> about 1,000 calls per task.
# --resume lets a task cut by the time limit continue when resubmitted.

set -euo pipefail

cd /global/home/hpc6237/Contexto

module load python/3.11.5
source /global/home/hpc6237/venvs/contexto/bin/activate

export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="$HOME/ollama_models"

ASSESSORS=(qwen3:14b gemma4:12b ministral-3:14b)
PROPOSERS=(A1 A4 A5)
ASSESSOR=${ASSESSORS[$((SLURM_ARRAY_TASK_ID / 3))]}
PROPOSER=${PROPOSERS[$((SLURM_ARRAY_TASK_ID % 3))]}
ASSESSOR_TAG=$(echo "$ASSESSOR" | tr ':' '_')

TRACE_DIR="traces/batch/traces/rq1_${PROPOSER}"
if [ ! -d "$TRACE_DIR" ]; then TRACE_DIR="traces/rq1_${PROPOSER}"; fi
OUT_DIR="traces/cross_assessment/${ASSESSOR_TAG}/${PROPOSER}"
mkdir -p logs "$OUT_DIR"

PORT=$((20000 + (SLURM_JOB_ID + SLURM_ARRAY_TASK_ID) % 20000))
export OLLAMA_HOST="127.0.0.1:${PORT}"
export OLLAMA_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OLLAMA_KEEP_ALIVE=12h
export OLLAMA_REQUEST_TIMEOUT_SECONDS=900

OLLAMA_LOG="logs/ollama_cross_assess_${ASSESSOR_TAG}_${PROPOSER}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
METADATA="${OUT_DIR}/ollama_metadata_job${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"

echo "===== CROSS ASSESSMENT ====="
echo "Job ID: $SLURM_JOB_ID  array task: $SLURM_ARRAY_TASK_ID  assessor: $ASSESSOR  proposer: $PROPOSER  host: $(hostname)  date: $(date)"
echo "OLLAMA_BASE_URL=$OLLAMA_BASE_URL trace dir: $TRACE_DIR"
python --version
nvidia-smi || true

ollama serve > "$OLLAMA_LOG" 2>&1 &
OLLAMA_PID=$!
cleanup() { kill "$OLLAMA_PID" 2>/dev/null || true; }
trap cleanup EXIT

READY=0
for attempt in $(seq 1 24); do
    if ollama list >/dev/null 2>&1; then READY=1; break; fi
    sleep 5
done
if [ "$READY" -ne 1 ]; then echo "ERROR: Ollama failed to start."; exit 1; fi

{
    echo "Job ID: $SLURM_JOB_ID  array task: $SLURM_ARRAY_TASK_ID  assessor: $ASSESSOR  proposer: $PROPOSER  host: $(hostname)  date: $(date)"
    echo; echo "===== nvidia-smi ====="; nvidia-smi
    echo; echo "===== ollama --version ====="; ollama --version
    echo; echo "===== ollama list ====="; ollama list
} > "$METADATA"

echo "===== START ====="
python scripts/cross_assessment.py \
  "${TRACE_DIR}/ea_llm_self_adaptive_api_*_run*_*.json" \
  --assessor "$ASSESSOR" \
  --per-trace 20 \
  --seed 0 \
  --resume \
  --output "$OUT_DIR"

STATUS=$?
echo "===== FINISHED assessor=$ASSESSOR proposer=$PROPOSER status=$STATUS date=$(date) ====="
exit "$STATUS"
