#!/bin/bash
#SBATCH --job-name=cal-fb-stored
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-29%10
#SBATCH --output=logs/cal_fb_stored_%A_%a.out
#SBATCH --error=logs/cal_fb_stored_%A_%a.err

# Calibration feedback, stage 1: the stored mutation prompts of the published runs
# re-run with the operator's own record of stated chances against returned ranks
# inserted before the self-report request (scripts/rq2_replay.py, conditions
# record_summary / record_events / record_reversed / reasons / reasons_outcomes),
# next to a fresh genuine call and a second genuine sample as the sampling
# reference. Every proposed word is graded (--grade-all-proposed) so the records
# carry the paper's best-proposed-word outcome.
#
# One array task = one model x one game, all seven conditions, sequentially.
#   tasks  0-9  : A1  qwen3:14b        traces/batch/traces/rq1_A1  40 events per trace (the published 754)
#   tasks 10-19 : A4  gemma4:12b       traces/batch/traces/rq1_A4  40 events per trace (all 315 eligible)
#   tasks 20-29 : A5  ministral-3:14b  traces/batch/traces/rq1_A5  20 events per trace (about 600)
# Submit a subset with e.g. `sbatch --array=0-9 run_calibration_feedback_stored.sh`.
# --resume lets a task cut by the time limit be resubmitted and continue.
# Each (model, game) has its own rank-cache file, so tasks never share one.

set -euo pipefail

cd /global/home/hpc6237/Contexto

module load python/3.11.5
source /global/home/hpc6237/venvs/contexto/bin/activate

export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="$HOME/ollama_models"
export RANK_CACHE_ENABLED=1

GAMES=(1303 1307 1319 1327 1335 1352 1364 1365 1372 1384)
ARMS=(A1 A4 A5)
EVENTS=(40 40 20)

ARM_INDEX=$((SLURM_ARRAY_TASK_ID / 10))
GAME=${GAMES[$((SLURM_ARRAY_TASK_ID % 10))]}
ARM=${ARMS[$ARM_INDEX]}
EVENTS_PER_TRACE=${EVENTS[$ARM_INDEX]}

export RANK_CACHE_DIR="data/rank_cache_${ARM}"

OUT_DIR="traces/calibration_feedback/stored/${ARM}/${GAME}"
mkdir -p logs "$OUT_DIR"

PORT=$((20000 + (SLURM_JOB_ID + SLURM_ARRAY_TASK_ID) % 20000))
export OLLAMA_HOST="127.0.0.1:${PORT}"
export OLLAMA_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OLLAMA_KEEP_ALIVE=12h
export OLLAMA_REQUEST_TIMEOUT_SECONDS=900

OLLAMA_LOG="logs/ollama_cal_fb_stored_${ARM}_game${GAME}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
METADATA="${OUT_DIR}/ollama_metadata_job${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"

echo "===== CALIBRATION FEEDBACK, STORED PROMPTS ====="
echo "Job ID: $SLURM_JOB_ID  array task: $SLURM_ARRAY_TASK_ID  arm: $ARM  game: $GAME  host: $(hostname)  date: $(date)"
echo "OLLAMA_BASE_URL=$OLLAMA_BASE_URL RANK_CACHE_DIR=$RANK_CACHE_DIR events per trace: $EVENTS_PER_TRACE"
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
    echo "Job ID: $SLURM_JOB_ID  array task: $SLURM_ARRAY_TASK_ID  arm: $ARM  game: $GAME  host: $(hostname)  date: $(date)"
    echo; echo "===== nvidia-smi ====="; nvidia-smi
    echo; echo "===== ollama --version ====="; ollama --version
    echo; echo "===== ollama list ====="; ollama list
} > "$METADATA"

TRACE_DIR="traces/batch/traces/rq1_${ARM}"
if [ ! -d "$TRACE_DIR" ]; then TRACE_DIR="traces/rq1_${ARM}"; fi
echo "trace dir: $TRACE_DIR"

echo "===== START ====="
python scripts/rq2_replay.py \
  "${TRACE_DIR}/ea_llm_self_adaptive_api_${GAME}_run*_*.json" \
  --events-per-trace "$EVENTS_PER_TRACE" \
  --seed 0 \
  --arms genuine,genuine_resample,record_summary,record_events,record_reversed,reasons,reasons_outcomes \
  --grade-all-proposed \
  --resume \
  --output "$OUT_DIR"

STATUS=$?
echo "===== FINISHED arm=$ARM game=$GAME status=$STATUS date=$(date) ====="
exit "$STATUS"
