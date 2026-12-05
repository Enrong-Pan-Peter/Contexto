#!/bin/bash
#SBATCH --job-name=cal-fb-live
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-34%10
#SBATCH --output=logs/cal_fb_live_%A_%a.out
#SBATCH --error=logs/cal_fb_live_%A_%a.err

# Calibration feedback, stage 2: fresh searches with CALIBRATION_FEEDBACK set, so
# every self-reporting prompt carries the run's own record of stated chances
# against returned ranks. Everything else matches the published runs (self-report
# on, parent rationale on, frozen-uniform operator weights, top-half survivor
# selection, 5 runs per game, seed 0, 50 generations; Direct-Qwen: 350 guesses).
#
# FEEDBACK_MODE picks the block form (default events; also summary, reversed,
# reasons, reasons_outcomes):   sbatch --export=ALL,FEEDBACK_MODE=reversed run_calibration_feedback_live.sh
#
# One array task = one condition x one game:
#   tasks  0-9  : EA qwen3:14b        (as A1)   games 1303 ... 1384
#   tasks 10-19 : EA gemma4:12b       (as A4)
#   tasks 20-29 : EA ministral-3:14b  (as A5)
#   tasks 30-34 : Direct qwen3:14b    (as A2)   games 1303 1307 1319 1335 1372
# Submit a subset with e.g. `sbatch --array=0-9 run_calibration_feedback_live.sh`.
# Traces land in traces/calibration_feedback/live_<mode>/<arm>/ (raw per-run traces
# and the batch summary). --resume skips runs already in the summary, so a task
# cut by the time limit can be resubmitted.
#
# Rank cache: each task copies its game's cache file from the arm's cache
# (data/rank_cache_<arm>, if present) into data/rank_cache_feedback_live_<arm>,
# so these jobs never write the files the stored-prompt jobs read.

set -euo pipefail

cd /global/home/hpc6237/Contexto

module load python/3.11.5
source /global/home/hpc6237/venvs/contexto/bin/activate

export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="$HOME/ollama_models"

FEEDBACK_MODE="${FEEDBACK_MODE:-events}"
export CALIBRATION_FEEDBACK="$FEEDBACK_MODE"
export SELF_REPORT=1
export SELF_ADAPTIVE_SIGMA_MODE=frozen_uniform
export SELF_ADAPTIVE_SELECTION_MODE=tophalf
export RANK_CACHE_ENABLED=1

EA_GAMES=(1303 1307 1319 1327 1335 1352 1364 1365 1372 1384)
DIRECT_GAMES=(1303 1307 1319 1335 1372)
EA_ARMS=(A1 A4 A5)
EA_MODELS=(qwen3:14b gemma4:12b ministral-3:14b)

if [ "$SLURM_ARRAY_TASK_ID" -lt 30 ]; then
    METHOD=ea_llm_self_adaptive
    ARM=${EA_ARMS[$((SLURM_ARRAY_TASK_ID / 10))]}
    MODEL=${EA_MODELS[$((SLURM_ARRAY_TASK_ID / 10))]}
    GAME=${EA_GAMES[$((SLURM_ARRAY_TASK_ID % 10))]}
    MAX_GENERATIONS=50
    export RATIONALE_INHERITANCE=1
else
    METHOD=llm_only
    ARM=A2
    MODEL=qwen3:14b
    GAME=${DIRECT_GAMES[$((SLURM_ARRAY_TASK_ID - 30))]}
    MAX_GENERATIONS=350
    unset RATIONALE_INHERITANCE
fi

export TRACE_DIR="traces/calibration_feedback/live_${FEEDBACK_MODE}/${ARM}"
export RANK_CACHE_DIR="data/rank_cache_feedback_live_${ARM}"
mkdir -p logs "$TRACE_DIR" "$RANK_CACHE_DIR"
# Seed this game's cache file from the arm's cache (or the shared one) so known words cost no API calls.
for SRC in "data/rank_cache_${ARM}" "data/rank_cache"; do
    if ls "${SRC}"/game_${GAME}_*.json >/dev/null 2>&1; then cp -n "${SRC}"/game_${GAME}_*.json "$RANK_CACHE_DIR"/ || true; break; fi
done

PORT=$((20000 + (SLURM_JOB_ID + SLURM_ARRAY_TASK_ID) % 20000))
export OLLAMA_HOST="127.0.0.1:${PORT}"
export OLLAMA_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OLLAMA_KEEP_ALIVE=12h
export OLLAMA_REQUEST_TIMEOUT_SECONDS=900

OLLAMA_LOG="logs/ollama_cal_fb_live_${FEEDBACK_MODE}_${ARM}_game${GAME}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
METADATA="${TRACE_DIR}/${ARM}_game${GAME}_ollama_metadata_job${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"
OUTPUT="${TRACE_DIR}/${ARM}_${METHOD}_game${GAME}.json"

echo "===== CALIBRATION FEEDBACK, LIVE RUNS ====="
echo "Job ID: $SLURM_JOB_ID  array task: $SLURM_ARRAY_TASK_ID  mode: $FEEDBACK_MODE  arm: $ARM  method: $METHOD  model: $MODEL  game: $GAME  host: $(hostname)  date: $(date)"
echo "OLLAMA_BASE_URL=$OLLAMA_BASE_URL TRACE_DIR=$TRACE_DIR RANK_CACHE_DIR=$RANK_CACHE_DIR"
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
    echo "Job ID: $SLURM_JOB_ID  array task: $SLURM_ARRAY_TASK_ID  mode: $FEEDBACK_MODE  arm: $ARM  method: $METHOD  model: $MODEL  game: $GAME  host: $(hostname)  date: $(date)"
    echo; echo "===== nvidia-smi ====="; nvidia-smi
    echo; echo "===== ollama --version ====="; ollama --version
    echo; echo "===== ollama list ====="; ollama list
} > "$METADATA"

echo "===== START ====="
python -m contexto_solver.experiment \
  --game api \
  --method "$METHOD" \
  --provider ollama \
  --ollama-model "$MODEL" \
  --game-numbers "$GAME" \
  --runs-per-target 5 \
  --random-seed 0 \
  --max-generations "$MAX_GENERATIONS" \
  --resume \
  --output "$OUTPUT"

STATUS=$?
echo "===== FINISHED mode=$FEEDBACK_MODE arm=$ARM game=$GAME status=$STATUS date=$(date) ====="
exit "$STATUS"
