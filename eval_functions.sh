#!/bin/bash

# This script runs the entire evaluation of the fairseq wav2vec unsupervised pipeline
# with checkpointing to allow resuming from any step

set -e  # Exit on error
set -o pipefail  # Exit if any command in a pipe fails

# ==================== CONFIGURATION ====================
# Set these variables according to your environment and needs

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/utils.sh"

if [ -z "$1" ]; then
    echo "Usage: $0 <checkpoint_path>" >&2
    exit 1
fi

# Accept absolute checkpoint paths; otherwise resolve relative to DIR_PATH.
if [[ "$1" = /* ]]; then
    MODEL_PATH="$1"
else
    MODEL_PATH="$DIR_PATH/$1"
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "Model file not found: $MODEL_PATH" >&2
    exit 1
fi
if [ ! -d "$TASK_DATA_DIR" ]; then
    echo "Task data directory not found: $TASK_DATA_DIR" >&2
    echo "Run prepare_audio first with AUDIO_FEATURE_DIM=$AUDIO_FEATURE_DIM" >&2
    exit 1
fi



# ==================== HELPER FUNCTIONS ====================

# Create directories if they don't exist
#============================ model evaLuation =======================

transcription_gans_viterbi(){
   local eval_subset="${EVAL_SUBSET:-test}"
   local eval_results_dir="${EVAL_RESULTS_DIR:-$GANS_OUTPUT_PHONES}"

   export HYDRA_FULL_ERROR=1
   export FAIRSEQ_ROOT=$FAIRSEQ_ROOT
   export KENLM_ROOT="$KENLM_ROOT"
   export PYTHONPATH=$FAIRSEQ_ROOT:$PYTHONPATH

mkdir -p "$eval_results_dir"
#    

# evaluating GAN model and writing test outputs under $GANS_OUTPUT_PHONES
python "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/w2vu_generate.py" --config-dir "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/config/generate" \
 --config-name viterbi fairseq.common.user_dir="$FAIRSEQ_ROOT/examples/wav2vec/unsupervised" \
  fairseq.task.data="$TASK_DATA_DIR" \
  fairseq.common_eval.path=$MODEL_PATH \
  fairseq.dataset.gen_subset="$eval_subset" results_path="$eval_results_dir" \
  fairseq.task.text_data="$TEXT_OUTPUT/phones/" \
  fairseq.dataset.batch_size=1 \
  fairseq.dataset.num_workers=0 \
  fairseq.dataset.required_batch_size_multiple=1 \
  fairseq.dataset.gen_subset="$eval_subset"
}

compute_per_from_refs(){
   local eval_subset="${1:-test}"
   local eval_results_dir="${2:-$GANS_OUTPUT_PHONES}"
   local hyp_units="$eval_results_dir/${eval_subset}_units.txt"
   local ref_units="$eval_results_dir/${eval_subset}_ref_units.txt"
   local per_log="$eval_results_dir/per_exact_${eval_subset}.log"
   local per_summary="$eval_results_dir/per_summary_${eval_subset}.txt"

   if [ ! -s "$hyp_units" ]; then
      log "ERROR: Hypothesis units file missing or empty: $hyp_units"
      return 1
   fi

   if [ ! -s "$ref_units" ]; then
      log "Exact PER skipped: reference units missing/empty ($ref_units)"
      return 2
   fi

   log "Computing exact PER from generated unit references..."
   local output
   output=$(python "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/scripts/wer.py" -s "$hyp_units" -r "$ref_units" 2>&1 | tee "$per_log")
   local per_value
   per_value=$(echo "$output" | sed -n 's/.*UER: \([0-9.]\+\)%.*/\1/p' | tail -n 1)

   if [ -z "$per_value" ]; then
      log "ERROR: Failed to parse exact PER from wer.py output"
      return 1
   fi

   {
      echo "PER_MODE=EXACT_REF_UNITS"
      echo "PER=$per_value"
      echo "SUBSET=$eval_subset"
      echo "HYP_UNITS=$hyp_units"
      echo "REF_UNITS=$ref_units"
      echo "LOG=$per_log"
   } > "$per_summary"

   log "Exact PER ($eval_subset): $per_value% (saved to $per_summary)"
   return 0
}

compute_per_from_transcripts(){
   local eval_subset="${1:-test}"
   local eval_results_dir="${2:-$GANS_OUTPUT_PHONES}"
   local lexicon_path="$TEXT_OUTPUT/lexicon.lst"
   local ref_words="$eval_results_dir/${eval_subset}_ref_words.txt"
   local hyp_units="$eval_results_dir/${eval_subset}_units.txt"
   local out_ref_units="$eval_results_dir/${eval_subset}_ref_units_lex.txt"
   local per_log="$eval_results_dir/per_lexicon_${eval_subset}.log"
   local per_summary="$eval_results_dir/per_summary_${eval_subset}.txt"

   if [ ! -f "$SCRIPT_DIR/compute_per_approx.py" ]; then
      log "ERROR: compute_per_approx.py not found at $SCRIPT_DIR/compute_per_approx.py"
      return 1
   fi
   if [ ! -s "$lexicon_path" ]; then
      log "ERROR: Lexicon file missing or empty: $lexicon_path"
      return 1
   fi
   if [ ! -s "$ref_words" ]; then
      log "ERROR: Transcript reference file missing or empty: $ref_words"
      return 1
   fi
   if [ ! -s "$hyp_units" ]; then
      log "ERROR: Hypothesis units file missing or empty: $hyp_units"
      return 1
   fi

   log "Computing transcript-based PER via lexicon mapping..."
   local output
   output=$(python "$SCRIPT_DIR/compute_per_approx.py" \
      --lexicon "$lexicon_path" \
      --ref-words "$ref_words" \
      --hyp-units "$hyp_units" \
      --out-ref-units "$out_ref_units" \
      2>&1 | tee "$per_log")

   local per_value
   per_value=$(echo "$output" | sed -n 's/^PER_APPROX=\([0-9.]\+\)$/\1/p' | tail -n 1)

   if [ -z "$per_value" ]; then
      log "ERROR: Failed to parse transcript-based PER from compute_per_approx.py output"
      return 1
   fi

   {
      echo "PER_MODE=LEXICON_TRANSCRIPT"
      echo "PER=$per_value"
      echo "SUBSET=$eval_subset"
      echo "HYP_UNITS=$hyp_units"
      echo "REF_WORDS=$ref_words"
      echo "LEXICON=$lexicon_path"
      echo "REF_UNITS_LEX=$out_ref_units"
      echo "LOG=$per_log"
   } > "$per_summary"

   log "Transcript-based PER ($eval_subset): $per_value% (saved to $per_summary)"
   return 0
}

run_per_evaluation(){
   local eval_subset="${EVAL_SUBSET:-test}"
   local eval_results_dir="${EVAL_RESULTS_DIR:-$GANS_OUTPUT_PHONES}"
   local ref_units="$eval_results_dir/${eval_subset}_ref_units.txt"
   local ref_words="$eval_results_dir/${eval_subset}_ref_words.txt"

   # Train split is often unpaired in wav2vec-U task setup.
   # If no references are emitted, skip PER gracefully.
   if [ ! -s "$ref_units" ] && [ ! -s "$ref_words" ]; then
      local per_summary="$eval_results_dir/per_summary_${eval_subset}.txt"
      log "No aligned references found for subset '$eval_subset'; skipping PER computation."
      {
         echo "PER_MODE=UNAVAILABLE_NO_REFERENCES"
         echo "SUBSET=$eval_subset"
         echo "PER=N/A"
      } > "$per_summary"
      log "Saved summary to $per_summary"
      return 0
   fi

   if compute_per_from_refs "$eval_subset" "$eval_results_dir"; then
      return 0
   fi

   log "Falling back to transcript-based PER computation for subset '$eval_subset'."
   compute_per_from_transcripts "$eval_subset" "$eval_results_dir"
}

run_eval_pipeline(){
   local eval_results_dir="${EVAL_RESULTS_DIR:-$GANS_OUTPUT_PHONES}"
   if [[ "$eval_results_dir" != /* ]]; then
      eval_results_dir="$PWD/$eval_results_dir"
   fi
   export EVAL_RESULTS_DIR="$eval_results_dir"

   transcription_gans_viterbi
   run_per_evaluation
}
