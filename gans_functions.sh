#!/bin/bash

# This script runs the GANS training of  unsupervised wav2vec pipeline

# Wav2Vec Unsupervised Pipeline Runner
# This script runs the entire fairseq wav2vec unsupervised pipeline
# with checkpointing to allow resuming from any step

set -e  # Exit on error
set -o pipefail  # Exit if any command in a pipe fails

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/utils.sh"

#=========================== GANS training and preparation ==============================
train_gans(){
   local step_name="train_gans"
   local validate_every_updates="${GAN_VALIDATE_EVERY_UPDATES:-100}"
   local max_updates="${GAN_MAX_UPDATES:-500}"
   local save_every_updates="${GAN_SAVE_EVERY_UPDATES:-$validate_every_updates}"
   local keep_interval_updates="${GAN_KEEP_INTERVAL_UPDATES:-8}"
   local adversarial_loss="${GAN_ADVERSARIAL_LOSS:-bce}"
   local smoothness_weight="${GAN_SMOOTHNESS_WEIGHT:-0.0}"
   local gradient_penalty="${GAN_GRADIENT_PENALTY:-0.0}"
   local code_penalty="${GAN_CODE_PENALTY:-0.0}"
   local mmi_weight="${GAN_MMI_WEIGHT:-0.0}"
   local generator_lr="${GAN_GENERATOR_LR:-4e-05}"
   local discriminator_lr="${GAN_DISCRIMINATOR_LR:-2e-05}"
   local model_input_dim="${GAN_MODEL_INPUT_DIM:-$AUDIO_FEATURE_DIM}"
   local force_rerun="${GAN_FORCE_RERUN:-0}"
   export FAIRSEQ_ROOT=$FAIRSEQ_ROOT
   # export KALDI_ROOT="$DIR_PATH/pykaldi/tools/kaldi"
   export KENLM_ROOT="$KENLM_ROOT"
   export PYTHONPATH="/$DIR_PATH:$PYTHONPATH"

   if ! [[ "$validate_every_updates" =~ ^[0-9]+$ ]] || [ "$validate_every_updates" -le 0 ]; then
        log "ERROR: GAN_VALIDATE_EVERY_UPDATES must be a positive integer (got: $validate_every_updates)"
        exit 1
   fi
   if ! [[ "$max_updates" =~ ^[0-9]+$ ]] || [ "$max_updates" -le 0 ]; then
        log "ERROR: GAN_MAX_UPDATES must be a positive integer (got: $max_updates)"
        exit 1
   fi
   if ! [[ "$save_every_updates" =~ ^[0-9]+$ ]] || [ "$save_every_updates" -le 0 ]; then
        log "ERROR: GAN_SAVE_EVERY_UPDATES must be a positive integer (got: $save_every_updates)"
        exit 1
   fi
   if ! [[ "$keep_interval_updates" =~ ^[0-9]+$ ]] || [ "$keep_interval_updates" -lt 1 ]; then
        log "ERROR: GAN_KEEP_INTERVAL_UPDATES must be >= 1 (got: $keep_interval_updates)"
        exit 1
   fi
   if [[ "$adversarial_loss" != "bce" && "$adversarial_loss" != "wgan" ]]; then
        log "ERROR: GAN_ADVERSARIAL_LOSS must be 'bce' or 'wgan' (got: $adversarial_loss)"
        exit 1
   fi
   if ! [[ "$model_input_dim" =~ ^[0-9]+$ ]] || [ "$model_input_dim" -le 0 ]; then
        log "ERROR: GAN_MODEL_INPUT_DIM must be a positive integer (got: $model_input_dim)"
        exit 1
   fi
   if [[ "$force_rerun" != "0" && "$force_rerun" != "1" ]]; then
        log "ERROR: GAN_FORCE_RERUN must be 0 or 1 (got: $force_rerun)"
        exit 1
   fi
   if [ ! -d "$TASK_DATA_DIR" ]; then
        log "ERROR: Task data directory not found: $TASK_DATA_DIR"
        log "Run prepare_audio first with AUDIO_FEATURE_DIM=$AUDIO_FEATURE_DIM"
        exit 1
   fi

   if [ "$force_rerun" -eq 1 ] && [ -f "$CHECKPOINT_FILE" ]; then
        sed -i "/^$step_name:IN_PROGRESS$/d;/^$step_name:COMPLETED$/d" "$CHECKPOINT_FILE"
        log "GAN_FORCE_RERUN=1 set: cleared prior checkpoint markers for '$step_name'"
   fi


   if is_completed "$step_name"; then
        log "Skipping gans training  (already completed)"
        return 0
    fi

    log "gans training."
    log "Training will run up to $max_updates updates"
    log "Validation will run every $validate_every_updates updates"
    log "Checkpoint save interval is every $save_every_updates updates"
    log "Keeping up to $keep_interval_updates interval checkpoints"
    log "Adversarial loss mode: $adversarial_loss"
    log "Regularizers (smoothness/code/gp/mmi): $smoothness_weight/$code_penalty/$gradient_penalty/$mmi_weight"
    log "Learning rates (G/D): $generator_lr/$discriminator_lr"
    log "Generator architecture: single non-causal Conv1d (kernel=4, paper-style)"
    log "Task data dir: $TASK_DATA_DIR"
    log "Model input_dim: $model_input_dim"
    log "Force rerun mode: $force_rerun"
    mark_in_progress "$step_name"
   

   PYTHONPATH=$FAIRSEQ_ROOT PREFIX=w2v_unsup_gan_xp fairseq-hydra-train \
    -m --config-dir "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/config/gan" \
    --config-name w2vu \
    common.cpu=true \
    distributed_training.distributed_backend=gloo \
    +optimizer.groups.generator.optimizer.lr=[$generator_lr] \
    +optimizer.groups.discriminator.optimizer.lr=[$discriminator_lr] \
    ~optimizer.groups.generator.optimizer.amsgrad=null \
    ~optimizer.groups.discriminator.optimizer.amsgrad=null \
    task.data="$TASK_DATA_DIR" \
    task.text_data="$TEXT_OUTPUT/phones/" \
    task.kenlm_path="$TEXT_OUTPUT/phones/lm.phones.filtered.04.bin" \
    optimization.max_update="$max_updates" \
    dataset.validate_interval_updates="$validate_every_updates" \
    checkpoint.save_interval_updates="$save_every_updates" \
    checkpoint.keep_interval_updates="$keep_interval_updates" \
    checkpoint.keep_best_checkpoints=1 \
    model.adversarial_loss="$adversarial_loss" \
    model.smoothness_weight="$smoothness_weight" \
    model.gradient_penalty="$gradient_penalty" \
    model.code_penalty="$code_penalty" \
    +model.mmi_weight="$mmi_weight" \
    model.input_dim="$model_input_dim" \
    common.user_dir="$FAIRSEQ_ROOT/examples/wav2vec/unsupervised" \
    2>&1 | tee $RESULTS_DIR/training1.log

    

   if [ $? -eq 0 ]; then
        mark_completed "$step_name"
        log "gans trained successfully"
    else
        log "ERROR: gans training failed"
        exit 1
    fi
}
