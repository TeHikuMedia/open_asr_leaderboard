#!/bin/bash

export PYTHONPATH="..":$PYTHONPATH

BASE="/home/jovyan/fastconformer-tdt/models"

MODEL_DIRS=(
    "${BASE}/parakeet-tdt_ctc-110m_finetune_vocab_change_1024_no_freeze_v2"
    "${BASE}/parakeet-tdt_ctc-110m_finetune_vocab_change_1024_freeze_warmup_v2"
    "${BASE}/parakeet-tdt_ctc-110m_finetune_vocab_change_1024_gradual_unfreeze_v2"
    "${BASE}/parakeet-tdt_ctc-110m_finetune_vocab_change_1617_no_freeze_v2"
    "${BASE}/parakeet-tdt_ctc-110m_finetune_vocab_change_1617_freeze_warmup_v2"
    "${BASE}/parakeet-tdt_ctc-110m_finetune_vocab_change_1617_gradual_unfreeze_v2"
    "${BASE}/parakeet-tdt_ctc-110m_extended_vocab_random_init_no_freeze_v2"
    "${BASE}/parakeet-tdt_ctc-110m_extended_vocab_random_init_freeze_warmup_v2"
    "${BASE}/parakeet-tdt_ctc-110m_extended_vocab_random_init_gradual_unfreeze_v2"
    "${BASE}/parakeet-tdt_ctc-110m_extended_vocab_sim_init_no_freeze_v2"
    "${BASE}/parakeet-tdt_ctc-110m_extended_vocab_sim_init_freeze_warmup_v2"
    "${BASE}/parakeet-tdt_ctc-110m_extended_vocab_sim_init_gradual_unfreeze_v2"
)

DATASETS=("earnings22")
BATCH_SIZE=16
DEVICE_ID=0

# =============================================================================
# EVALUATE BASELINE
# =============================================================================
echo "================================================================"
echo "Evaluating baseline: nvidia/parakeet-tdt_ctc-110m"
echo "================================================================"

for dataset_spec in "${DATASETS[@]}"; do
    IFS=':' read -r dataset split <<< "${dataset_spec}"
    split=${split:-test}
    
    python run_eval.py \
        --model_id="nvidia/parakeet-tdt_ctc-110m" \
        --dataset_path="hf-audio/esb-datasets-test-only-sorted" \
        --dataset="${dataset}" \
        --split="${split}" \
        --device=${DEVICE_ID} \
        --batch_size=${BATCH_SIZE} \
        --max_eval_samples=-1
done

# Score baseline results
RUNDIR=`pwd` && \
cd ../normalizer && \
python -c "import eval_utils; eval_utils.score_results('${RUNDIR}/results', 'nvidia/parakeet-tdt_ctc-110m')" && \
cd $RUNDIR

echo ""

# =============================================================================
# EVALUATE CHECKPOINTS
# =============================================================================
num_models=${#MODEL_DIRS[@]}

for (( i=0; i<${num_models}; i++ )); do
    MODEL_DIR=${MODEL_DIRS[$i]}
    CHECKPOINT_DIR="${MODEL_DIR}/checkpoints"
    
    if [ ! -d "${CHECKPOINT_DIR}" ]; then
        echo "WARNING: Directory not found: ${CHECKPOINT_DIR}"
        continue
    fi
    
    # Find the .nemo file (base model for this fine-tuned variant)
    NEMO_FILE=$(ls ${CHECKPOINT_DIR}/*.nemo 2>/dev/null | head -1)
    
    if [ -z "${NEMO_FILE}" ]; then
        echo "WARNING: No .nemo file in ${CHECKPOINT_DIR}"
        continue
    fi
    
    echo ""
    echo "================================================================"
    echo "Model $((i+1))/${num_models}: $(basename ${MODEL_DIR})"
    echo "================================================================"
    
    # Find all checkpoint files (excluding -last.ckpt)
    CKPT_FILES=$(ls ${CHECKPOINT_DIR}/*.ckpt 2>/dev/null | grep -v "\-last\.ckpt$" | sort -V)
    
    if [ -z "${CKPT_FILES}" ]; then
        echo "WARNING: No .ckpt files in ${CHECKPOINT_DIR}"
        continue
    fi
    
    CKPT_COUNT=$(echo "${CKPT_FILES}" | wc -l)
    echo "Found ${CKPT_COUNT} checkpoints"
    echo "Base model: $(basename ${NEMO_FILE})"
    echo ""
    
    CKPT_NUM=0
    for CKPT_FILE in ${CKPT_FILES}; do
        CKPT_NUM=$((CKPT_NUM + 1))
        
        echo "Checkpoint ${CKPT_NUM}/${CKPT_COUNT}: $(basename ${CKPT_FILE})"
        
        for dataset_spec in "${DATASETS[@]}"; do
            IFS=':' read -r dataset split <<< "${dataset_spec}"
            split=${split:-test}
            
            # Use the SAME script, just add --ckpt_file
            python run_eval.py \
                --model_id="${NEMO_FILE}" \
                --ckpt_file="${CKPT_FILE}" \
                --dataset_path="hf-audio/esb-datasets-test-only-sorted" \
                --dataset="${dataset}" \
                --split="${split}" \
                --device=${DEVICE_ID} \
                --batch_size=${BATCH_SIZE} \
                --max_eval_samples=-1
        done
        
        # Score results for this checkpoint
        CKPT_BASENAME=$(basename "${CKPT_FILE}" .ckpt)
        MODEL_DIR_NAME=$(basename "${MODEL_DIR}")
        MODEL_ID_FOR_SCORING="${MODEL_DIR_NAME}--${CKPT_BASENAME}"
        
        RUNDIR=`pwd` && \
        cd ../normalizer && \
        python -c "import eval_utils; eval_utils.score_results('${RUNDIR}/results', '${MODEL_ID_FOR_SCORING}')" && \
        cd $RUNDIR
        
        echo ""
    done
done

echo "================================================================"
echo "All evaluations complete!"
echo "Results in: $(pwd)/results"
echo "================================================================"