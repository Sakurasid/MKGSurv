#!/bin/bash
export HF_ENDPOINT="https://hf-mirror.com"

# Select the GPU to use
GPU_ID=0
export CUDA_VISIBLE_DEVICES=${GPU_ID}

RUN_ID="tcga_kirc_run013"

# --- Training Hyperparameters ---
BATCH_SIZE=64
ACC_STEP=1
LR=5e-5
NUM_EPOCHS=60

# --- Execution ---
echo "Starting training run: ${RUN_ID} on GPU: ${GPU_ID}"

python /home/Zhengzx/MedAlignFusion/Code/main_traintest_5fold.py \
    --gpu_id ${GPU_ID} \
    --runs_id ${RUN_ID} \
    --model_task "tcga_kirc" \
    --dataset "tcga_kirc" \
    --image_aggregater "panther" \
    --fusion_type "medkgat_fusion" \
    --batch_size ${BATCH_SIZE} \
    --acc_step ${ACC_STEP} \
    --learning_rate ${LR} \
    --num_epochs ${NUM_EPOCHS} \
    --optimizer "AdamW" \
    --weight_decay 1e-4 \
    --scheduler "CosineAnnealingLR"  \
    --modalities "all" \
    --use_medical_knowledge  \
    --knowledge_source "kimi" \
    --num_layers 3 \
    --kl_loss_weight 7
