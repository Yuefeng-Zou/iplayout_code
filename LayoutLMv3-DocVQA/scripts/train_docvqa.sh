


#!/bin/bash
eval "$(conda shell.bash hook)"

accelerate launch  --multi_gpu --num_processes=2 docvqa_main.py \
        --out_dir ./output/mypretrain_v2/ \
        --model_folder large-extractive-e50-noimg-innerword-maskposition \
        --pretrained_model_name microsoft/layoutlmv3-large \
        --decoder facebook/bart-base \
        --dataset_file data/docvqa_cached_extractive_all_lowercase_True_msr_True_extraction_v3_enumeration \
        --num_epochs 50 \
        --batch_size 16 \
        --gradient_accumulation_steps 1 \
        --warmup_step 0.048 \
        --learning_rate 0.00002 \
        --use_msr \
        --pretrain_model_path ./pretrain_output/last_state_dict.pth \
        --max_grad_norm 1.0 
        # --use_generation=1 \

        