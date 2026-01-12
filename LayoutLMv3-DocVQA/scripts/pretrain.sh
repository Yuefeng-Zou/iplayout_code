

#!/bin/bash
eval "$(conda shell.bash hook)"

accelerate launch  --multi_gpu --num_processes=4 pretrain_main.py \
        --out_dir pretrain_output/ \
        --model_folder layoutlmv3-base-roberta-weight-resume \
        --pretrained_model_name microsoft/layoutlmv3-base \
        --dataset_file ./datas/iitcdip_60w_normbbox_True \
        --num_epochs 30 \
        --batch_size 32 \
        --gradient_accumulation_steps 1 \
        --warmup_step 0.048 \
        --learning_rate 0.00003 \
        --max_grad_norm 1.0 \


# accelerate launch  --multi_gpu --num_processes=2 \
#         pretrain_main.py \
#         --out_dir pretrain_output/group/ \
#         --model_folder layoutlmv3-large-docbank-1w-maskposition-group \
#         --pretrained_model_name microsoft/layoutlmv3-large \
#         --dataset_file /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/ClinicalLayoutLM/datas/docbank_normbbox_30w_dit_filter_newgroup \
#         --num_epochs 5 \
#         --batch_size 16 \
#         --gradient_accumulation_steps 1 \
#         --warmup_step 0.048 \
#         --learning_rate 0.00003 \
#         --max_grad_norm 1.0 \
#         --resume_model_path  ./pretrain_output/noposition_ids/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct/last_state_dict.pth

