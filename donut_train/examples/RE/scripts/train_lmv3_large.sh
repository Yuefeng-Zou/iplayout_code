
eval "$(conda shell.bash hook)"
conda activate /mnt/cncv_zhangbei_nas/xiaoxing/home/miniconda3/envs/donut
cd /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/donut/examples/RE

# python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_ser.yaml \
#     --exp_version inner_position_with_pretrain \
#     --lr_func linear \
#     --lr 1e-5 \
#     --task SER \
#     --inner_position_ids True \
#     --warmup_ratio 0.1 \
#     --max_epochs 300  \
#     --train_batch_sizes 16 \
#     --val_batch_sizes 16 \
#     --check_val_every_n_epoch 1 \
#     --use_songbai True \
#     --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-lmv3-e3-fix/last_state_dict.pth

# python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_songbai.yaml \
#     --exp_version layoutlmv3-large-innerword-90w \

# python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_songbai_v2.yaml --exp_version layoutlmv3-large-cdip-noimg-innerword-maskposition-b8-linear
# python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_songbai.yaml --exp_version layoutlmv3-large-60w-innerword-maskposition-reconstruct-again


# LayoutLMv3EXP
# python train_joint.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_v1.yaml \
python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_v1.yaml \
    --model LayoutLMv3EXP \
    --pretrained_model_name_or_path /mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-large \
    --exp_version head_v5_sortbox \
    --lr_func constant \
    --lr 2e-5 \
    --task RE \
    --inner_position_ids True \
    --warmup_ratio 0.1 \
    --max_epochs 300  \
    --train_batch_sizes 4 \
    --val_batch_sizes 4 \
    --check_val_every_n_epoch 1 \
    --use_songbai_2dbias False \
    --use_songbai True \
    --has_relative_attention_bias True \
    --seed 23 \
    --random_aug False \
    --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct-mlm-mim-debug/last_state_dict.pth

    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/group/model_files/layoutlmv3-large-docbank-1w-maskposition-group/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct-mlm-mim-debug/last_state_dict.pth
    # /mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE/result/train_layoutlmv3_large_sibr/head_v3
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noimage/resume/model_files/layoutlmv3-large-cdip-innerword-maskposition-affine/last_state_dict.pth

    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-ucsf10w-innerword-geo-20k-mlm-freeze/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-ucsf10w-innerword-geo-20k-freeze-newhead-mlm/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-ucsf10w-innerword-geo-20k-freeze-newhead/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/debug_part/last_state_dict.pth