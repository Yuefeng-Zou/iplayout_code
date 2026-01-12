
eval "$(conda shell.bash hook)"
conda activate /mnt/cncv_zhangbei_nas/xiaoxing/home/miniconda3/envs/donut
cd /mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE
# python train.py --config config/train_layoutlmv3/train_layoutlmv3_base_funsd_dev.yaml \
#     --exp_version new_pretrain_constant \
#     --lr_func constant \
#     --task RE \
#     --inner_position_ids False \
#     --use_songbai True \
#     --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/shuffle_words/model_files/layoutlmv3-base-lmv3-e3/last_state_dict.pth

# layoutlmv3 exp re
python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_exp.yaml \
    --model LayoutLMv3EXP \
    --exp_version mask_inner_position_ids_exp_decoder_v2 \
    --lr_func constant \
    --lr 2e-5 \
    --task RE \
    --inner_position_ids True \
    --warmup_ratio 0.1 \
    --max_epochs 300  \
    --train_batch_sizes 8 \
    --val_batch_sizes 8 \
    --check_val_every_n_epoch 1 \
    --use_songbai True \
    --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-innerword-3M-maskposition/last_state_dict.pth

python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_dev.yaml \
    --model LayoutLMv3 \
    --exp_version mask_inner_position_with_pretrain \
    --lr_func constant \
    --lr 2e-5 \
    --task RE \
    --inner_position_ids True \
    --warmup_ratio 0.1 \
    --max_epochs 300  \
    --train_batch_sizes 8 \
    --val_batch_sizes 8 \
    --check_val_every_n_epoch 1 \
    --use_songbai True \
    --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-innerword-3M-maskposition/last_state_dict.pth