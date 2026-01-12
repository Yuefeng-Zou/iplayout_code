eval "$(conda shell.bash hook)"
conda activate /mnt/cncv_zhangbei_nas/xiaoxing/home/miniconda3/envs/donut
cd /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/donut/examples/RE

# LayoutLMv3EXP
python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_sibr_re.yaml \
     --model LayoutLMv3EXP \
    --pretrained_model_name_or_path /mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-large \
    --exp_version layoutlmv3exp_pt2_cosine \
    --lr_func cosine \
    --lr 2e-5 \
    --task RE \
    --inner_position_ids True \
    --warmup_ratio 0.1 \
    --max_epochs 200  \
    --train_batch_sizes 8 \
    --val_batch_sizes 8 \
    --check_val_every_n_epoch 1 \
    --use_songbai_2dbias False \
    --use_songbai True \
    --has_relative_attention_bias True \
    --seed 23 \
    --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct-mlm-mim-debug/last_state_dict.pth

#     --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct/last_state_dict.pth