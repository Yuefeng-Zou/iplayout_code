
eval "$(conda shell.bash hook)"
conda activate /mnt/cncv_zhangbei_nas/xiaoxing/home/miniconda3/envs/donut
cd /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/donut/examples/RE

# python train_joint.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_v1.yaml \
python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_v1_ft.yaml \
    --model LayoutLMv3EXP \
    --exp_version test_1103_v3 \
    --lr_func constant \
    --lr 2e-7 \
    --task RE \
    --inner_position_ids True \
    --warmup_ratio 0.1 \
    --max_epochs 10  \
    --train_batch_sizes 4 \
    --val_batch_sizes 4 \
    --check_val_every_n_epoch 1 \


    # --pretrained_model_name_or_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/donut/examples/RE/result/train_layoutlmv3_large_funsd_v1/head_v4_test
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-ucsf10w-innerword-geo-20k-freeze-newhead-mlm/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-ucsf10w-innerword-geo-20k-freeze-newhead/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/debug_part/last_state_dict.pth