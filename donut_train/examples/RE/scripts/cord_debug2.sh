
eval "$(conda shell.bash hook)"
conda activate /mnt/cncv_zhangbei_nas/xiaoxing/home/miniconda3/envs/donut
cd /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/donut/examples/RE


python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_cord_ser.yaml \
    --exp_version ptlast_b16_1e_025warm \
    --lr_func linear \
    --lr 1e-5 \
    --task SER \
    --warmup_ratio 0.025 \
    --max_epochs 50 \
    --max_steps -1 \
    --train_batch_sizes 16 \
    --val_batch_sizes 16 \
    --check_val_every_n_epoch 1 \
    --gradient_clip_val 1 \
    --accumulate_grad_batches 1 \
    --inner_position_ids True \
    --use_songbai True \
    --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/geo/model_files/layoutlmv3-large-60w-innerword-maskposition-reconstruct-mlm-mim-debug/last_state_dict.pth

    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-60w-maskposition/last_state_dict.pth
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-innerword-3M-maskposition/last_state_dict.pth