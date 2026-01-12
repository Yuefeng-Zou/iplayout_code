

eval "$(conda shell.bash hook)"
conda activate /mnt/cncv_zhangbei_nas/xiaoxing/home/miniconda3/envs/donut
cd /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/donut/examples/RE

#  python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_cord_ser.yaml \
#      --exp_version inner_position_ids_with_pretrain_v1 \
#      --lr_func linear \
#      --lr 3e-5 \
#      --task SER \
#      --warmup_ratio 0 \
#      --max_steps 3000 \
#      --check_val_every_n_epoch 1 \
#      --inner_position_ids True \
#      --use_songbai True    \
#      --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-lmv3-e3-fix/last_state_dict.pth

python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_ser.yaml \
    --exp_version layoutlmv3-large-60w-innerword-maskposition-sentence \
