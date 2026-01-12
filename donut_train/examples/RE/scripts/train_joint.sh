eval "$(conda shell.bash hook)"
conda activate /mnt/cncv_zhangbei_nas/xiaoxing/home/miniconda3/envs/donut
cd /mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE


python train_joint.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_v1.yaml \
    --model LayoutLMv3 \
    --exp_version joint_train_normal_position\
    --lr_func linear \
    --lr 2e-5 \
    --inner_position_ids False \
    --warmup_ratio 0.025 \
    --max_epochs 300  \
    --train_batch_sizes 8 \
    --val_batch_sizes 8 \
    --check_val_every_n_epoch 1 \
    --use_songbai False \
    # --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-lmv3-e3-fix/last_state_dict.pth


python train_joint.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_v1.yaml \
    --model LayoutLMv3 \
    --exp_version joint_train_inner_position\
    --lr_func linear \
    --lr 2e-5 \
    --inner_position_ids True \
    --warmup_ratio 0.025 \
    --max_epochs 300  \
    --train_batch_sizes 8 \
    --val_batch_sizes 8 \
    --check_val_every_n_epoch 1 \
    --use_songbai True \
    --songbai_path /mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/noposition_ids/model_files/layoutlmv3-large-lmv3-e3-fix/last_state_dict.pth
