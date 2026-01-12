

## 代码修改

1. 下载huggingfavce`microsoft/layoutlmv3-base`权重
2. 修改`./examples/RE/dataset/funsd_all_entities_v2.py`中`FUNSD_ROOT`和`LAYOUTLM_BASE`


## 评估

```sh
cd ./examples/RE/
CUDA_VISIBLE_DEVICES=0 python pl_test.py 
```


## 训练

```sh
cd ./examples/RE/
python train.py --config config/train_layoutlmv3/train_layoutlmv3_large_funsd_v1.yaml \
    --model LayoutLMv3EXP \
    --pretrained_model_name_or_path /mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-large \
    --exp_version debug \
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
    --songbai_path ./cvpr2024_iplayout_code/LayoutLMv3-DocVQA/result/layoutlmv3-large-60w-innerword-maskposition-reconstruct-mlm-mim-debug/last_state_dict.pth
```

