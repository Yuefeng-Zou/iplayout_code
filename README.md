

## 代码释义

1. **预训练**(`LayoutLMv3-DocVQA/`)
    - `LayoutLMv3-DocVQA/README.md`: 预训练说明
    - `/LayoutLMv3-DocVQA/result/layoutlmv3-large-60w-innerword-maskposition-reconstruct-mlm-mim-debug`: 预训练产出模型
2. **RE任务微调**(`donut_train/`)
    - `donut_train/examples/RE/README.md`： 下游任务说明
    - `donut_train/examples/RE/result/test_1103_v3_89.79`: 下游RE任务产出模型
3. **funsd数据集**(`funsd/`)

## 备注

预训练需要下载iit数据集，费时费力，不建议重新预训练；优先跑通funsd的评估和训练

