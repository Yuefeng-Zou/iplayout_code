"""
Donut
Copyright (c) 2022-present NAVER Corp.
MIT License
"""
import sys
sys.path.insert(0, '../../')
import argparse
import datetime
import json
import os
import random
from io import BytesIO
from os.path import basename
from pathlib import Path
import sklearn
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers.tensorboard import TensorBoardLogger
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins import CheckpointIO
from pytorch_lightning.utilities import rank_zero_only
from sconf import Config
import sys
from donut import KeyValueExtractionDataset, TokenClassDataset
from lightning_module import DonutDataPLModule, REModelPLModule, SERModelPLModule
# ref: https://docs.aws.amazon.com/zh_cn/sagemaker/latest/dg/data-parallel-modify-sdp-pt-lightning.html
from pytorch_lightning.plugins.environments.lightning_environment import LightningEnvironment
env = LightningEnvironment()
if "WORLD_SIZE" in os.environ:
    env.world_size = lambda: int(os.environ["WORLD_SIZE"])
if "RANK" in os.environ:
    env.node_rank = lambda: int(os.environ["RANK"])

@rank_zero_only
def save_config_file(config, path):
    os.makedirs(path, exist_ok=True)
    save_path = Path(path) / "config.yaml"
    print(config.dumps())
    with open(save_path, "w") as f:
        f.write(config.dumps(modified_color=None, quote_str=True))
        print(f"Config is saved at {save_path}")


def train(config):
    pl.utilities.seed.seed_everything(config.get("seed", 42), workers=True)
    
    if not isinstance(config.dataset_name_or_paths, list):
        config.dataset_name_or_paths = [config.dataset_name_or_paths]
    if not isinstance(config.train_batch_sizes, list):
        config.train_batch_sizes = [config.train_batch_sizes]
    if not isinstance(config.val_batch_sizes, list):
        config.val_batch_sizes = [config.val_batch_sizes]

    if config.get('task', 'RE') == 'RE':
        model_module = REModelPLModule(config)
        task_dataset = KeyValueExtractionDataset
    elif config.get('task', 'RE') == 'SER':
        model_module = SERModelPLModule(config)
        task_dataset = TokenClassDataset
    data_module = DonutDataPLModule(config)
        
    # add datasets to data_module
    max_num_training_samples = 0
    datasets = {"train": [], "validation": []}
    
    for i, dataset_name_or_path in enumerate(config.dataset_name_or_paths):
        for split in ["train", "validation"]:   
            datasets[split].append(
                task_dataset(
                    dataset_name_or_path=dataset_name_or_path,
                    # split=f'{split}',
                    split=split.replace('validation', 'test') if 'cord' in dataset_name_or_path else split,
                    config=config
                )
            )
        
        max_num_training_samples = max([len(x) for x in datasets['train']])
    
    data_module.train_datasets = datasets["train"]
    data_module.val_datasets = datasets["validation"]
    # import pdb;pdb.set_trace()
    model_module.num_training_samples_per_epoch = max_num_training_samples
    print(f"set num_training_samples_per_epoch: {max_num_training_samples}")

    # callbacks
    logger = TensorBoardLogger(
        save_dir=config.result_path,
        name=config.exp_name,
        version=config.exp_version,
        default_hp_metric=False,
    )
    csv_logger = CSVLogger(
        save_dir=config.result_path,
        name=config.exp_name,
        version=config.exp_version
    )

    lr_callback = LearningRateMonitor(logging_interval="step")

    checkpoint_callback = ModelCheckpoint(
        monitor="val_metric",
        dirpath=Path(config.result_path) / config.exp_name / config.exp_version,
        filename='{epoch}-{val_metric:.4f}',
        save_top_k=1,
        mode="max",
        verbose=True,
    )
    
    # trainer
    trainer = pl.Trainer(
        resume_from_checkpoint=config.get("resume_from_checkpoint_path", None),
        num_nodes=config.get("num_nodes", 1),
        gpus=torch.cuda.device_count(),
        strategy="ddp",
        accelerator="gpu",
        plugins=[env],
        max_epochs=config.max_epochs,
        max_steps=config.max_steps,
        val_check_interval=config.val_check_interval,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        gradient_clip_val=config.gradient_clip_val,
        accumulate_grad_batches=config.accumulate_grad_batches,
        precision=16,
        num_sanity_val_steps=0,
        logger=[logger, csv_logger],
        log_every_n_steps=10,
        callbacks=[lr_callback, checkpoint_callback],
    )
    print(f"env.word_size: {env.world_size()}, env.node_rank: {env.node_rank()}, env.global_rank: {env.global_rank()}, env.local_rank: {env.local_rank()}")
    trainer.fit(model_module, data_module) 

    # 输出最佳的 metric 值和对应的 epoch
    best_metric_value = checkpoint_callback.best_model_score
    best_epoch = os.path.basename(checkpoint_callback.best_model_path)
    print(f"Best metric value: {best_metric_value} at: {best_epoch}")  


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, default='config/train_layoutlmv3_base_selftrain.yaml')
    parser.add_argument("-e", "--exp_version", type=str, default='funsd_5e5_300epoch_type1', required=False)
    args, left_argv = parser.parse_known_args()
    config = Config(args.config)
    config.argv_update(left_argv)

    config.exp_name = basename(args.config).split(".")[0]
    config.exp_version = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") if not args.exp_version else args.exp_version

    save_config_file(config, Path(config.result_path) / config.exp_name / config.exp_version)
    train(config)
 