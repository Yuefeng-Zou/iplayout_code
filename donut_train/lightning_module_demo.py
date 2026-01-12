"""
Donut
Copyright (c) 2022-present NAVER Corp.
MIT License
"""
import math
import random
import re
import time
from pathlib import Path

import evaluate
import numpy as np
import pytorch_lightning as pl
import torch
from datasets import load_dataset, load_from_disk
from kornia import image_to_tensor, tensor_to_image
from kornia.augmentation import (ColorJitter, RandomChannelShuffle,
                                 RandomHorizontalFlip, RandomRotation,
                                 RandomThinPlateSpline)
from nltk import edit_distance
from pytorch_lightning.utilities import rank_zero_only
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import LayoutLMv3Config
from transformers import AutoTokenizer, LayoutLMForTokenClassification, LayoutLMConfig, LayoutLMv3Model
from donut import (DonutConfig, DonutModel, DonutModelv2, ErnieLayoutConfig,
                   ErnieLayoutForSequenceClassification,
                   ErnieLayoutEXPForTokenSequenceClassification,
                   ErnieLayoutForTokenSequenceClassification, LayoutLMv3ForKV,
                   LayoutLMv3ForSequenceClassification,
                   LayoutLMv3ForTokenSequenceClassification,
                   LayoutLMv3EXPForTokenSequenceClassification,
                   LayoutLMv3MultiHeadConfig,
                   VLDocForTokenSequenceClassification,
                   GeoVLDocModel,
                   LayoutRobertaConfig)

class DataAugmentation(nn.Module):
    """Module to perform data augmentation using Kornia on torch tensors."""

    def __init__(self, apply_color_jitter: bool = False) -> None:
        super().__init__()
        self._apply_color_jitter = apply_color_jitter

        self.transforms = nn.Sequential(
            RandomHorizontalFlip(p=0.75),
            RandomChannelShuffle(p=0.75),
            RandomRotation(degrees=10.0, p=0.75),
            RandomThinPlateSpline(p=0.75),

        )

        self.jitter = ColorJitter(0.5, 0.5, 0.5, 0.5)

    @torch.no_grad()  # disable gradients for effiency
    def forward(self, x: Tensor) -> Tensor:
        x_out = self.transforms(x)  # BxCxHxW
        if self._apply_color_jitter:
            x_out = self.jitter(x_out)
        return x_out


class DonutModelPLModulev2(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if self.config.get("pretrained_model_name_or_path", False):
            self.model = DonutModelv2.from_pretrained(
                self.config.pretrained_model_name_or_path,
                input_size=self.config.get("input_size", [224, 224]),
                max_length=self.config.max_length,
                align_long_axis=self.config.align_long_axis,
                ignore_mismatched_sizes=True,
            )
        else:
            self.model = DonutModelv2(
                config=DonutConfig(
                    max_length=self.config.max_length,
                    align_long_axis=self.config.align_long_axis,
                    # with DonutConfig, the architecture customization is available, e.g.,
                    # encoder_layer=[2,2,14,2], decoder_layer=4, ...
                )
            )
        # 冻结encoder参数
        # for name, param in self.model.layoutlmv3.named_parameters():
        #     param.requires_grad = False

    def training_step(self, batch, batch_idx):
        input_ids, attention_mask, bbox, pixel_values, decoder_input_ids, decoder_labels = list(
        ), list(), list(), list(), list(), list()
        for batch_data in batch:
            input_ids.append(batch_data[0])
            attention_mask.append(batch_data[1])
            bbox.append(batch_data[2])
            pixel_values.append(batch_data[3])
            decoder_input_ids.append(batch_data[4][:, :-1])
            decoder_labels.append(batch_data[5][:, 1:])
        input_ids = torch.cat(input_ids)
        attention_mask = torch.cat(attention_mask)
        bbox = torch.cat(bbox)
        pixel_values = torch.cat(pixel_values)
        decoder_input_ids = torch.cat(decoder_input_ids)
        decoder_labels = torch.cat(decoder_labels)
        loss = self.model(input_ids, attention_mask, bbox,
                          pixel_values, decoder_input_ids, decoder_labels)[0]
        self.log_dict({"train_loss": loss}, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataset_idx=0):
        input_ids, attention_mask, bbox, pixel_values, decoder_input_ids, prompt_end_idxs, answers = batch
        decoder_prompts = pad_sequence(
            [input_id[: end_idx + 1]
                for input_id, end_idx in zip(decoder_input_ids, prompt_end_idxs)],
            batch_first=True,
        )

        preds = self.model.inference(
            encoding={'input_ids': input_ids, 'attention_mask': attention_mask,
                      'bbox': bbox, 'pixel_values': pixel_values},
            prompt_tensors=decoder_prompts,
            return_json=False,
            return_attentions=False,
        )["predictions"]

        scores = list()
        for pred, answer in zip(preds, answers):
            # 准确率指标
            # print("==========using accurary metric===========")
            # pred_json = self.model.token2json(pred)
            # answer_json = self.model.token2json(answer)
            # score = compare_pred_gt(pred_json, answer_json)
            # scores.append(score)
            # 编辑距离指标
            pred = re.sub(r"(?:(?<=>) | (?=</s_))", "", pred)
            answer = re.sub(r"<.*?>", "", answer, count=1)
            answer = answer.replace(self.model.decoder.tokenizer.eos_token, "")
            scores.append(edit_distance(pred, answer) /
                          max(len(pred), len(answer)))

            if self.config.get("verbose", False) and len(scores) == 1:
                self.print(f"Prediction: {pred}")
                self.print(f"    Answer: {answer}")
                self.print(f" Normed ED: {scores[0]}")

        return scores

    def validation_epoch_end(self, validation_step_outputs):
        num_of_loaders = len(self.config.dataset_name_or_paths)
        if num_of_loaders == 1:
            validation_step_outputs = [validation_step_outputs]
        assert len(validation_step_outputs) == num_of_loaders
        cnt = [0] * num_of_loaders
        total_metric = [0] * num_of_loaders
        val_metric = [0] * num_of_loaders
        for i, results in enumerate(validation_step_outputs):
            for scores in results:
                cnt[i] += len(scores)
                total_metric[i] += np.sum(scores)
            val_metric[i] = total_metric[i] / cnt[i]
            val_metric_name = f"val_metric_{i}th_dataset"
            self.log_dict({val_metric_name: val_metric[i]}, sync_dist=True)
        self.log_dict({"val_metric": np.sum(total_metric) /
                      np.sum(cnt)}, sync_dist=True)
        # self.log_dict({"val_tmp": 0 - self.current_epoch}, sync_dist=True)
        # self.log_dict(cal_cord(), sync_dist=True)

    def configure_optimizers(self):

        max_iter = None

        if int(self.config.get("max_epochs", -1)) > 0:
            # assert len(self.config.train_batch_sizes) == 1, "Set max_epochs only if the number of datasets is 1"
            max_iter = (self.config.max_epochs * self.config.num_training_samples_per_epoch) / (
                self.config.train_batch_sizes[0] *
                torch.cuda.device_count() * self.config.get("num_nodes", 1)
            )

        if int(self.config.get("max_steps", -1)) > 0:
            max_iter = min(
                self.config.max_steps, max_iter) if max_iter is not None else self.config.max_steps

        assert max_iter is not None
        # optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.parameters()), lr=self.config.lr)
        # optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr, weight_decay=1e-2)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr)
        # optimizer = torch.optim.AdamW(self.parameters(), lr=self.config.lr)

        scheduler = {
            "scheduler": self.cosine_scheduler(optimizer, max_iter, self.config.warmup_steps),
            "name": "learning_rate",
            "interval": "step",
        }
        return [optimizer], [scheduler]

    @staticmethod
    def cosine_scheduler(optimizer, training_steps, warmup_steps):
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = current_step - warmup_steps
            progress /= max(1, training_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, lr_lambda)

    def get_progress_bar_dict(self):
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        items["exp_name"] = f"{self.config.get('exp_name', '')}"
        items["exp_version"] = f"{self.config.get('exp_version', '')}"
        return items

    @rank_zero_only
    def on_save_checkpoint(self, checkpoint):
        save_path = Path(self.config.result_path) / \
            self.config.exp_name / self.config.exp_version
        self.model.save_pretrained(save_path)
        self.model.decoder.tokenizer.save_pretrained(save_path)


class DonutModelPLModule(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

        if self.config.get("pretrained_model_name_or_path", False):
            self.model = DonutModel.from_pretrained(
                self.config.pretrained_model_name_or_path,
                input_size=self.config.input_size,
                max_length=self.config.max_length,
                align_long_axis=self.config.align_long_axis,
                ignore_mismatched_sizes=True,
            )
        else:
            self.model = DonutModel(
                config=DonutConfig(
                    input_size=self.config.input_size,
                    max_length=self.config.max_length,
                    align_long_axis=self.config.align_long_axis,
                    # with DonutConfig, the architecture customization is available, e.g.,
                    # encoder_layer=[2,2,14,2], decoder_layer=4, ...
                )
            )

    def training_step(self, batch, batch_idx):
        image_tensors, decoder_input_ids, decoder_labels = list(), list(), list()
        for batch_data in batch:
            image_tensors.append(batch_data[0])
            decoder_input_ids.append(batch_data[1][:, :-1])
            decoder_labels.append(batch_data[2][:, 1:])
        image_tensors = torch.cat(image_tensors)
        decoder_input_ids = torch.cat(decoder_input_ids)
        decoder_labels = torch.cat(decoder_labels)
        loss = self.model(image_tensors, decoder_input_ids, decoder_labels)[0]
        self.log_dict({"train_loss": loss}, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataset_idx=0):
        image_tensors, decoder_input_ids, prompt_end_idxs, answers = batch
        decoder_prompts = pad_sequence(
            [input_id[: end_idx + 1]
                for input_id, end_idx in zip(decoder_input_ids, prompt_end_idxs)],
            batch_first=True,
        )

        preds = self.model.inference(
            image_tensors=image_tensors,
            prompt_tensors=decoder_prompts,
            return_json=False,
            return_attentions=False,
        )["predictions"]

        scores = list()
        for pred, answer in zip(preds, answers):
            # 准确率指标
            pred_json = self.model.token2json(pred)
            answer_json = self.model.token2json(answer)
            score = compare_pred_gt(pred_json, answer_json)
            scores.append(score)
            # 编辑距离指标
            # pred = re.sub(r"(?:(?<=>) | (?=</s_))", "", pred)
            # answer = re.sub(r"<.*?>", "", answer, count=1)
            # answer = answer.replace(self.model.decoder.tokenizer.eos_token, "")
            # scores.append(edit_distance(pred, answer) / max(len(pred), len(answer)))

            if self.config.get("verbose", False) and len(scores) == 1:
                self.print(f"Prediction: {pred}")
                self.print(f"    Answer: {answer}")
                self.print(f" Normed ED: {scores[0]}")

        return scores

    def validation_epoch_end(self, validation_step_outputs):
        num_of_loaders = len(self.config.dataset_name_or_paths)
        if num_of_loaders == 1:
            validation_step_outputs = [validation_step_outputs]
        assert len(validation_step_outputs) == num_of_loaders
        cnt = [0] * num_of_loaders
        total_metric = [0] * num_of_loaders
        val_metric = [0] * num_of_loaders
        for i, results in enumerate(validation_step_outputs):
            for scores in results:
                cnt[i] += len(scores)
                total_metric[i] += np.sum(scores)
            val_metric[i] = total_metric[i] / cnt[i]
            val_metric_name = f"val_metric_{i}th_dataset"
            self.log_dict({val_metric_name: val_metric[i]}, sync_dist=True)
        self.log_dict({"val_metric": np.sum(total_metric) /
                      np.sum(cnt)}, sync_dist=True)

    def configure_optimizers(self):

        max_iter = None

        if int(self.config.get("max_epochs", -1)) > 0:
            # assert len(self.config.train_batch_sizes) == 1, "Set max_epochs only if the number of datasets is 1"
            max_iter = (self.config.max_epochs * self.config.num_training_samples_per_epoch) / (
                self.config.train_batch_sizes[0] *
                torch.cuda.device_count() * self.config.get("num_nodes", 1)
            )

        if int(self.config.get("max_steps", -1)) > 0:
            max_iter = min(
                self.config.max_steps, max_iter) if max_iter is not None else self.config.max_steps

        assert max_iter is not None
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr)
        scheduler = {
            "scheduler": self.cosine_scheduler(optimizer, max_iter, self.config.warmup_steps),
            "name": "learning_rate",
            "interval": "step",
        }
        return [optimizer], [scheduler]

    @staticmethod
    def cosine_scheduler(optimizer, training_steps, warmup_steps):
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = current_step - warmup_steps
            progress /= max(1, training_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, lr_lambda)

    def get_progress_bar_dict(self):
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        items["exp_name"] = f"{self.config.get('exp_name', '')}"
        items["exp_version"] = f"{self.config.get('exp_version', '')}"
        return items

    @rank_zero_only
    def on_save_checkpoint(self, checkpoint):
        save_path = Path(self.config.result_path) / \
            self.config.exp_name / self.config.exp_version
        self.model.save_pretrained(save_path)
        self.model.decoder.tokenizer.save_pretrained(save_path)


class DonutDataPLModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.train_batch_sizes = self.config.train_batch_sizes
        self.val_batch_sizes = self.config.val_batch_sizes
        self.train_datasets = []
        self.val_datasets = []
        self.g = torch.Generator()
        self.g.manual_seed(self.config.seed)

    def train_dataloader(self):
        loaders = list()
        for train_dataset, batch_size in zip(self.train_datasets, self.train_batch_sizes):
            loaders.append(
                DataLoader(
                    train_dataset,
                    batch_size=batch_size,
                    num_workers=self.config.num_workers,
                    pin_memory=True,
                    worker_init_fn=self.seed_worker,
                    generator=self.g,
                    shuffle=True,
                )
            )
        return loaders

    def val_dataloader(self):
        loaders = list()
        for val_dataset, batch_size in zip(self.val_datasets, self.val_batch_sizes):
            loaders.append(
                DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                    num_workers=self.config.num_workers,
                    pin_memory=True,
                    shuffle=False,
                )
            )
        return loaders

    @staticmethod
    def seed_worker(wordker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)


class KVModelPLModule(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if self.config.get("pretrained_model_name_or_path", False):
            self.model = LayoutLMv3ForKV.from_pretrained(
                self.config.pretrained_model_name_or_path, num_labels=self.config.num_labels, ignore_mismatched_sizes=True)
        else:
            self.model = LayoutLMv3ForKV(LayoutLMv3Config())
        
        self.id2labels = []
        for dataset_path in self.config.dataset_name_or_paths:
            dataset = load_dataset(
                dataset_path, split="test", cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
            labels = dataset.features["ner_tags"].feature.names
            id2label = {v: k for v, k in enumerate(labels)}
            self.id2labels.append(id2label)

    def training_step(self, batch, batch_idx):
        input_ids, attention_mask, bbox, pixel_values, labels = list(
        ), list(), list(), list(), list()
        for batch_data in batch:
            input_ids.append(batch_data[0])
            attention_mask.append(batch_data[1])
            bbox.append(batch_data[2])
            pixel_values.append(batch_data[3])
            labels.append(batch_data[4])

        input_ids = torch.cat(input_ids)
        attention_mask = torch.cat(attention_mask)
        bbox = torch.cat(bbox)
        pixel_values = torch.cat(pixel_values)
        labels = torch.cat(labels)

        loss = self.model(input_ids=input_ids, bbox=bbox, attention_mask=attention_mask,
                          pixel_values=pixel_values, labels=labels)[0]
        self.log_dict({"train_loss": loss}, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataset_idx=0):
        input_ids, attention_mask, bbox, pixel_values, labels = batch
        id2label = self.id2labels[dataset_idx]
        # if 'funsd' in self.config.dataset_name_or_paths[dataset_idx]:
        #     id2label = {0: 'O', 1: 'B-HEADER', 2: 'I-HEADER', 3: 'B-QUESTION', 4: 'I-QUESTION', 5: 'B-ANSWER', 6: 'I-ANSWER'}
        # if 'cord' in self.config.dataset_name_or_paths[dataset_idx]:
        #     id2label = {0: 'O', 1: 'B-MENU.NM', 2: 'B-MENU.NUM', 3: 'B-MENU.UNITPRICE', 4: 'B-MENU.CNT', 5: 'B-MENU.DISCOUNTPRICE', 6: 'B-MENU.PRICE', 7: 'B-MENU.ITEMSUBTOTAL', 8: 'B-MENU.VATYN', 9: 'B-MENU.ETC', 10: 'B-MENU.SUB_NM', 11: 'B-MENU.SUB_UNITPRICE', 12: 'B-MENU.SUB_CNT', 13: 'B-MENU.SUB_PRICE', 14: 'B-MENU.SUB_ETC', 15: 'B-VOID_MENU.NM', 16: 'B-VOID_MENU.PRICE', 17: 'B-SUB_TOTAL.SUBTOTAL_PRICE', 18: 'B-SUB_TOTAL.DISCOUNT_PRICE', 19: 'B-SUB_TOTAL.SERVICE_PRICE', 20: 'B-SUB_TOTAL.OTHERSVC_PRICE', 21: 'B-SUB_TOTAL.TAX_PRICE', 22: 'B-SUB_TOTAL.ETC', 23: 'B-TOTAL.TOTAL_PRICE', 24: 'B-TOTAL.TOTAL_ETC', 25: 'B-TOTAL.CASHPRICE', 26: 'B-TOTAL.CHANGEPRICE', 27: 'B-TOTAL.CREDITCARDPRICE', 28: 'B-TOTAL.EMONEYPRICE', 29: 'B-TOTAL.MENUTYPE_CNT', 30: 'B-TOTAL.MENUQTY_CNT', 31: 'I-MENU.NM', 32: 'I-MENU.NUM', 33: 'I-MENU.UNITPRICE', 34: 'I-MENU.CNT', 35: 'I-MENU.DISCOUNTPRICE', 36: 'I-MENU.PRICE', 37: 'I-MENU.ITEMSUBTOTAL', 38: 'I-MENU.VATYN', 39: 'I-MENU.ETC', 40: 'I-MENU.SUB_NM', 41: 'I-MENU.SUB_UNITPRICE', 42: 'I-MENU.SUB_CNT', 43: 'I-MENU.SUB_PRICE', 44: 'I-MENU.SUB_ETC', 45: 'I-VOID_MENU.NM', 46: 'I-VOID_MENU.PRICE', 47: 'I-SUB_TOTAL.SUBTOTAL_PRICE', 48: 'I-SUB_TOTAL.DISCOUNT_PRICE', 49: 'I-SUB_TOTAL.SERVICE_PRICE', 50: 'I-SUB_TOTAL.OTHERSVC_PRICE', 51: 'I-SUB_TOTAL.TAX_PRICE', 52: 'I-SUB_TOTAL.ETC', 53: 'I-TOTAL.TOTAL_PRICE', 54: 'I-TOTAL.TOTAL_ETC', 55: 'I-TOTAL.CASHPRICE', 56: 'I-TOTAL.CHANGEPRICE', 57: 'I-TOTAL.CREDITCARDPRICE', 58: 'I-TOTAL.EMONEYPRICE', 59: 'I-TOTAL.MENUTYPE_CNT', 60: 'I-TOTAL.MENUQTY_CNT'}
        # if 'guanwu' in self.config.dataset_name_or_paths[dataset_idx]:
        #     id2label = {0: 'O', 1: 'B-MODEL_KEY', 2: 'B-MODEL_VALUE', 3: 'B-MANUFACTURER_KEY', 4: 'B-MANUFACTURER_VALUE', 5: 'B-EFFECT_DATE_KEY', 6: 'B-EFFECT_DATE_VALUE', 7: 'I-MODEL_KEY', 8: 'I-MODEL_VALUE', 9: 'I-MANUFACTURER_KEY', 10: 'I-MANUFACTURER_VALUE', 11: 'I-EFFECT_DATE_KEY', 12: 'I-EFFECT_DATE_VALUE'}
        with torch.no_grad():
            predictions = self.model(input_ids=input_ids, bbox=bbox,
                                     attention_mask=attention_mask, pixel_values=pixel_values).logits
            score = compute_metrics(
                [predictions.tolist(), labels.tolist()], id2label)
            # if self.config.get("verbose", False):
            #     self.print(f"metrics: {score}")

        return score

    def validation_epoch_end(self, validation_step_outputs):
        num_of_loaders = len(self.config.dataset_name_or_paths)
        if num_of_loaders == 1:
            validation_step_outputs = [validation_step_outputs]
        assert len(validation_step_outputs) == num_of_loaders
        cnt = [0] * num_of_loaders
        total_metric = [0] * num_of_loaders
        val_metric = [0] * num_of_loaders
        for i, results in enumerate(validation_step_outputs):
            for scores in results:
                cnt[i] += 1
                total_metric[i] += scores['f1']
            val_metric[i] = total_metric[i] / cnt[i]
            val_metric_name = f"val_metric_{i}th_dataset"
            self.log_dict({val_metric_name: val_metric[i]}, sync_dist=True)
            if self.config.get("verbose", False):
                self.print(f"val metrics: {val_metric_name}: {val_metric[i]}")
        self.log_dict({"val_metric": np.sum(total_metric) /
                      np.sum(cnt)}, sync_dist=True)

    def configure_optimizers(self):

        max_iter = None

        if int(self.config.get("max_epochs", -1)) > 0:
            # assert len(self.config.train_batch_sizes) == 1, "Set max_epochs only if the number of datasets is 1"
            max_iter = (self.config.max_epochs * self.config.num_training_samples_per_epoch) / (
                self.config.train_batch_sizes[0] *
                torch.cuda.device_count() * self.config.get("num_nodes", 1)
            )

        if int(self.config.get("max_steps", -1)) > 0:
            max_iter = min(
                self.config.max_steps, max_iter) if max_iter is not None else self.config.max_steps

        assert max_iter is not None

        optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr)

        scheduler = {
            "scheduler": self.cosine_scheduler(optimizer, max_iter, self.config.warmup_steps),
            "name": "learning_rate",
            "interval": "step",
        }
        return [optimizer], [scheduler]

    @staticmethod
    def cosine_scheduler(optimizer, training_steps, warmup_steps):
        def lr_lambda(current_step):
            # return 1
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = current_step - warmup_steps
            progress /= max(1, training_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, lr_lambda)

    def get_progress_bar_dict(self):
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        items["exp_name"] = f"{self.config.get('exp_name', '')}"
        items["exp_version"] = f"{self.config.get('exp_version', '')}"
        return items

    @rank_zero_only
    def on_save_checkpoint(self, checkpoint):
        save_path = Path(self.config.result_path) / \
            self.config.exp_name / self.config.exp_version
        self.model.save_pretrained(save_path)


class ClassificationModelPLModule(pl.LightningModule):
    def __init__(self, config, cache_dir="/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/models"):
        super().__init__()
        self.config = config
        self.num_training_samples_per_epoch = 0
        self.cache_dir = cache_dir
        # define transform
        # self.transform = DataAugmentation()  # per batch augmentation_kornia
        
        # define metrics
        self.f1_metric = evaluate.load("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/f1")
        # self.precision_metric = evaluate.load(
        #     "/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/precision")
        # self.recall_metric = evaluate.load("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/recall")
        self.token_metric = evaluate.load('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/seqeval')
        
        # init models
        # LayoutLMv3
        if self.config.get('model', 'LayoutLMv3') == 'LayoutLMv3':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = LayoutLMv3ForTokenSequenceClassification.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels, 
                    train_sequence=self.config.train_sequence, 
                    train_token=self.config.train_token, 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
            else:
                self.model = LayoutLMv3ForTokenSequenceClassification(
                    LayoutLMv3MultiHeadConfig(), 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels,
                    train_sequence=self.config.train_sequence, 
                    train_token=self.config.train_token,)
        # LayoutLM
        elif self.config.get('model', 'LayoutLMv3') == 'LayoutLM':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = LayoutLMForTokenClassification.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    num_labels=self.config.num_token_labels, 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
                print("加载lmv3 embedding权重")
                lmv3 = LayoutLMv3Model.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese')
                self.model.layoutlm.embeddings.word_embeddings.load_state_dict(lmv3.embeddings.word_embeddings.state_dict())
            else:
                self.model = LayoutLMForTokenClassification(LayoutLMConfig())
        
        elif self.config.get('model', 'LayoutLMv3') == 'LayoutLMv3EXP':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = LayoutLMv3EXPForTokenSequenceClassification.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels, 
                    train_sequence=self.config.train_sequence, 
                    train_token=self.config.train_token, 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
                print("加载vldoc decoder权重")
                vldoc = GeoVLDocModel.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding')
                self.model.layoutlmv3.cross_modal_visual.load_state_dict(vldoc.cross_modal_visual.state_dict())
                self.model.layoutlmv3.cross_modal_text.load_state_dict(vldoc.cross_modal_text.state_dict())
            else:
                self.model = LayoutLMv3EXPForTokenSequenceClassification(
                    LayoutLMv3MultiHeadConfig(), 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels,
                    train_sequence=self.config.train_sequence, 
                    train_token=self.config.train_token,)
        # ErnieLayout
        elif self.config.get('model', 'LayoutLMv3') == 'ErnieLayout':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = ErnieLayoutForTokenSequenceClassification.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels, 
                    train_sequence=self.config.train_sequence,
                    train_token=self.config.train_token, 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
            else:
                self.model = ErnieLayoutForTokenSequenceClassification(
                    ErnieLayoutConfig(), 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels,
                    train_sequence=self.config.train_sequence, 
                    train_token=self.config.train_token,)
        # VLDoc
        elif self.config.get('model', 'LayoutLMv3') == 'VLDoc':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = VLDocForTokenSequenceClassification.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    num_token_labels=self.config.num_token_labels,
                    num_seq_labels=self.config.num_seq_labels, 
                    train_sequence=self.config.train_sequence,
                    ignore_mismatched_sizes=True,
                    train_token=self.config.train_token)
            else:
                self.model = VLDocForTokenSequenceClassification(
                    LayoutRobertaConfig(), 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels,
                    train_sequence=self.config.train_sequence, 
                    train_token=self.config.train_token,)
        # ErnieLayoutEXP
        elif self.config.get('model', 'LayoutLMv3') == 'ErnieLayoutEXP':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = ErnieLayoutEXPForTokenSequenceClassification.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels, 
                    train_sequence=self.config.train_sequence,
                    train_token=self.config.train_token, 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
                print("加载vldoc decoder权重")
                vldoc = GeoVLDocModel.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding')
                self.model.ernie_layout.cross_modal_visual.load_state_dict(vldoc.cross_modal_visual.state_dict())
                self.model.ernie_layout.cross_modal_text.load_state_dict(vldoc.cross_modal_text.state_dict())
            else:
                self.model = ErnieLayoutEXPForTokenSequenceClassification(
                    ErnieLayoutConfig(), 
                    num_token_labels=self.config.num_token_labels, 
                    num_seq_labels=self.config.num_seq_labels,
                    train_sequence=self.config.train_sequence, 
                    train_token=self.config.train_token,)
        else:
            raise NotImplementedError("Only support LayoutLMv3, ErnieLayout(EXP) and VLDoc")
        
        # token classification need id2labels
        if self.config.train_token:
            self.id2labels = []
            for dataset_path in self.config.dataset_name_or_paths:
                try:
                    dataset = load_dataset(
                        dataset_path, split="test", cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
                except:
                    dataset = load_from_disk(
                        dataset_path)['test']
                labels = dataset.features["ner_tags"].feature.names
                id2label = {v: k for v, k in enumerate(labels)}
                self.id2labels.append(id2label)
    
    def training_step(self, batch, batch_idx):
        loss = self.model(**batch[0]).loss
        self.log_dict({"train_loss": loss}, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataset_idx=0):
        labels = batch['labels']
        if self.config.get('model', 'LayoutLMv3') == 'LayoutLM':
            with torch.no_grad():
                model_outputs = self.model(**batch)
                score = {
                    'seq_predictions': np.argmax(model_outputs.sequence_logits.tolist(), axis=-1) if self.config.train_sequence else None,
                    'seq_labels': labels[:, -1].tolist() if self.config.train_sequence else None,
                    'token_predictions': model_outputs.logits.tolist() if self.config.train_token else None,
                    'token_labels': labels.tolist()
                }
        else: 
            with torch.no_grad():
                model_outputs = self.model(**batch)
                score = {
                    'seq_predictions': np.argmax(model_outputs.sequence_logits.tolist(), axis=-1) if self.config.train_sequence else None,
                    'seq_labels': labels[:, -1].tolist(),
                    'token_predictions': model_outputs.token_logits.tolist() if self.config.train_token else None,
                    'token_labels': labels[:, :-1].tolist() 
                }

        return score

    def validation_epoch_end(self, validation_step_outputs):
        num_of_loaders = len(self.config.dataset_name_or_paths)
        if num_of_loaders == 1:
            validation_step_outputs = [validation_step_outputs]
        assert len(validation_step_outputs) == num_of_loaders

        val_metric = [0] * num_of_loaders

        for i, results in enumerate(validation_step_outputs):
            id2label = self.id2labels[i]
            seq_predictions, seq_labels, token_predictions, token_labels = [], [], [], []
            seq_score, token_score = None, None
            for score in results:
                if self.config.train_sequence:
                    seq_predictions += list(score['seq_predictions'])
                    seq_labels += list(score['seq_labels'])
                    
                if self.config.train_token:
                    token_predictions += list(score['token_predictions'])
                    token_labels += list(score['token_labels'])

            if self.config.train_sequence:
                # calculate seq classification
                seq_score = self.f1_metric.compute(predictions=seq_predictions, references=seq_labels, average=None)['f1']
                val_metric[i] += np.mean(seq_score[1:]) 
            if self.config.train_token:
                # calculate token classification
                token_score = self.compute_token_metrics([token_predictions, token_labels], id2label)
                val_metric[i] += token_score['f1']
            
            val_metric_name = f"val_metric_{i}th_dataset"
            self.log_dict({val_metric_name: val_metric[i]}, sync_dist=True)
            if self.config.get("verbose", False):
                self.print(
                    f"val metrics: {val_metric_name}: {val_metric[i]}")
                self.print(
                    f"val metrics: {val_metric_name}: sequence class: {seq_score}, token class: {token_score}")
        self.log_dict({"val_metric": np.sum(val_metric) / len(val_metric)}, sync_dist=True)

    def configure_optimizers(self):
        assert self.num_training_samples_per_epoch > 0
        max_iter = None

        if int(self.config.get("max_epochs", -1)) > 0:
            # assert len(self.config.train_batch_sizes) == 1, "Set max_epochs only if the number of datasets is 1"
            max_iter = (self.config.max_epochs * self.num_training_samples_per_epoch) / (
                self.config.train_batch_sizes[0] *
                torch.cuda.device_count() * self.config.get("num_nodes", 1)
            )

        if int(self.config.get("max_steps", -1)) > 0:
            max_iter = min(
                self.config.max_steps, max_iter) if max_iter is not None else self.config.max_steps

        assert max_iter is not None

        # optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr, weight_decay=1e-2)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr)
        # optimizer = torch.optim.AdamW(self.parameters(), lr=self.config.lr)
        # breakpoint()
        if 'warmup_steps' in self.config:
            warmup_steps = self.config.warmup_steps
        if 'warmup_ratio' in self.config:
            print(f'max_iter: {max_iter}, warmup_ratio: {self.config.warmup_ratio}')
            warmup_steps = int(max_iter * self.config.warmup_ratio)
        
        scheduler = {
            "scheduler": self.cosine_scheduler(optimizer, max_iter, warmup_steps),
            "name": "learning_rate",
            "interval": "step",
        }
        return [optimizer], [scheduler]

    @staticmethod
    def cosine_scheduler(optimizer, training_steps, warmup_steps):
        
        def lr_lambda_linear(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return max(0.0, float(training_steps - current_step) / float(max(1, training_steps - warmup_steps)))
        
        def lr_lambda(current_step):
            if warmup_steps < 0:
                return 1.0
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = current_step - warmup_steps
            progress /= max(1, training_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, lr_lambda_linear)

    def get_progress_bar_dict(self):
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        items["exp_name"] = f"{self.config.get('exp_name', '')}"
        items["exp_version"] = f"{self.config.get('exp_version', '')}"
        return items

    @rank_zero_only
    def on_save_checkpoint(self, checkpoint):
        save_path = Path(self.config.result_path) / \
            self.config.exp_name / self.config.exp_version
        self.model.save_pretrained(save_path)
    
    def on_train_epoch_end(self):
        # 保存last model
        model_last_path = Path(self.config.result_path, self.config.exp_name, self.config.exp_version, "model_last")
        print(f"Save the last pretrained model [epoch {self.trainer.current_epoch}] in {model_last_path}")
        self.model.save_pretrained(model_last_path)

    def compute_token_metrics(self, p, label_list, return_entity_level_metrics=False):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=-1)
        # predictions = predictions.argmax(-1)
        # Remove ignored index (special tokens)
        true_predictions = [
            [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        results = self.token_metric.compute(predictions=true_predictions, references=true_labels)
        if return_entity_level_metrics:
            # Unpack nested dictionaries
            final_results = {}
            for key, value in results.items():
                if isinstance(value, dict):
                    for n, v in value.items():
                        final_results[f"{key}_{n}"] = v
                else:
                    final_results[key] = value
            return final_results
        else:
            return {
                "precision": results["overall_precision"],
                "recall": results["overall_recall"],
                "f1": results["overall_f1"],
                "accuracy": results["overall_accuracy"],
            }
    
    # def on_after_batch_transfer(self, batch, dataloader_idx):
    #     if self.trainer.training:
    #         for i in range(len(batch)):
    #             input_ids, attention_mask, bbox, pixel_values, labels = batch[i]

    #             pixel_values = self.transform(pixel_values)  # => we perform GPU/Batched data augmentation
    #             batch[i] = [input_ids, attention_mask, bbox, pixel_values, labels]
    #     return batch
