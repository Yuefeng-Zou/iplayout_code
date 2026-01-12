"""
Donut
Copyright (c) 2022-present NAVER Corp.
MIT License
"""
import sys
sys.path.insert(0, '../../')
import math
import random
import re
import time
from pathlib import Path
import sklearn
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
from transformers import LayoutLMv3Config, LayoutLMv2Config
from transformers import AutoTokenizer, LayoutLMForTokenClassification, LayoutLMConfig, LayoutLMv3Model, LayoutLMv3ForTokenClassification
from donut import (DonutConfig, DonutModel, DonutModelv2, ErnieLayoutConfig,
                   ErnieLayoutForSequenceClassification,
                   ErnieLayoutEXPForTokenSequenceClassification,
                   ErnieLayoutForTokenClassification, LayoutLMv3ForKV,
                   LayoutLMv3ForSequenceClassification,
                   LayoutLMv3EXPForTokenSequenceClassification,
                   LayoutLMv3MultiHeadConfig,
                   VLDocForTokenSequenceClassification,
                   GeoVLDocModel,
                   LayoutRobertaConfig,
                   ErnieLayoutForRelationExtraction,
                   LayoutLMv3ForRelationExtraction, LayoutLMv3EXPForRelationExtraction,
                   LayoutXLMForRelationExtraction,
                   LayoutLMv3ForREAndSER, LayoutLMv3ForREAndSEREXP)
from transformers.trainer_utils import EvalPrediction

from lightning_model_utils import LayoutLMv3MaskEncoder

def re_score(pred_relations, gt_relations, select_by_ser=False):
    """Evaluate RE predictions
    Args:
        pred_relations (list) :  list of list of predicted relations (several relations in each sentence)
        gt_relations (list) :    list of list of ground truth relations
            rel = { "head": (start_idx (inclusive), end_idx (exclusive)),
                    "tail": (start_idx (inclusive), end_idx (exclusive)),
                    "head_type": ent_type,
                    "tail_type": ent_type,
                    "type": rel_type}
        '"""
    def select_realtions(relations):
        # 删除类别为O的结果
        for i, item in enumerate(relations):
            for j in range(len(item)-1, -1, -1):
                # 3 表示类别为O
                if item[j]['head_type'] == 3 or item[j]['tail_type'] == 3:
                    del item[j]
        return relations

    scores = {"tp": 0, "fp": 0, "fn": 0}
    src_n_rels = sum([len([rel for rel in sent]) for sent in gt_relations])
    src_n_found = sum([len([rel for rel in sent]) for sent in pred_relations])
    print(f"all {src_n_rels} gt realtions, all {src_n_found} pred relations")
    if select_by_ser:
        pred_relations = select_realtions(pred_relations)
        gt_relations = select_realtions(gt_relations)
    # Count GT relations and Predicted relations
    n_sents = len(gt_relations)
    n_rels = sum([len([rel for rel in sent]) for sent in gt_relations])
    n_found = sum([len([rel for rel in sent]) for sent in pred_relations])
    print(f"select {n_rels} gt realtions, select {n_found} pred realtions")

    # Count TP, FP and FN per type
    all_fp_records = []
    all_fn_records = []
    for pred_sent, gt_sent in zip(pred_relations, gt_relations):
        pred_rels = {(rel["head"], rel["tail"]) for rel in pred_sent}
        gt_rels = {(rel["head"], rel["tail"]) for rel in gt_sent}

        tp_indexs = pred_rels & gt_rels
        fp_indexs = pred_rels - gt_rels
        fn_indexs = gt_rels - pred_rels
        scores["tp"] += len(tp_indexs)
        scores["fp"] += len(fp_indexs)
        scores["fn"] += len(fn_indexs)

        # tp_records = []
        # fp_records = []
        # fn_records = []
        # for tmp_pred in pred_sent:
        #     key = (tmp_pred["head"], tmp_pred["tail"])
        #     if key in fp_indexs:
        #         fp_records.append(tmp_pred['prob'])
        #     else:
        #         tp_records.append(tmp_pred['prob'])

        # print('tp: ', tp_records)
        # print('fp: ', fp_records)
        # print('fn: ', fn_records)
        # print('\n')
        # all_fp_records.append(fp_records)
        # all_fn_records.append(fn_records)


        

    # Compute per entity Precision / Recall / F1
    if scores["tp"]:
        scores["p"] = scores["tp"] / (scores["fp"] + scores["tp"])
        scores["r"] = scores["tp"] / (scores["fn"] + scores["tp"])
    else:
        scores["p"], scores["r"] = 0, 0

    if not scores["p"] + scores["r"] == 0:
        scores["f1"] = (
            2 * scores["p"] * scores["r"] / (scores["p"] + scores["r"])
        )
    else:
        scores["f1"] = 0

    print(f"RE Evaluation")

    print(
        "processed {} sentences with {} relations; found: {} relations; correct: {}.".format(
            n_sents, n_rels, n_found, scores["tp"]
        )
    )
    print(
        "\tALL\t TP: {};\tFP: {};\tFN: {}".format(scores["tp"], scores["fp"], scores["fn"])
    )
    print("\t\t(m avg): precision: {:.2f};\trecall: {:.2f};\tf1: {:.2f} (micro)".format(scores["p"], scores["r"], scores["f1"]))


    return scores


def _re_score(pred_relations, gt_relations, mode="strict"):
    """Evaluate RE predictions
    Args:
        pred_relations (list) :  list of list of predicted relations (several relations in each sentence)
        gt_relations (list) :    list of list of ground truth relations
            rel = { "head": (start_idx (inclusive), end_idx (exclusive)),
                    "tail": (start_idx (inclusive), end_idx (exclusive)),
                    "head_type": ent_type,
                    "tail_type": ent_type,
                    "type": rel_type}
        vocab (Vocab) :         dataset vocabulary
        mode (str) :            in 'strict' or 'boundaries'"""

    assert mode in ["strict", "boundaries"]

    relation_types = [v for v in [0, 1] if not v == 0]
    scores = {rel: {"tp": 0, "fp": 0, "fn": 0} for rel in relation_types + ["ALL"]}

    # Count GT relations and Predicted relations
    n_sents = len(gt_relations)
    n_rels = sum([len([rel for rel in sent]) for sent in gt_relations])
    n_found = sum([len([rel for rel in sent]) for sent in pred_relations])

    # Count TP, FP and FN per type
    for pred_sent, gt_sent in zip(pred_relations, gt_relations):
        for rel_type in relation_types:
            # strict mode takes argument types into account
            if mode == "strict":
                pred_rels = {
                    (rel["head"], rel["head_type"], rel["tail"], rel["tail_type"])
                    for rel in pred_sent
                    if rel["type"] == rel_type
                }
                gt_rels = {
                    (rel["head"], rel["head_type"], rel["tail"], rel["tail_type"])
                    for rel in gt_sent
                    if rel["type"] == rel_type
                }

            # boundaries mode only takes argument spans into account
            elif mode == "boundaries":
                pred_rels = {(rel["head"], rel["tail"]) for rel in pred_sent if rel["type"] == rel_type}
                gt_rels = {(rel["head"], rel["tail"]) for rel in gt_sent if rel["type"] == rel_type}

            scores[rel_type]["tp"] += len(pred_rels & gt_rels)
            scores[rel_type]["fp"] += len(pred_rels - gt_rels)
            scores[rel_type]["fn"] += len(gt_rels - pred_rels)

    # Compute per entity Precision / Recall / F1
    for rel_type in scores.keys():
        if scores[rel_type]["tp"]:
            scores[rel_type]["p"] = scores[rel_type]["tp"] / (scores[rel_type]["fp"] + scores[rel_type]["tp"])
            scores[rel_type]["r"] = scores[rel_type]["tp"] / (scores[rel_type]["fn"] + scores[rel_type]["tp"])
        else:
            scores[rel_type]["p"], scores[rel_type]["r"] = 0, 0

        if not scores[rel_type]["p"] + scores[rel_type]["r"] == 0:
            scores[rel_type]["f1"] = (
                2 * scores[rel_type]["p"] * scores[rel_type]["r"] / (scores[rel_type]["p"] + scores[rel_type]["r"])
            )
        else:
            scores[rel_type]["f1"] = 0

    # Compute micro F1 Scores
    tp = sum([scores[rel_type]["tp"] for rel_type in relation_types])
    fp = sum([scores[rel_type]["fp"] for rel_type in relation_types])
    fn = sum([scores[rel_type]["fn"] for rel_type in relation_types])

    if tp:
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall)

    else:
        precision, recall, f1 = 0, 0, 0

    scores["ALL"]["p"] = precision
    scores["ALL"]["r"] = recall
    scores["ALL"]["f1"] = f1
    scores["ALL"]["tp"] = tp
    scores["ALL"]["fp"] = fp
    scores["ALL"]["fn"] = fn

    # Compute Macro F1 Scores
    scores["ALL"]["Macro_f1"] = np.mean([scores[ent_type]["f1"] for ent_type in relation_types])
    scores["ALL"]["Macro_p"] = np.mean([scores[ent_type]["p"] for ent_type in relation_types])
    scores["ALL"]["Macro_r"] = np.mean([scores[ent_type]["r"] for ent_type in relation_types])

    print(f"RE Evaluation in *** {mode.upper()} *** mode")

    print(
        "processed {} sentences with {} relations; found: {} relations; correct: {}.".format(
            n_sents, n_rels, n_found, tp
        )
    )
    print(
        "\tALL\t TP: {};\tFP: {};\tFN: {}".format(scores["ALL"]["tp"], scores["ALL"]["fp"], scores["ALL"]["fn"])
    )
    print("\t\t(m avg): precision: {:.2f};\trecall: {:.2f};\tf1: {:.2f} (micro)".format(precision, recall, f1))
    print(
        "\t\t(M avg): precision: {:.2f};\trecall: {:.2f};\tf1: {:.2f} (Macro)\n".format(
            scores["ALL"]["Macro_p"], scores["ALL"]["Macro_r"], scores["ALL"]["Macro_f1"]
        )
    )

    for rel_type in relation_types:
        print(
            "\t{}: \tTP: {};\tFP: {};\tFN: {};\tprecision: {:.2f};\trecall: {:.2f};\tf1: {:.2f};\t{}".format(
                rel_type,
                scores[rel_type]["tp"],
                scores[rel_type]["fp"],
                scores[rel_type]["fn"],
                scores[rel_type]["p"],
                scores[rel_type]["r"],
                scores[rel_type]["f1"],
                scores[rel_type]["tp"] + scores[rel_type]["fp"],
            )
        )

    return scores

def compute_metrics(p, select_by_ser):
    pred_relations, gt_relations = p
    score = re_score(pred_relations, gt_relations, select_by_ser=select_by_ser)
    return score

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
                    collate_fn=train_dataset.collator if hasattr(train_dataset, 'collator') else None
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
                    collate_fn=val_dataset.collator if hasattr(val_dataset, 'collator') else None
                )
            )
        return loaders

    @staticmethod
    def seed_worker(wordker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)


class REModelPLModule(pl.LightningModule):
    def __init__(self, config, cache_dir="/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/models"):
        super().__init__()
        self.config = config
        self.num_training_samples_per_epoch = 0
        self.cache_dir = cache_dir
        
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
                self.model = LayoutLMv3ForRelationExtraction.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir,
                    has_relative_attention_bias=self.config.get('has_relative_attention_bias', True),
                    has_spatial_attention_bias=self.config.get('has_spatial_attention_bias', True),
                    )


                if self.config.get("use_songbai_2dbias", False):
                    model_config = self.model.config
                    self.model.layoutlmv3.encoder = LayoutLMv3MaskEncoder(model_config)

                if self.config.get("use_songbai", False):
                    print("===============加载songbai预训练模型===============")
                    weights = torch.load(self.config.get("songbai_path"), map_location="cpu")
                    self.model.load_state_dict(weights, strict=False)
            else:
                self.model = LayoutLMv3ForRelationExtraction(
                    LayoutLMv3Config())
        elif self.config.get('model', 'LayoutLMv3') == 'LayoutLMv3EXP':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = LayoutLMv3EXPForRelationExtraction.from_pretrained(
                    self.config.pretrained_model_name_or_path,
                    ignore_mismatched_sizes=True,
                    has_relative_attention_bias=self.config.get('has_relative_attention_bias', True),
                    has_spatial_attention_bias=self.config.get('has_spatial_attention_bias', True),
                    cache_dir=self.cache_dir)

                if self.config.get("use_songbai_2dbias", False):
                    model_config = self.model.config
                    self.model.layoutlmv3.encoder = LayoutLMv3MaskEncoder(model_config)

                if self.config.get("use_songbai", False):
                    print("===============加载songbai预训练模型===============")
                    # weights = torch.load("/mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/v2/model_files/layoutlmv3-base-lmv3-0832-diff-cxy/state_dict.pth", map_location="cpu")
                    weights = torch.load(self.config.get("songbai_path"), map_location="cpu")
                    # import pdb;pdb.set_trace()
                    new_weights = {}
                    for k,v in weights.items():
                        if k.startswith('layoutlmv3.'):
                            if 'image_mask_token' in k or 'highimage_query_token' in k:
                                continue
                            new_weights[k] = v
                        # if k.startswith('model.layoutlmv3.'):
                        #     new_weights[k[6:]] = v
                        # if k.startswith('pair_feat_extractor'):
                        #     new_weights['extractor.'+k] = v
                        # if k.startswith('pair_geometric_head.'):
                        #     if 'direction_project' in k:
                        #         continue
                        #     new_weights['extractor.'+k] = v
                        # if k.startswith('multi_pairs_geometric_head.'):
                        #     new_weights['extractor.'+k] = v

                        # if k.startswith('extractor.multi_pairs_geometric_head.'):
                        #     new_weights[k] = v

                    # load multi_pair
                    # sibr_weights = torch.load('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE/result/train_layoutlmv3_large_sibr/head_v3/pytorch_model.bin', map_location="cpu")
                    # for k,v in sibr_weights.items():
                    #     if k.startswith('extractor.multi_pairs_geometric_head.'):
                    #         new_weights[k] = v

                    # import pdb;pdb.set_trace()
                    self.model.load_state_dict(new_weights, strict=False)
                # print("===============加载vldoc decoder权重===============")
                # vldoc = GeoVLDocModel.from_pretrained(
                #     '/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding')
                # self.model.layoutlmv3.cross_modal_visual.load_state_dict(vldoc.cross_modal_visual.state_dict())
                # self.model.layoutlmv3.cross_modal_text.load_state_dict(vldoc.cross_modal_text.state_dict())
            else:
                self.model = LayoutLMv3EXPForRelationExtraction(
                    LayoutLMv3Config())
        elif self.config.get('model', 'LayoutLMv3') == 'LayoutXLM':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = LayoutXLMForRelationExtraction.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
            else:
                self.model = LayoutXLMForRelationExtraction(
                    LayoutLMv2Config())
        # ErnieLayout
        elif self.config.get('model', 'LayoutLMv3') == 'ErnieLayout':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = ErnieLayoutForRelationExtraction.from_pretrained(
                    self.config.pretrained_model_name_or_path,
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
            else:
                self.model = ErnieLayoutForRelationExtraction(
                    ErnieLayoutConfig())
        else:
            raise NotImplementedError("Only support LayoutLMv3, ErnieLayout(EXP) and VLDoc")
        
    
    def training_step(self, batch, batch_idx):
        loss = self.model(**batch[0]).loss
        self.log_dict({"train_loss": loss}, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataset_idx=0):
        gt_relations = []
        with torch.no_grad():
            outputs = self.model(**batch)
            # Setup labels
            re_labels = batch['relations']
            pred_relations = outputs.pred_relations
            entities = outputs.entities
            for b in range(len(re_labels)):
                rel_sent = []
                for head, tail in zip(re_labels[b]["head"], re_labels[b]["tail"]):
                    rel = {}
                    rel["head_id"] = head
                    rel["head"] = (entities[b]["start"][rel["head_id"]], entities[b]["end"][rel["head_id"]])
                    rel["head_type"] = entities[b]["label"][rel["head_id"]]

                    rel["tail_id"] = tail
                    rel["tail"] = (entities[b]["start"][rel["tail_id"]], entities[b]["end"][rel["tail_id"]])
                    rel["tail_type"] = entities[b]["label"][rel["tail_id"]]

                    rel["type"] = 1

                    rel_sent.append(rel)
                
                gt_relations.append(rel_sent)
        
        score = {
                'pred_relations': pred_relations,
                'gt_realtions': gt_relations
            }

        return score

    def validation_epoch_end(self, validation_step_outputs):
        num_of_loaders = len(self.config.dataset_name_or_paths)
        if num_of_loaders == 1:
            validation_step_outputs = [validation_step_outputs]
        assert len(validation_step_outputs) == num_of_loaders

        val_metric = [0] * num_of_loaders
        
        for i, results in enumerate(validation_step_outputs):
            pred_relations, gt_relations = [], []
            for score in results:
                for item in score['pred_relations']:
                    pred_relations.append(item)
                for item in score['gt_realtions']:
                    gt_relations.append(item)
            # np.save('pred.npy', np.array(pred_relations))
            # np.save('gt.npy', np.array(gt_relations))
            re_metrics = compute_metrics(EvalPrediction(predictions=pred_relations, label_ids=gt_relations), select_by_ser=True)

            re_metrics = {
                "precision": re_metrics["p"],
                "recall": re_metrics["r"],
                "f1": re_metrics["f1"],
            }
            val_metric[i] = re_metrics['f1']    
            val_metric_name = f"val_metric_{i}th_dataset"
            self.log_dict({val_metric_name: val_metric[i]}, sync_dist=True)
            if self.config.get("verbose", False):
                self.print(
                    f"val metrics: {val_metric_name}: {re_metrics}")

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

    def cosine_scheduler(self, optimizer, training_steps, warmup_steps):
        
        def lr_lambda_constant(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return 1.0
        
        def lr_lambda_linear(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return max(0.0, float(training_steps - current_step) / float(max(1, training_steps - warmup_steps)))
        
        def lr_lambda_cosine(current_step):
            if warmup_steps < 0:
                return 1.0
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = current_step - warmup_steps
            progress /= max(1, training_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        def lr_lambda_step(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            elif current_step> training_steps*0.7: # 剩下30% 学习率变为1/10
                return 0.1
            return 1.0

        lr_func = self.config.get('lr_func', 'linear')

        return LambdaLR(optimizer, eval(f"lr_lambda_{lr_func}"))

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

    # def on_train_epoch_end(self):
    #     # 保存last model
    #     model_last_path = Path(self.config.result_path, self.config.exp_name, self.config.exp_version, "model_last")
    #     print(f"Save the last pretrained model [epoch {self.trainer.current_epoch}] in {model_last_path}")
        # self.model.save_pretrained(model_last_path)


class SERModelPLModule(pl.LightningModule):
    def __init__(self, config, cache_dir="/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/models"):
        super().__init__()
        self.config = config
        self.num_training_samples_per_epoch = 0
        self.cache_dir = cache_dir
        # define metrics
        self.token_metric = evaluate.load('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/seqeval')
        
        # init models
        # LayoutLMv3
        if self.config.get('model', 'LayoutLMv3') == 'LayoutLMv3':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = LayoutLMv3ForTokenClassification.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    num_labels=self.config.num_token_labels, 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)

                if self.config.get("use_songbai", False):
                    print("===============加载songbai预训练模型===============")
                    # weights = torch.load("/mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/v2/model_files/layoutlmv3-base-lmv3-0832-classify-cxy/last_state_dict.pth", map_location="cpu")
                    # weights = torch.load("/mnt/cncv_zhangbei_nas/songbai/workspace/ocr_train/donut_xx/LayoutLMv3-DocVQA/pretrain_output/v2/model_files/layoutlmv3-base-lmv3-0832-diff-cxy/state_dict.pth", map_location="cpu")
                    weights = torch.load(self.config.get("songbai_path"), map_location="cpu")
                    self.model.load_state_dict(weights, strict=False)
            else:
                self.model = LayoutLMv3ForTokenClassification(
                    LayoutLMv3Config(), 
                    num_labels=self.config.num_token_labels,)
        
        # ErnieLayout
        elif self.config.get('model', 'LayoutLMv3') == 'ErnieLayout':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = ErnieLayoutForTokenClassification.from_pretrained(
                    self.config.pretrained_model_name_or_path, 
                    num_classes=self.config.num_token_labels,
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
            else:
                self.model = ErnieLayoutForTokenClassification(
                    ErnieLayoutConfig(), 
                    num_classes=self.config.num_token_labels,)
 
        else:
            raise NotImplementedError("Only support LayoutLMv3, ErnieLayout(EXP) and VLDoc")
        
        # token classification need id2labels
        self.id2labels = []
        for dataset_path in self.config.dataset_name_or_paths:
            try:
                dataset = load_dataset(dataset_path, 
                    f"xfun.{config.get('xfund_lang', 'zh')}", 
                    additional_langs=config.get('additional_langs', None), 
                    split=f'train', 
                    cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
            except:
                dataset = load_dataset(
                    dataset_path, split="train", cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
            labels = dataset.features["ner_tags"].feature.names
            id2label = {v: k for v, k in enumerate(labels)}
            self.id2labels.append(id2label)
    
    def training_step(self, batch, batch_idx):
        loss = self.model(**batch[0]).loss
        self.log_dict({"train_loss": loss}, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataset_idx=0):
        labels = batch['labels']
        with torch.no_grad():
            model_outputs = self.model(**batch)
            score = {
                'token_predictions': model_outputs.logits.tolist(),
                'token_labels': labels.tolist() 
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
            token_predictions, token_labels = [], []
            token_score = None
            for score in results:
                token_predictions += list(score['token_predictions'])
                token_labels += list(score['token_labels'])

            # calculate token classification
            token_score = self.compute_token_metrics([token_predictions, token_labels], id2label)
            val_metric[i] += token_score['f1']
        
            val_metric_name = f"val_metric_{i}th_dataset"
            self.log_dict({val_metric_name: val_metric[i]}, sync_dist=True)
            if self.config.get("verbose", False):
                self.print(
                    f"val metrics: {val_metric_name}: {val_metric[i]}")
                self.print(
                    f"val metrics: {val_metric_name}: token class: {token_score}")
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

    def cosine_scheduler(self, optimizer, training_steps, warmup_steps):
        
        def lr_lambda_constant(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return 1.0
        
        def lr_lambda_linear(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return max(0.0, float(training_steps - current_step) / float(max(1, training_steps - warmup_steps)))
        
        def lr_lambda_cosine(current_step):
            if warmup_steps < 0:
                return 1.0
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = current_step - warmup_steps
            progress /= max(1, training_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        lr_func = self.config.get('lr_func', 'linear')

        return LambdaLR(optimizer, eval(f"lr_lambda_{lr_func}"))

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
    
    # def on_train_epoch_end(self):
    #     # 保存last model
    #     model_last_path = Path(self.config.result_path, self.config.exp_name, self.config.exp_version, "model_last")
    #     print(f"Save the last pretrained model [epoch {self.trainer.current_epoch}] in {model_last_path}")
    #     self.model.save_pretrained(model_last_path)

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


class REAndSERModelPLModule(pl.LightningModule):
    def __init__(self, config, cache_dir="/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/models"):
        super().__init__()
        self.config = config
        self.num_training_samples_per_epoch = 0
        self.cache_dir = cache_dir
        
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
                self.model = LayoutLMv3ForREAndSER.from_pretrained(
                    self.config.pretrained_model_name_or_path,
                    num_labels=self.config.get('num_token_labels', 7), 
                    ignore_mismatched_sizes=True, 
                    cache_dir=self.cache_dir)
                if self.config.get("use_songbai", False):
                    print("===============加载songbai预训练模型===============")
                    weights = torch.load(self.config.get("songbai_path"), map_location="cpu")
                    self.model.load_state_dict(weights, strict=False)
            else:
                self.model = LayoutLMv3ForREAndSER(
                    LayoutLMv3Config())
        elif self.config.get('model', 'LayoutLMv3') == 'LayoutLMv3EXP':
            if self.config.get("pretrained_model_name_or_path", False):
                self.model = LayoutLMv3ForREAndSEREXP.from_pretrained(
                    self.config.pretrained_model_name_or_path,
                    num_labels=self.config.get('num_token_labels', 7), 
                    ignore_mismatched_sizes=True,
                    cache_dir=self.cache_dir)
                if self.config.get("use_songbai", False):
                    print("===============加载songbai预训练模型===============")
                    weights = torch.load(self.config.get("songbai_path"), map_location="cpu")
                    self.model.load_state_dict(weights, strict=False)
            else:
                self.model = LayoutLMv3ForREAndSEREXP(
                    LayoutLMv3Config())

        else:
            raise NotImplementedError("Only support LayoutLMv3, ErnieLayout(EXP) and VLDoc")
        
        # token classification need id2labels
        self.id2labels = []
        for dataset_path in self.config.dataset_name_or_paths:
            try:
                dataset = load_dataset(dataset_path, 
                    f"xfun.{config.get('xfund_lang', 'zh')}", 
                    additional_langs=config.get('additional_langs', None), 
                    split=f'train', 
                    cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
            except:
                dataset = load_dataset(
                    dataset_path, split="train", cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
            labels = dataset.features["labels"].feature.names
            id2label = {v: k for v, k in enumerate(labels)}
            self.id2labels.append(id2label)
    
    def training_step(self, batch, batch_idx):
        loss = self.model(**batch[0]).loss
        self.log_dict({"train_loss": loss}, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataset_idx=0):
        gt_relations = []
        labels = batch['labels']
        with torch.no_grad():
            outputs = self.model(**batch)
            # Setup labels
            re_labels = batch['relations']
            pred_relations = outputs.pred_relations
            entities = outputs.entities
            for b in range(len(re_labels)):
                rel_sent = []
                for head, tail in zip(re_labels[b]["head"], re_labels[b]["tail"]):
                    rel = {}
                    rel["head_id"] = head
                    rel["head"] = (entities[b]["start"][rel["head_id"]], entities[b]["end"][rel["head_id"]])
                    rel["head_type"] = entities[b]["label"][rel["head_id"]]

                    rel["tail_id"] = tail
                    rel["tail"] = (entities[b]["start"][rel["tail_id"]], entities[b]["end"][rel["tail_id"]])
                    rel["tail_type"] = entities[b]["label"][rel["tail_id"]]

                    rel["type"] = 1

                    rel_sent.append(rel)
                
                gt_relations.append(rel_sent)
        
            score = {
                    'pred_relations': pred_relations,
                    'gt_realtions': gt_relations,
                    'token_predictions': outputs.logits.tolist(),
                    'token_labels': labels.tolist() 
                }

        return score

    def validation_epoch_end(self, validation_step_outputs):
        num_of_loaders = len(self.config.dataset_name_or_paths)
        if num_of_loaders == 1:
            validation_step_outputs = [validation_step_outputs]
        assert len(validation_step_outputs) == num_of_loaders

        val_metric = [0] * num_of_loaders
        
        for i, results in enumerate(validation_step_outputs):
            # ser metric
            id2label = self.id2labels[i]
            token_predictions, token_labels = [], []
            token_score = None
            for score in results:
                token_predictions += list(score['token_predictions'])
                token_labels += list(score['token_labels'])

            # calculate token classification
            token_metrics = self.compute_token_metrics([token_predictions, token_labels], id2label)
            # val_metric[i] += token_metrics['f1'] 
            
            # re metric
            pred_relations, gt_relations = [], []
            for score in results:
                for item in score['pred_relations']:
                    pred_relations.append(item)
                for item in score['gt_realtions']:
                    gt_relations.append(item)

            re_metrics = compute_metrics(EvalPrediction(predictions=pred_relations, label_ids=gt_relations), select_by_ser=True)

            re_metrics = {
                "precision": re_metrics["p"],
                "recall": re_metrics["r"],
                "f1": re_metrics["f1"],
            }
            val_metric[i] = re_metrics['f1']    
            val_metric_name = f"val_metric_{i}th_dataset"
            self.log_dict({val_metric_name: val_metric[i]}, sync_dist=True)
            if self.config.get("verbose", False):
                self.print(
                    f"RE metrics: {re_metrics} \nSER metrics: {token_metrics}")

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

    def cosine_scheduler(self, optimizer, training_steps, warmup_steps):
        
        def lr_lambda_constant(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return 1.0
        
        def lr_lambda_linear(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return max(0.0, float(training_steps - current_step) / float(max(1, training_steps - warmup_steps)))
        
        def lr_lambda_cosine(current_step):
            if warmup_steps < 0:
                return 1.0
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = current_step - warmup_steps
            progress /= max(1, training_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        lr_func = self.config.get('lr_func', 'linear')

        return LambdaLR(optimizer, eval(f"lr_lambda_{lr_func}"))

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
                "precision": round(results["overall_precision"], 4),
                "recall": round(results["overall_recall"], 4),
                "f1": round(results["overall_f1"], 4),
                "accuracy": round(results["overall_accuracy"], 4),
            }

    # def on_train_epoch_end(self):
    #     # 保存last model
    #     model_last_path = Path(self.config.result_path, self.config.exp_name, self.config.exp_version, "model_last")
    #     print(f"Save the last pretrained model [epoch {self.trainer.current_epoch}] in {model_last_path}")
        # self.model.save_pretrained(model_last_path)

