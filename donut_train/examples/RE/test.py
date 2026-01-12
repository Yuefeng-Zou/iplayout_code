"""
Donut
Copyright (c) 2022-present NAVER Corp.
MIT License
"""
import sys
sys.path.insert(0, '../../')
from anything import convert_result2csv, parse_token_result, merge_vdu_lmv1_token, parse_token_result_char
from sconf import Config
from donut import *
from torch.utils.data import DataLoader
import evaluate
from transformers import LayoutLMv3ForSequenceClassification
import time
import datetime
from donut import DonutModel, JSONParseEvaluator, load_json, save_json, SeqClassDataset, SeqTokenClassDataset
import pandas as pd
from tqdm import tqdm
from PIL import Image
from datasets import load_dataset
import torch
import numpy as np
import argparse
import json
import os
import re
from pathlib import Path
from addict import Dict
from transformers import LayoutLMForTokenClassification

# define metrics
f1_metric = evaluate.load("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/f1")
recall_metric = evaluate.load("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/recall")
precision_metric = evaluate.load("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/precision")
metric = evaluate.load('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/metrics/seqeval')

def convert_dict_np(result):
    # json.dump()不支持numpy的int64类型，会报错Object of type int64 is not JSON serializable
    if not isinstance(result, dict):
        return str(result)
    for k in result.keys():
        result[k] = convert_dict_np(result[k])
    return result


def compute_metrics(p, label_list, return_entity_level_metrics=False):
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
    results = metric.compute(predictions=true_predictions, references=true_labels)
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
        return convert_dict_np(results)
        # return {
        #     "precision": results["overall_precision"],
        #     "recall": results["overall_recall"],
        #     "f1": results["overall_f1"],
        #     "accuracy": results["overall_accuracy"],
        # }


def test(args):
    config = Config(os.path.join(args.pretrained_model_name_or_path, 'config.yaml'))
    # 1. init model
    if config.get('model', 'LayoutLMv3') == 'LayoutLMv3':
        pretrained_model = LayoutLMv3ForTokenSequenceClassification.from_pretrained(
            args.pretrained_model_name_or_path,
            num_seq_labels=config.num_seq_labels,
            num_token_labels=config.num_token_labels,
            train_sequence=config.get("train_sequence", True), 
            train_token=config.get("train_token", True),)
    elif config.get('model', 'LayoutLMv3') == 'LayoutLMv3EXP':
        pretrained_model = LayoutLMv3EXPForTokenSequenceClassification.from_pretrained(
            args.pretrained_model_name_or_path,
            num_seq_labels=config.num_seq_labels,
            num_token_labels=config.num_token_labels,
            train_sequence=config.get("train_sequence", True), 
            train_token=config.get("train_token", True),)
    elif config.get('model', 'LayoutLMv3') == 'ErnieLayout':
        pretrained_model = ErnieLayoutForTokenSequenceClassification.from_pretrained(
            args.pretrained_model_name_or_path,
            num_seq_labels=config.num_seq_labels,
            num_token_labels=config.num_token_labels,
            train_sequence=config.get("train_sequence", True), 
            train_token=config.get("train_token", True),)
    elif config.get('model', 'LayoutLMv3') == 'ErnieLayoutEXP':
        pretrained_model = ErnieLayoutEXPForTokenSequenceClassification.from_pretrained(
            args.pretrained_model_name_or_path,
            num_seq_labels=config.num_seq_labels,
            num_token_labels=config.num_token_labels,
            train_sequence=config.get("train_sequence", True), 
            train_token=config.get("train_token", True),)
    elif config.get('model', 'LayoutLMv3') == 'VLDoc':
        pretrained_model = VLDocForTokenSequenceClassification.from_pretrained(
            args.pretrained_model_name_or_path,
            num_seq_labels=config.num_seq_labels,
            num_token_labels=config.num_token_labels,
            train_sequence=config.get("train_sequence", True), 
            train_token=config.get("train_token", True),)
    elif config.get('model', 'LayoutLMv3') == 'LayoutLM':
        pretrained_model = LayoutLMForTokenClassification.from_pretrained(
            args.pretrained_model_name_or_path,
            num_labels=config.num_token_labels,)
    else:
        raise NotImplementedError("Only support LayoutLMv3, ErnieLayout and VLDoc")
    
    if torch.cuda.is_available():
        # pretrained_model.half()
        pretrained_model.to("cuda")
    pretrained_model.eval()

    # 2. init data
    dataset = SeqTokenClassDataset(
        dataset_name_or_path=args.dataset_name_or_path,
        model=config.get('model', 'LayoutLMv3'),
        version=config.get('version', 'zh'),
        split=args.split,
        image_size=config.input_size
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=8,
        pin_memory=True,
        shuffle=False,
    )
    # 3. evaluating
    seq_predictions, seq_ground_truths, token_predictions, token_ground_truths = [], [], [], []
    times, token_bad_case, token_res = [], [], []
    f1_score, precision_score, recall_score, token_score = [], [], [], []
    scores = {}
    if config.train_token:
        hf_dataset = load_dataset(args.dataset_name_or_path, split=args.split, cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        labels = hf_dataset.features["ner_tags"].feature.names
        id2label = {v: k for v, k in enumerate(labels)}
    
    line_rank_id, labels, bboxes = None, None, None
    for idx, sample in tqdm(enumerate(dataloader), total=len(dataloader)):

        for key in sample.keys():
            sample[key] = sample[key].cuda()
        labels = sample['labels']
        bboxes = sample['bbox']
        input_ids = sample['input_ids']
        max_length = sample['input_ids'].shape[1]
        # if 'line_rank_id' in sample:
        #     line_rank_id = sample['line_rank_id']
        t0 = time.time()
        model_outputs = pretrained_model(**sample)
        t1 = time.time()
        
        times.append(t1 - t0)
        
        # sequence result
        if config.train_sequence:
            seq_pred = np.argmax(model_outputs.sequence_logits.tolist(), axis=-1)
            seq_predictions.extend(seq_pred)
            seq_ground_truths.extend(labels[:, -1].tolist())
            # if int(seq_pred) != int(labels[:, -1]):
            #     bad_case.append({
            #         'path': hf_dataset[idx]['image_path'],
            #         'pred': int(seq_pred),
            #         'labels': int(labels[:, -1])
            #     })
        # token result
        if config.train_token:
            if config.get('model', 'LayoutLMv3') == 'LayoutLM':
                token_pred = model_outputs.logits.tolist()
            else:
                token_pred = model_outputs.token_logits.tolist()
            token_predictions.extend(token_pred)
            token_ground_truths.extend(labels[:, :max_length].tolist())
            
            if args.parse_result:
                # label_res, pred_res = parse_token_result(hf_dataset[idx], bboxes, labels[:, :max_length].tolist(), token_pred, id2label, line_rank_id)
                label_res, pred_res = parse_token_result_char(hf_dataset[idx], input_ids, labels[:, :max_length].tolist(), token_pred, id2label, line_rank_id)
                token_res.append({
                    'path': hf_dataset[idx]['image_path'],
                    "label": label_res,
                    "pred": pred_res
                })

                if label_res != pred_res:
                    bad_case = Dict()
                    for key in label_res.keys():
                        bad_case[key]['pred'] = pred_res[key]
                        bad_case[key]['label'] = label_res[key]
                    token_bad_case.append({
                        'path': hf_dataset[idx]['image_path'],
                        'result': bad_case
                    })
    # cal sequence metric
    if config.train_sequence:
        f1_score = f1_metric.compute(predictions=seq_predictions, references=seq_ground_truths, average=None, labels=range(args.class_nums))['f1']
        precision_score = precision_metric.compute(predictions=seq_predictions, references=seq_ground_truths, average=None, labels=range(args.class_nums))['precision']
        recall_score = recall_metric.compute(predictions=seq_predictions, references=seq_ground_truths, average=None, labels=range(args.class_nums))['recall']
        scores["sequence_score"] = {
            "total": len(seq_ground_truths),
            "f1": f1_score.tolist(),
            "precision": precision_score.tolist(),
            "recall": recall_score.tolist()
        }
    
    # cal token metric
    if config.train_token:
        token_score = compute_metrics([token_predictions, token_ground_truths], id2label)
        scores["token_score"] = token_score
    
    
    print(f'avg inference time {sum(times)/len(times)}s')
    print(f"Total number of samples: {len(seq_ground_truths)}, scores: {scores}")

    date_now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # save result
    if args.save_path:
        os.makedirs(args.save_path, exist_ok=True)
    else:
        args.save_path = os.path.join(args.pretrained_model_name_or_path, 'result', date_now)
        os.makedirs(args.save_path, exist_ok=True)
    
    result_path = os.path.join(args.save_path, f'result_{os.path.split(args.dataset_name_or_path)[-1]}.json')
    print("saving result")
    save_json(result_path, scores)
    print("converting result to csv") 
    convert_result2csv(result_path)
    if config.train_token and args.parse_result:
        token_res_path = os.path.join(args.save_path, f'token_res_{os.path.split(args.dataset_name_or_path)[-1]}.json')
        print("saving token result")
        save_json(token_res_path, token_res)
        token_badcase_path = os.path.join(args.save_path, f'token_badcase_{os.path.split(args.dataset_name_or_path)[-1]}.json')
        print("saving token badcase")
        save_json(token_badcase_path, token_bad_case)
        
        print("merge vdu token result and lmv1 token result")
        # merge_vdu_lmv1_token(vdu_path=token_res_path, lmv1_path='result/result_waybill_ads_test.txt')
        # merge_vdu_lmv1_token(vdu_path=token_res_path, lmv1_path="/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/cncv_alg_inference/examples/test_output/structurer/results/result_waybill_ads_test_lmv1_zh_onnx.txt")
        # merge_vdu_lmv1_token(vdu_path=token_res_path, lmv1_path='/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/cncv_alg_inference/examples/test_output/structurer/results/result.txt')

if __name__ == "__main__":
    for model in ['lmv3']:
        parser = argparse.ArgumentParser()
        parser.add_argument("--pretrained_model_name_or_path", default=f'result/train_{model}/waybill_ads_lr', type=str)
        parser.add_argument("--dataset_name_or_path", type=str, default=f'dataset/waybill_ads/waybill_ads.py')
        parser.add_argument("--class_nums", type=int, default=20)
        parser.add_argument("--split", type=str, default='test')
        parser.add_argument("--parse_result", type=bool, default=True)
        parser.add_argument("--save_path", type=str, default=None) 
        args, left_argv = parser.parse_known_args()

        test(args)
