import json
import os
import random
from collections import defaultdict
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import zss
from datasets import load_dataset, load_from_disk
from nltk import edit_distance
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import (AutoTokenizer, CLIPImageProcessor,
                          LayoutLMv3FeatureExtractor, LayoutLMv3ImageProcessor,
                          LayoutLMv3Processor, LayoutLMv3Tokenizer,
                          LayoutXLMProcessor, LayoutXLMTokenizer,
                          PreTrainedTokenizerBase, XLMRobertaTokenizer)
from transformers.file_utils import PaddingStrategy
from transformers.modeling_utils import PreTrainedModel
from zss import Node

from .ERNIELayout import *
from .VLDoc import *

ImageFile.LOAD_TRUNCATED_IMAGES = True
from dataclasses import dataclass

funsd_class_label_map = {
  "0": "O",
  "1": "B-HEADER",
  "2": "I-HEADER",
  "3": "B-QUESTION", 
  "4": "I-QUESTION",
  "5": "B-ANSWER",
  "6": "I-ANSWER"
}

rvl_cdip_class_label_map = {
  "0": "letter",
  "1": "form",
  "2": "email",
  "3": "handwritten",
  "4": "advertisement",
  "5": "scientific report",
  "6": "scientific publication",
  "7": "specification",
  "8": "file folder",
  "9": "news article",
  "10": "budget",
  "11": "invoice",
  "12": "presentation",
  "13": "questionnaire",
  "14": "resume",
  "15": "memo"
}

def save_json(write_path: Union[str, bytes, os.PathLike], save_obj: Any):
    with open(write_path, "w") as f:
        json.dump(save_obj, f, ensure_ascii=False)


def load_json(json_path: Union[str, bytes, os.PathLike]):
    with open(json_path, "r") as f:
        return json.load(f)


class DonutDataset(Dataset):
    """
    DonutDataset which is saved in huggingface datasets format. (see details in https://huggingface.co/docs/datasets)
    Each row, consists of image path(png/jpg/jpeg) and gt data (json/jsonl/txt),
    and it will be converted into input_tensor(vectorized image) and input_ids(tokenized string)

    Args:
        dataset_name_or_path: name of dataset (available at huggingface.co/datasets) or the path containing image files and metadata.jsonl
        ignore_id: ignore_index for torch.nn.CrossEntropyLoss
        task_start_token: the special token to be fed to the decoder to conduct the target task
    """

    def __init__(
        self,
        dataset_name_or_path: str,
        donut_model: PreTrainedModel,
        max_length: int,
        split: str = "train",
        ignore_id: int = -100,
        task_start_token: str = "<s>",
        prompt_end_token: str = None,
        sort_json_key: bool = True,
    ):
        super().__init__()

        self.donut_model = donut_model
        self.max_length = max_length
        self.split = split
        self.ignore_id = ignore_id
        self.task_start_token = task_start_token
        self.prompt_end_token = prompt_end_token if prompt_end_token else task_start_token
        self.sort_json_key = sort_json_key

        self.dataset = load_dataset(dataset_name_or_path, split=f'{self.split}', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        self.dataset_length = len(self.dataset)
        self.gt_token_sequences = []
        gt_token_file = f'/mnt/cncv_zhangbei_nas/xiaoxing/donut/dataset/gt_tokens/{os.path.basename(dataset_name_or_path)}_{task_start_token}_{split}.npy'
        if os.path.exists(gt_token_file):
            print(f'load cached gt_token_sequences file from: {gt_token_file}')
            self.gt_token_sequences = np.load(gt_token_file, allow_pickle=True).tolist()
            # update_special_tokens_for_json_key
            sample = self.dataset[0]
            ground_truth = json.loads(sample["ground_truth"])
            if "gt_parses" in ground_truth:  # when multiple ground truths are available, e.g., docvqa
                assert isinstance(ground_truth["gt_parses"], list)
                gt_jsons = ground_truth["gt_parses"]
            else:
                assert "gt_parse" in ground_truth and isinstance(ground_truth["gt_parse"], dict)
                gt_jsons = [ground_truth["gt_parse"]]
            for gt_json in gt_jsons:
                self.donut_model.json2token(
                                gt_json,
                                update_special_tokens_for_json_key=self.split == "train",
                                sort_json_key=self.sort_json_key,
                            )
        else:
            for sample in tqdm(self.dataset, desc='Converting json to token...', total=len(self.dataset)):
                ground_truth = json.loads(sample["ground_truth"])
                if "gt_parses" in ground_truth:  # when multiple ground truths are available, e.g., docvqa
                    assert isinstance(ground_truth["gt_parses"], list)
                    gt_jsons = ground_truth["gt_parses"]
                else:
                    assert "gt_parse" in ground_truth and isinstance(ground_truth["gt_parse"], dict)
                    gt_jsons = [ground_truth["gt_parse"]]
                
                self.gt_token_sequences.append(
                    [
                        task_start_token
                        + self.donut_model.json2token(
                            gt_json,
                            update_special_tokens_for_json_key=self.split == "train",
                            sort_json_key=self.sort_json_key,
                        )
                        + self.donut_model.decoder.tokenizer.eos_token
                        for gt_json in gt_jsons  # load json from list of json
                    ]
                )
            print(f'save gt_token_sequences file to: {gt_token_file}')
            np.save(gt_token_file, self.gt_token_sequences)
    
        self.donut_model.decoder.add_special_tokens([self.task_start_token, self.prompt_end_token])
        self.prompt_end_token_id = self.donut_model.decoder.tokenizer.convert_tokens_to_ids(self.prompt_end_token)

    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels.
        Convert gt data into input_ids (tokenized string)

        Returns:
            input_tensor : preprocessed image
            input_ids : tokenized gt_data
            labels : masked labels (model doesn't need to predict prompt and pad token)
        """
        sample = self.dataset[idx]

        # input_tensor
        input_tensor = self.donut_model.encoder.prepare_input(sample["image"], random_padding=self.split == "train")

        # input_ids
        processed_parse = random.choice(self.gt_token_sequences[idx])  # can be more than one, e.g., DocVQA Task 1
        input_ids = self.donut_model.decoder.tokenizer(
            processed_parse,
            add_special_tokens=False,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )["input_ids"].squeeze(0)

        if self.split == "train":
            labels = input_ids.clone()
            labels[
                labels == self.donut_model.decoder.tokenizer.pad_token_id
            ] = self.ignore_id  # model doesn't need to predict pad token
            labels[
                : torch.nonzero(labels == self.prompt_end_token_id).sum() + 1
            ] = self.ignore_id  # model doesn't need to predict prompt (for VQA)
            return input_tensor, input_ids, labels
        else:
            prompt_end_index = torch.nonzero(
                input_ids == self.prompt_end_token_id
            ).sum()  # return prompt end index instead of target output labels
            return input_tensor, input_ids, prompt_end_index, processed_parse


class JSONParseEvaluator:
    """
    Calculate n-TED(Normalized Tree Edit Distance) based accuracy and F1 accuracy score
    """

    @staticmethod
    def flatten(data: dict):
        """
        Convert Dictionary into Non-nested Dictionary
        Example:
            input(dict)
                {
                    "menu": [
                        {"name" : ["cake"], "count" : ["2"]},
                        {"name" : ["juice"], "count" : ["1"]},
                    ]
                }
            output(list)
                [
                    ("menu.name", "cake"),
                    ("menu.count", "2"),
                    ("menu.name", "juice"),
                    ("menu.count", "1"),
                ]
        """
        flatten_data = list()

        def _flatten(value, key=""):
            if type(value) is dict:
                for child_key, child_value in value.items():
                    _flatten(child_value, f"{key}.{child_key}" if key else child_key)
            elif type(value) is list:
                for value_item in value:
                    _flatten(value_item, key)
            else:
                flatten_data.append((key, value))

        _flatten(data)
        return flatten_data

    @staticmethod
    def update_cost(node1: Node, node2: Node):
        """
        Update cost for tree edit distance.
        If both are leaf node, calculate string edit distance between two labels (special token '<leaf>' will be ignored).
        If one of them is leaf node, cost is length of string in leaf node + 1.
        If neither are leaf node, cost is 0 if label1 is same with label2 othewise 1
        """
        label1 = node1.label
        label2 = node2.label
        label1_leaf = "<leaf>" in label1
        label2_leaf = "<leaf>" in label2
        if label1_leaf == True and label2_leaf == True:
            return edit_distance(label1.replace("<leaf>", ""), label2.replace("<leaf>", ""))
        elif label1_leaf == False and label2_leaf == True:
            return 1 + len(label2.replace("<leaf>", ""))
        elif label1_leaf == True and label2_leaf == False:
            return 1 + len(label1.replace("<leaf>", ""))
        else:
            return int(label1 != label2)

    @staticmethod
    def insert_and_remove_cost(node: Node):
        """
        Insert and remove cost for tree edit distance.
        If leaf node, cost is length of label name.
        Otherwise, 1
        """
        label = node.label
        if "<leaf>" in label:
            return len(label.replace("<leaf>", ""))
        else:
            return 1

    def normalize_dict(self, data: Union[Dict, List, Any]):
        """
        Sort by value, while iterate over element if data is list
        """
        if not data:
            return {}

        if isinstance(data, dict):
            new_data = dict()
            for key in sorted(data.keys(), key=lambda k: (len(k), k)):
                value = self.normalize_dict(data[key])
                if value:
                    if not isinstance(value, list):
                        value = [value]
                    new_data[key] = value

        elif isinstance(data, list):
            if all(isinstance(item, dict) for item in data):
                new_data = []
                for item in data:
                    item = self.normalize_dict(item)
                    if item:
                        new_data.append(item)
            else:
                new_data = [str(item).strip() for item in data if type(item) in {str, int, float} and str(item).strip()]
        else:
            new_data = [str(data).strip()]

        return new_data

    def cal_f1(self, preds: List[dict], answers: List[dict]):
        """
        Calculate global F1 accuracy score (field-level, micro-averaged) by counting all true positives, false negatives and false positives
        """
        total_tp, total_fn_or_fp = 0, 0
        for pred, answer in zip(preds, answers):
            pred, answer = self.flatten(self.normalize_dict(pred)), self.flatten(self.normalize_dict(answer))
            for field in pred:
                if field in answer:
                    total_tp += 1
                    answer.remove(field)
                else:
                    total_fn_or_fp += 1
            total_fn_or_fp += len(answer)
        return total_tp / (total_tp + total_fn_or_fp / 2)

    def cal_pre(self, preds: List[dict], answers: List[dict]):
        """
        Calculate global F1 accuracy score (field-level, micro-averaged) by counting all true positives, false negatives and false positives
        """
        total_tp, total_fp = 0, 0
        for pred, answer in zip(preds, answers):
            pred, answer = self.flatten(self.normalize_dict(pred)), self.flatten(self.normalize_dict(answer))
            for field in pred:
                if field in answer:
                    total_tp += 1
                    answer.remove(field)
                else:
                    total_fp += 1
        return total_tp / (total_tp + total_fp)
    
    def cal_acc_all(self, preds: List[dict], answers: List[dict]):
        """
        Calculate accuracy score (field-level, micro-averaged) by counting all true positives, false negatives and false positives
        """
        all_sample = len(answers)
        acc_res = {}
        for pred, answer in zip(preds, answers):
            for key in answer.keys():
                if key not in pred:
                    continue
                if key not in acc_res:
                    acc_res[key] = 0
                acc_res[key] += int(answer[key] == pred[key])
        
        for key in acc_res.keys():
            acc_res[key] = acc_res[key] / all_sample
        return acc_res


    def cal_recall(self, preds: List[dict], answers: List[dict]):
        """
        Calculate global F1 accuracy score (field-level, micro-averaged) by counting all true positives, false negatives and false positives
        """
        total_tp, total_tp_fn = 0, 0
        for pred, answer in zip(preds, answers):
            pred, answer = self.flatten(self.normalize_dict(pred)), self.flatten(self.normalize_dict(answer))
            total_tp_fn += len(answer)
            for field in pred:
                if field in answer:
                    total_tp += 1
                    # answer.remove(field)
        return total_tp / total_tp_fn

    def construct_tree_from_dict(self, data: Union[Dict, List], node_name: str = None):
        """
        Convert Dictionary into Tree

        Example:
            input(dict)

                {
                    "menu": [
                        {"name" : ["cake"], "count" : ["2"]},
                        {"name" : ["juice"], "count" : ["1"]},
                    ]
                }

            output(tree)
                                     <root>
                                       |
                                     menu
                                    /    \
                             <subtree>  <subtree>
                            /      |     |      \
                         name    count  name    count
                        /         |     |         \
                  <leaf>cake  <leaf>2  <leaf>juice  <leaf>1
         """
        if node_name is None:
            node_name = "<root>"

        node = Node(node_name)

        if isinstance(data, dict):
            for key, value in data.items():
                kid_node = self.construct_tree_from_dict(value, key)
                node.addkid(kid_node)
        elif isinstance(data, list):
            if all(isinstance(item, dict) for item in data):
                for item in data:
                    kid_node = self.construct_tree_from_dict(
                        item,
                        "<subtree>",
                    )
                    node.addkid(kid_node)
            else:
                for item in data:
                    node.addkid(Node(f"<leaf>{item}"))
        else:
            raise Exception(data, node_name)
        return node

    def cal_acc(self, pred: dict, answer: dict):
        """
        Calculate normalized tree edit distance(nTED) based accuracy.
        1) Construct tree from dict,
        2) Get tree distance with insert/remove/update cost,
        3) Divide distance with GT tree size (i.e., nTED),
        4) Calculate nTED based accuracy. (= max(1 - nTED, 0 ).
        """
        pred = self.construct_tree_from_dict(self.normalize_dict(pred))
        answer = self.construct_tree_from_dict(self.normalize_dict(answer))
        return max(
            0,
            1
            - (
                zss.distance(
                    pred,
                    answer,
                    get_children=zss.Node.get_children,
                    insert_cost=self.insert_and_remove_cost,
                    remove_cost=self.insert_and_remove_cost,
                    update_cost=self.update_cost,
                    return_operations=False,
                )
                / zss.distance(
                    self.construct_tree_from_dict(self.normalize_dict({})),
                    answer,
                    get_children=zss.Node.get_children,
                    insert_cost=self.insert_and_remove_cost,
                    remove_cost=self.insert_and_remove_cost,
                    update_cost=self.update_cost,
                    return_operations=False,
                )
            ),
        )


class DonutDatasetv2(Dataset):
    def __init__(
        self,
        dataset_name_or_path: str,
        donut_model: PreTrainedModel,
        max_length: int,
        encoder_max_length: int = 512,
        split: str = "train",
        ignore_id: int = -100,
        task_start_token: str = "<s>",
        prompt_end_token: str = None,
        sort_json_key: bool = True,
    ):
        super().__init__()
        # self.processer = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        
        '''中文一般使用字符级别的BPE编码，因此更换tokenizer，LayoutXLMProcessor使用的tokenizer与Decoder使用的Tokenizer相同
        但是因为tokenizer的词表变大，网络参数量会剧增'''
        # if 'HUST' in dataset_name_or_path or 'ICDAR' in dataset_name_or_path :
        #     tokenizer = self.processer.tokenizer
        #     with open('dataset/chars.txt', 'r') as f:
        #         words = f.readlines()
        #     print(f"add {tokenizer.add_tokens(words)} tokens to {dataset_name_or_path}")
        #     self.processer.tokenizer = tokenizer
        #
        self.transform = transforms.Compose([
            transforms.ColorJitter(brightness=.5, hue=.3),
            transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
            # transforms.RandomPosterize(bits=2),
            transforms.RandomAdjustSharpness(sharpness_factor=2),
            transforms.RandomAutocontrast()
        ])
        self.pretrain = False
        self.dataset_name_or_path = dataset_name_or_path
        self.donut_model = donut_model
        self.max_length = max_length
        self.split = split
        self.ignore_id = ignore_id
        self.task_start_token = task_start_token
        self.prompt_end_token = prompt_end_token if prompt_end_token else task_start_token
        self.sort_json_key = sort_json_key

        self.dataset = load_dataset(dataset_name_or_path, split=f'{self.split}', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        self.dataset_length = len(self.dataset)
        self.gt_token_sequences = []
        gt_ocr_file = f'/mnt/cncv_zhangbei_nas/xiaoxing/donut/dataset/gt_ocrs/{os.path.basename(dataset_name_or_path)}_{self.split}.npy'
        if os.path.exists(gt_ocr_file):
            self.ocrs = np.load(gt_ocr_file, allow_pickle=True)
        gt_token_file = f'/mnt/cncv_zhangbei_nas/xiaoxing/donut/dataset/gt_tokens/{os.path.basename(dataset_name_or_path)}_{task_start_token}_{split}.npy'
        
        if 'IIT-CDIP' in dataset_name_or_path:
            self.pretrain = True
        if self.pretrain:
            # add first sample special token
            self.gt_token_generator(self.dataset[0])
        elif ('cord' not in dataset_name_or_path) and os.path.exists(gt_token_file):
            print(f'load cached gt_token_sequences file from: {gt_token_file}')
            self.gt_token_sequences = np.load(gt_token_file, allow_pickle=True).tolist()
            self.gt_token_generator(self.dataset[0])
        else:
            # with Pool(12) as p:
            #     self.gt_token_sequences = list(tqdm(p.imap(self.gt_token_generator, self.dataset), total=len(self.dataset)))
            for sample in tqdm(self.dataset, desc='Converting json to token...', total=len(self.dataset)):
                self.gt_token_sequences.append(self.gt_token_generator(sample))
            print(f'save gt_token_sequences file to: {gt_token_file}')
            np.save(gt_token_file, self.gt_token_sequences)
    
        self.donut_model.decoder.add_special_tokens([self.task_start_token, self.prompt_end_token])
        self.prompt_end_token_id = self.donut_model.decoder.tokenizer.convert_tokens_to_ids(self.prompt_end_token)
        self.processer = self.donut_model.processer

    def gt_token_generator(self, sample):
        if 'ground_truth' in sample:
            ground_truth = json.loads(sample["ground_truth"])
        elif 'rvl_cdip' in self.dataset_name_or_path:
            ground_truth = {"gt_parse": {"class" : rvl_cdip_class_label_map[str(sample['label'])]}}
        elif 'funsd' in self.dataset_name_or_path:
            ground_truth = {"gt_parse": {"class" : funsd_class_label_map[str(sample['ner_tags'])]}}
        if "gt_parses" in ground_truth:  # when multiple ground truths are available, e.g., docvqa
            assert isinstance(ground_truth["gt_parses"], list)
            gt_jsons = ground_truth["gt_parses"]
        else:
            assert "gt_parse" in ground_truth
            if isinstance(ground_truth["gt_parse"], dict):
                gt_jsons = [ground_truth["gt_parse"]]
            else:
                gt_jsons = [json.loads(ground_truth["gt_parse"])]
        return [
                self.task_start_token
                + self.donut_model.json2token(
                    gt_json,
                    update_special_tokens_for_json_key=self.split == "train",
                    sort_json_key=self.sort_json_key,
                )
                + self.donut_model.decoder.tokenizer.eos_token
                for gt_json in gt_jsons  # load json from list of json
            ]
    
    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels.
        Convert gt data into input_ids (tokenized string)

        Returns:
            input_tensor : preprocessed image
            input_ids : tokenized gt_data
            labels : masked labels (model doesn't need to predict prompt and pad token)
        """
        sample = self.dataset[idx]
        if self.pretrain:
            gt_token_sequence = self.gt_token_generator(sample)
        else:
            gt_token_sequence = self.gt_token_sequences[idx]
        image = sample['image']

        if image.mode != 'RGB':
            image = image.convert('RGB')
        if 'words' not in sample:
            words = self.ocrs[idx]['words']
            boxes = self.ocrs[idx]['bboxes']
        else:
            words = sample['words']
            boxes = sample['bboxes']
        
        if 'docvqa' in self.dataset_name_or_path and words != []:
            question = json.loads(sample['ground_truth'])['gt_parses'][0]['question']
            sample = self.processer(image, question, words, 
                boxes= boxes,
                padding="max_length", 
                truncation=True, 
                return_tensors="pt")
            # except:
            #     print("question:", question)
        else:
            sample = self.processer(image, words, 
                boxes= boxes,
                padding="max_length", 
                truncation=True, 
                return_tensors="pt")
        
        processed_parse = random.choice(gt_token_sequence)  # can be more than one, e.g., DocVQA Task 1
        # decoder_tokens = words.copy()
        # decoder_tokens.append(processed_parse)
        # sep = self.donut_model.decoder.tokenizer.cls_token
        # decoder_tokens_str = sep.join(decoder_tokens)
        input_ids = self.donut_model.decoder.tokenizer(
            processed_parse,
            add_special_tokens=False,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )["input_ids"].squeeze(0)
        # 检查是否有字符未被tokenizer识别
        # if self.donut_model.decoder.tokenizer.unk_token_id in input_ids:
        #     print(processed_parse)
        # concat_input_ids = input_ids
        # concat_input_ids = torch.concat([input_ids, input_ids])
        # concat_input_ids = torch.concat([sample['input_ids'].squeeze(0), input_ids])
        if self.split == "train":
            # 数据增强
            # sample['pixel_values'] = self.transform(sample['pixel_values'])
            labels = input_ids.clone()
            labels[
                labels == self.donut_model.decoder.tokenizer.pad_token_id
            ] = self.ignore_id  # model doesn't need to predict pad token
            labels[
                : torch.nonzero(labels == self.prompt_end_token_id).sum() + 1
            ] = self.ignore_id  # model doesn't need to predict prompt (for VQA)
            # input_ids, attention_mask, bbox, pixel_values
            return sample['input_ids'].squeeze(0), sample['attention_mask'].squeeze(0), sample['bbox'].squeeze(0), sample['pixel_values'].squeeze(0), input_ids, labels
        
        else:
            prompt_end_index = torch.nonzero(
                input_ids == self.prompt_end_token_id
            ).sum()  # return prompt end index instead of target output labels
            return sample['input_ids'].squeeze(0), sample['attention_mask'].squeeze(0), sample['bbox'].squeeze(0), sample['pixel_values'].squeeze(0), input_ids, prompt_end_index, processed_parse


class KVDataset(Dataset):
    def __init__(
        self,
        dataset_name_or_path: str,
        model: PreTrainedModel,
        split: str = "train",
        ignore_id: int = -100,
        prompt_end_token: str = None,
        sort_json_key: bool = True,
    ):
        super().__init__()

        self.pretrain = False
        self.dataset_name_or_path = dataset_name_or_path
        self.model = model
        self.split = split
        self.dataset = load_dataset(dataset_name_or_path, split=f'{self.split}', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        self.dataset_length = len(self.dataset)
        if 'guanwu' not in self.dataset_name_or_path:
            self.processor = LayoutLMv3Processor.from_pretrained('microsoft/layoutlmv3-base', apply_ocr=False)
            print("Using LayoutLMv3Processor.from_pretrained('microsoft/layoutlmv3-base', apply_ocr=False)")
        else:
            self.processor = LayoutXLMProcessor.from_pretrained('microsoft/layoutlmv3-base-chinese', apply_ocr=False)
            print("Using LayoutXLMProcessor.from_pretrained('microsoft/layoutlmv3-base-chinese', apply_ocr=False)")

    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int):
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels.
        Convert gt data into input_ids (tokenized string)

        Returns:
            input_tensor : preprocessed image
            input_ids : tokenized gt_data
            labels : masked labels (model doesn't need to predict prompt and pad token)
        """
        
        if 'funsd' in self.dataset_name_or_path:
            sample = self.dataset[idx]
            image = sample['image']
            words = sample["tokens"]
            boxes = sample["bboxes"]
            word_labels = sample["ner_tags"]
            encoding = self.processor(image, words, boxes=boxes, word_labels=word_labels, padding="max_length", truncation=True, return_tensors="pt")
        elif 'docvqa' in self.dataset_name_or_path and words != []:
            image = sample['image']
            if image.mode != 'RGB':
                image = image.convert('RGB')
            words = sample['words']
            boxes = sample['bboxes']
            question = json.loads(sample['ground_truth'])['gt_parses'][0]['question']
            encoding = self.processer(image, question, words, 
                boxes= boxes,
                padding="max_length", 
                truncation=True, 
                return_tensors="pt")
        else:
            sample = self.dataset[idx]
            image = sample['image']
            words = sample["words"]
            boxes = sample["bboxes"]
            word_labels = sample["ner_tags"]
            encoding = self.processor(image, words, boxes=boxes, word_labels=word_labels, padding="max_length", truncation=True, return_tensors="pt")
        if 'image' in encoding:
            pixel_values = encoding.image.float()
        else:
            pixel_values = encoding.pixel_values
        return encoding.input_ids.squeeze(0), encoding.attention_mask.squeeze(0), encoding.bbox.squeeze(0), pixel_values.squeeze(0), encoding.labels.squeeze(0)

class SeqClassDataset(Dataset):
    def __init__(
        self,
        dataset_name_or_path: str,
        model: PreTrainedModel,
        split: str = "train",
        ignore_id: int = -100,
        prompt_end_token: str = None,
        sort_json_key: bool = True,
        image_size = 224,
    ):
        super().__init__()

        self.pretrain = False
        self.dataset_name_or_path = dataset_name_or_path
        self.model = model
        self.split = split
        self.dataset = load_dataset(dataset_name_or_path, split=f'{self.split}', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        self.dataset_length = len(self.dataset)
        self.image_processor = LayoutLMv3FeatureExtractor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese', apply_ocr=False, size={"height": image_size, "width": image_size})
        self.tokenizer = LayoutXLMTokenizer.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese')
        # self.processor = LayoutXLMProcessor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese', apply_ocr=False, size={"height": image_size, "width": image_size})
        print("Using LayoutXLMTokenizer.from_pretrained('microsoft/layoutlmv3-base-chinese')")

    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int):
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels.
        Convert gt data into input_ids (tokenized string)

        Returns:
            input_tensor : preprocessed image
            input_ids : tokenized gt_data
            labels : masked labels (model doesn't need to predict prompt and pad token)
        """
        
        sample = self.dataset[idx]
        image = sample['image']
        words = sample["words"]
        boxes = sample["bboxes"]
        label = sample["platform_class"]
        encoding = self.tokenizer(words, boxes=boxes, padding="max_length", truncation=True, return_tensors="pt")
        image_encoding= self.image_processor(image, return_tensors="pt")
        pixel_values = image_encoding.pixel_values
        # old_encoding = self.processor(image, words, boxes=boxes, padding="max_length", truncation=True, return_tensors="pt")
        # if 'image' in old_encoding:
        #     pixel_values = old_encoding.image.float()
        # else:
        #     pixel_values = old_encoding.pixel_values
        return encoding.input_ids.squeeze(0), encoding.attention_mask.squeeze(0), encoding.bbox.squeeze(0), pixel_values.squeeze(0), torch.tensor(label)
        
class SeqTokenClassDataset(Dataset):
    def __init__(
        self,
        config,
        dataset_name_or_path: str,
        split: str = "train",
    ):
        super().__init__()

        self.pretrain = False
        self.dataset_name_or_path = dataset_name_or_path
        self.split = split
        self.model = config.get('model', 'LayoutLMv3')
        self.version = config.get('version', 'zh')
        self.image_size = config.get('input_size', 224)
        self.with_image = config.get('with_image', True)
        self.sequence_label_name = config.get('sequence_label_name', 'platform_class')
        self.config = config

        try:
            self.dataset = load_dataset(dataset_name_or_path, split=f'{self.split}', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        except:
            self.dataset = load_from_disk(dataset_name_or_path)[f'{self.split}']
        self.dataset_length = len(self.dataset)
        if self.model == 'LayoutLMv3' or self.model == 'LayoutLMv3EXP':
            print("Model: LayoutLMv3")
            if self.version == "zh":
                print("==========中文版LayoutLMv3==========")
                self.image_processor = LayoutLMv3FeatureExtractor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese', apply_ocr=False, size={"height": self.image_size, "width": self.image_size})
                self.tokenizer = LayoutXLMTokenizer.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese')
            elif self.version == "en":
                print("==========英文版LayoutLMv3==========")
                self.image_processor = LayoutLMv3FeatureExtractor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base', apply_ocr=False, size={"height": self.image_size, "width": self.image_size})
                self.tokenizer = LayoutLMv3Tokenizer.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base')
        elif self.model == 'LayoutLM':
            print("Model: LayoutLM")
            self.tokenizer = LayoutXLMTokenizer.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese')
        elif self.model == 'ErnieLayout':
            print("Model: ErnieLayout")
            self.tokenizer = LayoutXLMTokenizer.from_pretrained(pretrained_model_name_or_path="/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese")
            self.image_processor = ErnieLayoutImageProcessor(apply_ocr=False)
            self.processor = ERNIELayoutProcessor(image_processor=self.image_processor, tokenizer=self.tokenizer)
        elif self.model == 'ErnieLayoutEXP':
            print("Model: ErnieLayoutEXP")
            # self.tokenizer = ErnieLayoutTokenizerFast.from_pretrained(pretrained_model_name_or_path="/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/ERNIE-Layout_Pytorch")
            self.tokenizer = LayoutXLMTokenizer.from_pretrained(pretrained_model_name_or_path="/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese")
            # self.image_processor = ErnieLayoutImageProcessor(apply_ocr=False)
            self.image_processor = CLIPImageProcessor.from_pretrained("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/clip-vit-base-patch32")
            self.processor = ERNIELayoutProcessor(image_processor=self.image_processor, tokenizer=self.tokenizer)
        elif self.model == 'VLDoc':
            print("Model: VLDoc")
            model_cfg_path = os.path.join("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding", 'config.json')
            with open(model_cfg_path, 'r', encoding='utf-8') as f:
                model_cfg = json.load(f)
            tokenizer = VLDocXLMTokenizer.from_pretrained("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding/tokenizer")
            img_proc = ImageProcessor(
                    do_preprocess=True,
                    do_resize=True,
                    image_size={
                        'height': model_cfg['image_size'][0],
                        'width': model_cfg['image_size'][1],
                    },
                    do_normalize=True,
                    apply_ocr=False)
            self.processor = Processor(
                max_seq_length=model_cfg['max_seq_length'],
                max_block_num=model_cfg['max_block_num'],
                img_processor=img_proc,
                tokenizer=tokenizer,
                width=model_cfg['image_size'][1],
                height=model_cfg['image_size'][0],
            )
        else:
            raise NotImplementedError("Only support LayoutLMv3 and ErnieLayout")

    def xy_cut(self, bboxes, direction="y"):
        result = []
        K = len(bboxes)
        indexes = range(K)
        if len(bboxes) <= 0:
            return result
        if direction == "x":
            # x first
            sorted_ids = sorted(indexes, key=lambda k: (bboxes[k][0], bboxes[k][1]))
            sorted_boxes = sorted(bboxes, key=lambda x: (x[0], x[1]))
            next_dir = "y"
        else:
            sorted_ids = sorted(indexes, key=lambda k: (bboxes[k][1], bboxes[k][0]))
            sorted_boxes = sorted(bboxes, key=lambda x: (x[1], x[0]))
            next_dir = "x"

        curr = 0
        np_bboxes = np.array(sorted_boxes)
        for idx in range(len(sorted_boxes)):
            if direction == "x":
                # a new seg path
                if idx != K - 1 and sorted_boxes[idx][2] < sorted_boxes[idx + 1][0]:
                    rel_res = self.xy_cut(sorted_boxes[curr:idx + 1], next_dir)
                    result += [sorted_ids[i + curr] for i in rel_res]
                    curr = idx + 1
            else:
                # a new seg path
                if idx != K - 1 and sorted_boxes[idx][3] < sorted_boxes[idx + 1][1]:
                    rel_res = self.xy_cut(sorted_boxes[curr:idx + 1], next_dir)
                    result += [sorted_ids[i + curr] for i in rel_res]
                    curr = idx + 1

        result += sorted_ids[curr:idx + 1]
        return result

    def augment_xy_cut(self, bboxes,
                direction="y",
                lambda_x=0.5,
                lambda_y=0.5,
                theta=5,
                aug=False):
        if aug is True:  
            for idx in range(len(bboxes)):
                vx = np.random.normal(loc=0, scale=1)
                vy = np.random.normal(loc=0, scale=1)
                if np.abs(vx) >= lambda_x:
                    bboxes[idx][0] += round(theta * vx)
                    bboxes[idx][2] += round(theta * vx)
                if np.abs(vy) >= lambda_y:
                    bboxes[idx][1] += round(theta * vy)
                    bboxes[idx][3] += round(theta * vy)
                bboxes[idx] = [max(0, i) for i in bboxes[idx]]
        res_idx = self.xy_cut(bboxes, direction=direction)
        return res_idx, bboxes
    
    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int):
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels.
        Convert gt data into input_ids (tokenized string)

        Returns:
            input_tensor : preprocessed image
            input_ids : tokenized gt_data
            labels : masked labels (model doesn't need to predict prompt and pad token)
        """
        
        sample = self.dataset[idx]
        image = sample['image']
        words = sample["words"]
        boxes = sample["bboxes"]
        word_labels = sample["ner_tags"]
        # if self.split == 'train':
        #     sorted_idx, boxes = self.augment_xy_cut(boxes, aug=True)
        # else:
        #     sorted_idx, _ = self.augment_xy_cut(boxes, aug=False)
            
        # boxes = np.array(boxes)[sorted_idx].tolist()
        # words = np.array(words)[sorted_idx].tolist()
        # word_labels = np.array(word_labels)[sorted_idx].tolist()
        seq_label = sample[self.sequence_label_name] if self.sequence_label_name in sample else -1
        
        if self.model == 'LayoutLMv3' or self.model == 'LayoutLMv3EXP':
            encoding = self.tokenizer(words, boxes=boxes, word_labels=word_labels, padding="max_length", truncation=True, return_tensors="pt")
            if len(words) == 0:
                encoding['labels'] = torch.full(encoding['input_ids'].size(), -100)
            if self.with_image:
                image_encoding= self.image_processor(image, return_tensors="pt")
                encoding["pixel_values"] = image_encoding.pixel_values
            if encoding['labels'].shape[-1] != encoding['input_ids'].shape[-1]:
                encoding['labels'] = encoding['labels'][:, :encoding['input_ids'].shape[-1]]
            
            encoding["labels"] = torch.concat([encoding.labels, torch.tensor([[seq_label]])], dim=1)
            for key, value in encoding.items():
                encoding[key] = value.squeeze(0)
            return encoding
        elif self.model == 'LayoutLM':
            encoding = self.tokenizer(words, boxes=boxes, word_labels=word_labels, padding="max_length", truncation=True, return_token_type_ids=True, return_tensors="pt")
            if self.config.train_token:
                if len(words) == 0:
                    encoding['labels'] = torch.full(encoding['input_ids'].size(), -100)
            elif self.config.train_sequence:
                encoding['labels'] = torch.tensor([seq_label])
            # encoding["labels"] = torch.concat([encoding.labels, torch.tensor([[seq_label]])], dim=1)
            for key, value in encoding.items():
                encoding[key] = value.squeeze(0)
            return encoding
        
        elif self.model == 'ErnieLayout' or self.model == 'ErnieLayoutEXP':
            encoding = self.tokenizer(words, boxes=boxes, word_labels=word_labels, padding="max_length", truncation=True, return_tensors="pt")
            if len(words) == 0:
                encoding['labels'] = torch.full(encoding['input_ids'].size(), -100)
            
            if self.with_image:
                image_encoding = self.image_processor(image, return_tensors="pt")
                encoding["pixel_values"] = image_encoding.pixel_values
            
            encoding["labels"] = torch.concat([encoding.labels, torch.tensor([[seq_label]])], dim=1)
            for key, value in encoding.items():
                encoding[key] = value.squeeze(0)
            return encoding

        elif self.model == 'VLDoc':
            my_ocr_infos = []
            for w, b, l in zip(words, boxes, word_labels):
                my_ocr_infos.append({
                    "box": b,
                    "text": w,
                    "label": l,
                    "words": [{
                        "box": b,
                        "text": w,
                    }  
                    ]
                })
            proc_input = {'images': sample['image'], 'ocr_infos': [my_ocr_infos]}
            encodings = self.processor(**proc_input)
            labels = torch.full(encodings['input_ids'].size(), -100)
    
            first_token_idxes = encodings['first_token_idxes']
            for i in range(first_token_idxes.size(1)):
                if first_token_idxes[0][i] == 0:
                    break
                idx = first_token_idxes[0][i]
                labels[0][idx] = word_labels[i]
            labels = torch.concat([labels[0], torch.tensor(seq_label).unsqueeze(0)]).unsqueeze(0)
            encodings['labels'] = labels
            for key, value in encodings.items():
                encodings[key] = value.squeeze(0)
            return encodings

class TokenClassDataset(Dataset):
    def __init__(
        self,
        config,
        dataset_name_or_path: str,
        split: str = "train",
    ):
        super().__init__()
        self.inner_position_ids = config.get('inner_position_ids', False)
        self.dataset_name_or_path = dataset_name_or_path
        self.split = split
        self.model = config.get('model', 'LayoutLMv3')
        self.version = config.get('version', 'zh')
        self.image_size = config.get('input_size', 224)
        self.with_image = config.get('with_image', True)
        self.sequence_label_name = config.get('sequence_label_name', 'platform_class')

        try:
            self.dataset = load_dataset(dataset_name_or_path, split=f'{self.split}', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        except:
            self.dataset = load_from_disk(dataset_name_or_path)[f'{self.split}']
        self.dataset_length = len(self.dataset)
        if self.model == 'LayoutLMv3' or self.model == 'LayoutLMv3EXP':
            print("Model: LayoutLMv3")
            if self.version == "zh":
                print("==========中文版LayoutLMv3==========")
                self.image_processor = LayoutLMv3FeatureExtractor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese', apply_ocr=False, size={"height": self.image_size, "width": self.image_size})
                self.tokenizer = LayoutXLMTokenizer.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese')
            elif self.version == "en":
                print("==========英文版LayoutLMv3==========")
                self.image_processor = LayoutLMv3FeatureExtractor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base', apply_ocr=False, size={"height": self.image_size, "width": self.image_size})
                self.tokenizer = LayoutLMv3Tokenizer.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base')
        elif self.model == 'ErnieLayout':
            print("Model: ErnieLayout")
            self.tokenizer = LayoutXLMTokenizer.from_pretrained(pretrained_model_name_or_path="/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese")
            self.image_processor = ErnieLayoutImageProcessor(apply_ocr=False)
            self.processor = ERNIELayoutProcessor(image_processor=self.image_processor, tokenizer=self.tokenizer)
        else:
            raise NotImplementedError("Only support LayoutLMv3 and ErnieLayout")

    def __len__(self) -> int:
        return self.dataset_length
    
    def get_word_inner_position(self, bbox):
        seq_len, _ = bbox.shape
        content_position_ids = []
        for j in range(seq_len):
            if j==0 or bbox[j].sum()==0 or bbox[j].sum()!= bbox[j-1].sum():
                cur_position = 0
            else:
                cur_position += 1
            content_position_ids.append(cur_position)

        word_position_ids = torch.tensor(np.array(content_position_ids), dtype=torch.long, device=bbox.device)
        return word_position_ids
    
    def __getitem__(self, idx: int):
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels.
        Convert gt data into input_ids (tokenized string)

        Returns:
            input_tensor : preprocessed image
            input_ids : tokenized gt_data
            labels : masked labels (model doesn't need to predict prompt and pad token)
        """
        
        sample = self.dataset[idx]
        image = sample['image']
        words = sample["tokens"] if "tokens" in sample else sample["words"]
        boxes = sample["bboxes"]
        word_labels = sample["ner_tags"]
        
        if self.model == 'LayoutLMv3' or self.model == 'LayoutLMv3EXP':
            encoding = self.tokenizer(words, boxes=boxes, word_labels=word_labels, padding="max_length", truncation=True, return_tensors="pt")
            if len(words) == 0:
                encoding['labels'] = torch.full(encoding['input_ids'].size(), -100)
            if self.with_image:
                image_encoding= self.image_processor(image, return_tensors="pt")
                encoding["pixel_values"] = image_encoding.pixel_values
            if encoding['labels'].shape[-1] != encoding['input_ids'].shape[-1]:
                encoding['labels'] = encoding['labels'][:, :encoding['input_ids'].shape[-1]]
            for key, value in encoding.items():
                encoding[key] = value.squeeze(0)

        elif self.model == 'ErnieLayout' or self.model == 'ErnieLayoutEXP':
            encoding = self.tokenizer(words, boxes=boxes, word_labels=word_labels, padding="max_length", truncation=True, return_tensors="pt")
            if len(words) == 0:
                encoding['labels'] = torch.full(encoding['input_ids'].size(), -100)
            
            if self.with_image:
                image_encoding = self.image_processor(image, return_tensors="pt")
                encoding["pixel_values"] = image_encoding.pixel_values
            for key, value in encoding.items():
                encoding[key] = value.squeeze(0)
        if self.inner_position_ids:
           encoding['position_ids'] = self.get_word_inner_position(encoding['bbox'])
        return encoding


def get_word_inner_position(bbox):
    b, seq_len, _ = bbox.shape

    all_position_ids = []
    for i in range(b):
        content_position_ids = []
        for j in range(seq_len):
            if j==0 or bbox[i][j].sum()==0 or bbox[i][j].sum()!= bbox[i][j-1].sum():
                cur_position = 0
            else:
                cur_position += 1
            content_position_ids.append(cur_position)
        all_position_ids.append(content_position_ids)

    word_position_ids = torch.tensor(np.array(all_position_ids), dtype=torch.long, device=bbox.device)
    return word_position_ids

@dataclass
class DataCollatorForKeyValueExtraction:
    """
    Data collator that will dynamically pad the inputs received, as well as the labels.
    Args:
        tokenizer (:class:`~transformers.PreTrainedTokenizer` or :class:`~transformers.PreTrainedTokenizerFast`):
            The tokenizer used for encoding the data.
        padding (:obj:`bool`, :obj:`str` or :class:`~transformers.file_utils.PaddingStrategy`, `optional`, defaults to :obj:`True`):
            Select a strategy to pad the returned sequences (according to the model's padding side and padding index)
            among:
            * :obj:`True` or :obj:`'longest'`: Pad to the longest sequence in the batch (or no padding if only a single
              sequence if provided).
            * :obj:`'max_length'`: Pad to a maximum length specified with the argument :obj:`max_length` or to the
              maximum acceptable input length for the model if that argument is not provided.
            * :obj:`False` or :obj:`'do_not_pad'` (default): No padding (i.e., can output a batch with sequences of
              different lengths).
        max_length (:obj:`int`, `optional`):
            Maximum length of the returned list and optionally padding length (see above).
        pad_to_multiple_of (:obj:`int`, `optional`):
            If set will pad the sequence to a multiple of the provided value.
            This is especially useful to enable the use of Tensor Cores on NVIDIA hardware with compute capability >=
            7.5 (Volta).
        label_pad_token_id (:obj:`int`, `optional`, defaults to -100):
            The id to use when padding the labels (-100 will be automatically ignore by PyTorch loss functions).
    """
    feature_extractor: LayoutLMv3ImageProcessor
    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: int = -100
    inner_position_ids: bool = False

    def __call__(self, features):
        label_name = "labels"
        labels = [feature[label_name] for feature in features] if label_name in features[0].keys() else None

        has_image_input = "image" in features[0]
        has_bbox_input = "bbox" in features[0]
        if has_image_input:
            try:
                image = self.feature_extractor([feature["image"] for feature in features], return_tensors="pt")['pixel_values']
            except:
                image = self.feature_extractor([torch.tensor(feature["image"]) for feature in features], return_tensors="pt")['pixel_values']
            # image = ImageList.from_tensors([torch.tensor(feature["image"]) for feature in features], 32)
            for feature in features:
                del feature["image"]
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            # Conversion to tensors will fail if we have labels as they are not of the same length yet.
            return_tensors="pt" if labels is None else None,
        )

        # if labels is None:
        #     return batch

        # sequence_length = torch.tensor(batch["input_ids"]).shape[1]
        # padding_side = self.tokenizer.padding_side
        # if padding_side == "right":
        #     batch["labels"] = [label + [self.label_pad_token_id] * (sequence_length - len(label)) for label in labels]
        #     if has_bbox_input:
        #         batch["bbox"] = [bbox + [[0, 0, 0, 0]] * (sequence_length - len(bbox)) for bbox in batch["bbox"]]
        # else:
        #     batch["labels"] = [[self.label_pad_token_id] * (sequence_length - len(label)) + label for label in labels]
        #     if has_bbox_input:
        #         batch["bbox"] = [[[0, 0, 0, 0]] * (sequence_length - len(bbox)) + bbox for bbox in batch["bbox"]]

        batch = {k: torch.tensor(v, dtype=torch.int64) if isinstance(v[0], list) else v for k, v in batch.items()}

        # no image
        if has_image_input:
            batch["pixel_values"] = image
        if self.inner_position_ids:
            batch['position_ids'] = self.get_word_inner_position(batch['bbox'])

        return batch

    def get_word_inner_position(self, bbox):
        b, seq_len, _ = bbox.shape

        all_position_ids = []
        for i in range(b):
            content_position_ids = []
            for j in range(seq_len):
                # cur_position = 0
                if j==0 or bbox[i][j].sum()==0 or bbox[i][j].sum()!= bbox[i][j-1].sum():
                    cur_position = 0
                else:
                    cur_position += 1
                content_position_ids.append(cur_position)
            all_position_ids.append(content_position_ids)

        word_position_ids = torch.tensor(np.array(all_position_ids), dtype=torch.long, device=bbox.device)
        return word_position_ids



def shuffle_line_index(line_bboxes):
    one_line_index = []
    all_line_index = []
    for i in range(len(line_bboxes)):
        if i == 0:
            one_line_index.append(i)
        elif line_bboxes[i] == line_bboxes[i-1]:
            one_line_index.append(i)
        else:
            all_line_index.append(one_line_index)
            one_line_index = [i]

    if len(one_line_index)>0:
        all_line_index.append(one_line_index)
    
    all_line_index = [t+[i] for i, t in enumerate(all_line_index)]
    random.shuffle(all_line_index)

    new_list = [num for sublist in all_line_index for num in sublist[:-1]]
    new_line_idx = [sublist[-1] for sublist in all_line_index]
    return new_list, new_line_idx

class KeyValueExtractionDataset(Dataset):
    def __init__(
        self,
        dataset_name_or_path: str,
        split,
        config,
    ):
        super().__init__()

        self.dataset_name_or_path = dataset_name_or_path
        self.version = config.version
        self.model = config.model
        self.image_size = config.input_size
        self.split = split
        self.task = config.get('task', 'RE')
        self.random_aug = config.get('random_aug', False)

        # load dataset
        if 'XFUND' in dataset_name_or_path.upper():
            self.dataset = load_dataset(dataset_name_or_path, 
                f"xfun.{config.get('xfund_lang', 'zh')}", 
                additional_langs=config.get('additional_langs', None), 
                split=f'{self.split}', 
                cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        else:
            self.dataset = load_dataset(dataset_name_or_path, 
                split=f'{self.split}', 
                cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
        
        # define image_processor and tokenizer
        if self.model == 'LayoutLMv3' or self.model == 'LayoutLMv3EXP':
            print("Model: LayoutLMv3")
            if self.version == "zh":
                print("==========中文版LayoutLMv3==========")
                self.image_processor = LayoutLMv3FeatureExtractor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese', apply_ocr=False, size={"height": self.image_size, "width": self.image_size})
                self.tokenizer = LayoutXLMTokenizer.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese')
            elif self.version == "en":
                print("==========英文版LayoutLMv3==========")
                self.image_processor = LayoutLMv3FeatureExtractor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base', apply_ocr=False, size={"height": self.image_size, "width": self.image_size})
                self.tokenizer = LayoutLMv3Tokenizer.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base')
        elif self.model == 'ErnieLayout' or self.model == 'LayoutXLM':
            print("==========ErnieLayout==========")
            self.tokenizer = LayoutXLMTokenizer.from_pretrained("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese")
            self.image_processor = ErnieLayoutImageProcessor(apply_ocr=False)
            self.processor = ERNIELayoutProcessor(image_processor=self.image_processor, tokenizer=self.tokenizer)
        else:
            raise NotImplementedError("Only support LayoutLMv3 and ErnieLayout")
        
        # define collator
        self.collator = DataCollatorForKeyValueExtraction(
            self.image_processor, self.tokenizer, padding="max_length",
            max_length=512, pad_to_multiple_of=8,
            inner_position_ids=config.get('inner_position_ids', False))
    
    def __len__(self) -> int:
        return len(self.dataset)

    def aug(self, sample):
        try:
            # ['input_ids', 'bbox', 'labels', 'image', 'entities', 'relations']
            new_list, new_line_idx = shuffle_line_index(sample['bbox'])
            # print(new_list)
            # print(new_line_idx)
            new_line_dict = {t:i for i,t in enumerate(new_line_idx)}

            new_input_ids = [sample['input_ids'][i] for i in new_list]
            new_bbox = [sample['bbox'][i] for i in new_list]
            new_labels = [sample['labels'][i] for i in new_list]

            cumsum_list = [0]
            for i in range(1, len(new_bbox)):
                if new_bbox[i]!=new_bbox[i-1]:
                    cumsum_list.append(i)
            cumsum_list.append(len(new_bbox))

            assert len(cumsum_list)-1 == len(new_line_idx)

            new_relations_head = [new_line_dict[t] for t in sample['relations']['head'] ]
            new_relations_tail = [new_line_dict[t] for t in sample['relations']['tail'] ]

            # print(len(sample['entities']['label']), len(new_line_idx), max(new_line_idx))
            new_entities_label = [sample['entities']['label'][i] for i in new_line_idx  ]
            new_entities_start = cumsum_list[:-1]
            new_entities_end = cumsum_list[1:]
        

            sample['input_ids'] = new_input_ids
            sample['bbox'] = new_bbox
            sample['labels'] = new_labels
            sample['entities'] = {
                'start': new_entities_start,
                'end': new_entities_end,
                'label': new_entities_label
            }

            sample['relations'] = {
                'head': new_relations_head,
                'tail': new_relations_tail,
            }
        except:
            print('error aug')
        return sample


    def __getitem__(self, idx: int):
        """
        Load image from image_path of given dataset_path and convert into input_tensor and labels.
        Convert gt data into input_ids (tokenized string)

        Returns:
            input_tensor : preprocessed image
            input_ids : tokenized gt_data
            labels : masked labels (model doesn't need to predict prompt and pad token)
        """
        sample = self.dataset[idx]
        sample.pop('id')

        if self.random_aug and random.uniform(0,1)>0.5:
            sample = self.aug(sample)
        if self.task == 'SER':
            sample.pop('entities')
            sample.pop('relations')
        return sample

        
if __name__=='__main__':
    dataset = RelationExtractionDataset(
        dataset_name_or_path="/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/RE/dataset/xfund.py",
        model='ErnieLayout',
        split=f'train',
        image_size=224,
        version="zh"
    )
    sample = dataset[0]
    print(sample)
    breakpoint()