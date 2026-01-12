from typing import Dict, Optional, List
import torch.nn as nn
import os
from transformers import LayoutLMv3TokenizerFast, LayoutLMv3Tokenizer, LayoutLMv3FeatureExtractor, LayoutLMv3Processor
from dataclasses import dataclass
from PIL import Image
import torch
import cv2
import numpy as np
import math
import random
import sys
sys.path.insert(0,'./')
from src.utils import bbox_string, check_msr_bbox
import time 

def get_subword_start_end(word_start, word_end, subword_idx2word_idx, sequence_ids):
    ## find the separator between the questions and the text
    start_of_context = -1
    for i in range(len(sequence_ids)):
        if sequence_ids[i] == 1:
            start_of_context = i
            break
    num_question_tokens = start_of_context
    assert start_of_context != -1, "Could not find the start of the context"
    subword_start = -1
    subword_end = -1
    for i in range(start_of_context, len(subword_idx2word_idx)):
        if word_start == subword_idx2word_idx[i] and subword_start == -1:
            subword_start = i
        if word_end == subword_idx2word_idx[i]:
            subword_end = i
    return subword_start, subword_end, num_question_tokens



def get_word_inner_position(subword_idx2word_idx, sequence_ids):
    start_of_context = -1
    for i in range(len(sequence_ids)):
        if sequence_ids[i] == 1:
            start_of_context = i
            break
            
    num_question_tokens = start_of_context
    assert start_of_context != -1, "Could not find the start of the context"
    
    question_position_ids = list(range(num_question_tokens))
    
    content_position_ids = []
    for i in range(start_of_context, len(subword_idx2word_idx)):
        if i==0 or subword_idx2word_idx[i]!=subword_idx2word_idx[i-1]:
            cur_position = 0
        else:
            cur_position += 1
        content_position_ids.append(cur_position)
    
    word_position_ids = question_position_ids + content_position_ids
    return word_position_ids

# def judge_line_start_end(bboxes):
#     for i, bbox in enumerate(bboxes):
#         if i==0 or i==len(bboxes)-1:
#             se_flags.append(1)
#         else:
#             if bbox[i][1] == bbox[i+1][1] and bbox[i][3] == bbox[i+1][3] and
#                bbox[i][1] == bbox[i-1][1] and bbox[i][3] == bbox[i-1][3]:
#                 se_flags.append(0)
#             else:
#                 se_flags.append(1)
#     return se_flags




"""
handling the out of maximum length reference:
https://github.com/huggingface/notebooks/blob/main/examples/question_answering.ipynb
"""

def tokenize_docvqa(examples,
                    tokenizer: LayoutLMv3TokenizerFast,
                    img_dir: Dict[str, str],
                    add_metadata: bool = True,
                    use_msr_ocr: bool = False,
                    use_generation: bool = False,
                    doc_stride: int = 128,
                    input_max_length: int = 512,
                    ignore_unmatched_answer_span_during_train: bool = True): ## doc stride for sliding window, if 0, means no sliding window.

    features = {"input_ids": [], "image":[], "bbox":[], "start_positions": [], "end_positions":[], "word_inner_position_ids":[], "metadata": []}
    current_split = examples["data_split"][0]
    if use_generation:
        features["labels"] = []
    for idx, (question, image_path, words, layout) in enumerate(zip(examples["question"], examples["image"], examples["words"], examples["layout"])):
        current_metadata = {}
        file = os.path.join(img_dir[examples["data_split"][idx]], image_path)
        # img = Image.open(file).convert("RGB")
        answer_list = examples["processed_answers"][idx] if "processed_answers" in examples else []
        original_answer = examples["original_answer"][idx] if "original_answer" in examples else []
        # image_id = f"{examples['ucsf_document_id'][idx]}_{examples['ucsf_document_page_no'][idx]}"
        if len(words) == 0 and current_split == "train":
            continue
        return_overflowing_tokens = doc_stride>0
        tokenized_res = tokenizer.encode_plus(text=question, text_pair=words, boxes=layout, add_special_tokens=True,
                                              max_length=input_max_length, truncation="only_second", # 512
                                              return_offsets_mapping=True, stride=doc_stride,
                                              return_overflowing_tokens=return_overflowing_tokens)
        # sample_mapping = tokenized_res.pop("overflow_to_sample_mapping")
        offset_mapping = tokenized_res.pop("offset_mapping")
        if not return_overflowing_tokens:
            offset_mapping = [offset_mapping]

        if use_generation:
            dummy_boxes = [[[0,0,0,0]] for _ in range(len(original_answer))]
            answer_ids = tokenizer.batch_encode_plus([[ans] for ans in original_answer], boxes = dummy_boxes,
                                                     add_special_tokens=True, max_length=100, truncation="longest_first")["input_ids"]
        else:
            answer_ids = [[0] for _ in range(len(original_answer))]
        if not use_msr_ocr:
            img = cv2.imread(file)
            height, width = img.shape[:2]

        for stride_idx, offsets in enumerate(offset_mapping):
            input_ids = tokenized_res["input_ids"][stride_idx] if return_overflowing_tokens else tokenized_res["input_ids"]
            bboxes = tokenized_res["bbox"][stride_idx] if return_overflowing_tokens else tokenized_res["bbox"]
            subword_idx2word_idx = tokenized_res.encodings[stride_idx].word_ids # 获取input_ids对应的word_ids
            sequence_ids = tokenized_res.encodings[stride_idx].sequence_ids

            word_inner_position_ids = get_word_inner_position(subword_idx2word_idx, sequence_ids)
            if current_split == "train":
                # for training, we treat instances with multiple answers as multiple instances
                # answer_list, answer_ids = [answer_list[0]], [answer_ids[0]]
                for answer, label_ids in zip(answer_list, answer_ids):
                    if not use_generation:
                        if answer["start_word_position"] == -1:
                            subword_start = 0 ## just use the CLS
                            subword_end = 0
                            num_question_tokens = 0
                            if ignore_unmatched_answer_span_during_train:
                                continue
                        else:
                            subword_start, subword_end, num_question_tokens = get_subword_start_end(answer["start_word_position"], answer["end_word_position"], subword_idx2word_idx, sequence_ids)
                            if subword_start == -1:
                                subword_start = 0  ## just use the CLS
                                subword_end = 0
                                if ignore_unmatched_answer_span_during_train:
                                    continue
                            if subword_end == -1:
                                ## that means the end position is out of maximum boundary
                                ## last is </s>, second last
                                # subword_end = 511 - 1
                                subword_end = input_max_length - 1 - 1
                    else:
                        features["labels"].append(label_ids)
                        subword_start = -1  ## useless as in generation
                        subword_end = -1
                        num_question_tokens = 0

                    features["image"].append(file)
                    features["input_ids"].append(input_ids)
                    boxes_norms = []
                    for box in bboxes:
                        box_norm = check_msr_bbox(box) if use_msr_ocr else bbox_string([box[0], box[1], box[2], box[3]], width, height)
                        boxes_norms.append(box_norm)
                    features["bbox"].append(boxes_norms)
                    features["start_positions"].append(subword_start)
                    features["end_positions"].append(subword_end)
                    features["word_inner_position_ids"].append(word_inner_position_ids)
                    current_metadata["original_answer"] = original_answer
                    current_metadata["question"] = question
                    current_metadata["num_question_tokens"] = num_question_tokens ## only used in testing.
                    current_metadata["words"] = words
                    current_metadata["subword_idx2word_idx"] = subword_idx2word_idx
                    current_metadata["questionId"] = examples["questionId"][idx]
                    current_metadata["data_split"] = examples["data_split"][idx]
                    features["metadata"].append(current_metadata)
                    if not add_metadata:
                        features.pop("metadata")
            else:
                # for validation and test, we treat instances with multiple answers as one instance
                # we just use the first one, and put all the others in the "metadata" field
                subword_start, subword_end = -1, -1
                for i in range(len(sequence_ids)):
                    if sequence_ids[i] == 1:
                        num_question_tokens = i
                        break
                if use_generation:
                    features["labels"].append(answer_ids[0])
                features["image"].append(file)
                features["input_ids"].append(input_ids)
                boxes_norms = []
                for box in bboxes:
                    box_norm = check_msr_bbox(box) if use_msr_ocr else bbox_string([box[0], box[1], box[2], box[3]], width, height)
                    boxes_norms.append(box_norm)
                features["bbox"].append(boxes_norms)
                features["start_positions"].append(subword_start)
                features["end_positions"].append(subword_end)
                features["word_inner_position_ids"].append(word_inner_position_ids)
                current_metadata["original_answer"] = original_answer
                current_metadata["question"] = question
                current_metadata["num_question_tokens"] = num_question_tokens
                current_metadata["words"] = words
                current_metadata["subword_idx2word_idx"] = subword_idx2word_idx
                current_metadata["questionId"] = examples["questionId"][idx]
                current_metadata["data_split"] = examples["data_split"][idx]
                features["metadata"].append(current_metadata)
                if not add_metadata:
                    features.pop("metadata")
    return features


def tokenize_squad(examples,
                    tokenizer: LayoutLMv3TokenizerFast,
                    add_metadata: bool = True,
                    use_msr_ocr: bool = False,
                    use_generation: bool = False,
                    doc_stride: int = 128,
                    input_max_length: int = 512,
                    ignore_unmatched_answer_span_during_train: bool = True): ## doc stride for sliding window, if 0, means no sliding window.

    features = {"input_ids": [],  "bbox":[], "start_positions": [], "end_positions":[],  "metadata": []}
    if use_generation:
        features["labels"] = []
    for idx, (question, context, answers) in enumerate(zip(examples["question"], examples["context"], examples["answers"])):
        current_metadata = {}

        words = context.split(' ')
        layout = [[0,0,0,0]]*len(words)

        original_answer = answers['text']
        
        if len(words) == 0 :
            continue
        return_overflowing_tokens = doc_stride>0
        tokenized_res = tokenizer.encode_plus(text=question, text_pair=words, boxes=layout, add_special_tokens=True,
                                              max_length=input_max_length, truncation="only_second", # 512
                                              return_offsets_mapping=True, stride=doc_stride,
                                              return_overflowing_tokens=return_overflowing_tokens)
        # sample_mapping = tokenized_res.pop("overflow_to_sample_mapping")
        offset_mapping = tokenized_res.pop("offset_mapping")
        if not return_overflowing_tokens:
            offset_mapping = [offset_mapping]

        if use_generation:
            dummy_boxes = [[[0,0,0,0]] for _ in range(len(original_answer))]
            answer_ids = tokenizer.batch_encode_plus([[ans] for ans in original_answer], boxes = dummy_boxes,
                                                     add_special_tokens=True, max_length=100, truncation="longest_first")["input_ids"]
        else:
            answer_ids = [[0] for _ in range(len(original_answer))]

        for stride_idx, offsets in enumerate(offset_mapping):
            input_ids = tokenized_res["input_ids"][stride_idx] if return_overflowing_tokens else tokenized_res["input_ids"]
            bboxes = tokenized_res["bbox"][stride_idx] if return_overflowing_tokens else tokenized_res["bbox"]
            subword_idx2word_idx = tokenized_res.encodings[stride_idx].word_ids # 获取input_ids对应的word_ids
            sequence_ids = tokenized_res.encodings[stride_idx].sequence_ids
            
            subword_start, subword_end = -1, -1
            for i in range(len(sequence_ids)):
                if sequence_ids[i] == 1:
                    num_question_tokens = i
                    break
            features["labels"].append(answer_ids[0])
            features["input_ids"].append(input_ids)
            boxes_norms = bboxes
            features["bbox"].append(boxes_norms)
            features["start_positions"].append(subword_start)
            features["end_positions"].append(subword_end)
            current_metadata["original_answer"] = original_answer
            current_metadata["question"] = question
            current_metadata["num_question_tokens"] = num_question_tokens
            current_metadata["words"] = words
            current_metadata["subword_idx2word_idx"] = subword_idx2word_idx
            current_metadata["questionId"] = examples["id"][idx]
            features["metadata"].append(current_metadata)
            if not add_metadata:
                features.pop("metadata")
    return features

def tokenize_pretrain(examples, 
                        tokenizer, 
                        input_max_length=512,
                        augmentation=False):
        # import pdb;pdb.set_trace()
        print('start to tokenizer...')

        tmp_boxes = [ [[0,0,0,0]]*len(t) for t in examples['words']]
        tokenized_inputs = tokenizer(
            examples['words'],
            boxes=tmp_boxes, # Fixme
            padding=False,
            truncation=True,
            max_length=input_max_length,
            return_overflowing_tokens=False,
            return_attention_mask=False,
        )
        # is_split_into_words=True,

        bboxes = []
        images = []
        aligned_patches=[]
        aligned_patch_tokens=[]
        word_start_markers=[]
        line_start_markers=[]
        patch_tokens=[]
        patch_highres_tokens=[]
        word_inner_position_ids = []

        all_relative_positions = []
        all_relative_flags = []

        all_group_ids = []

        for batch_index in range(len(tokenized_inputs["input_ids"])):
            word_ids = tokenized_inputs.word_ids(batch_index=batch_index)

            bbox = examples["line_bboxes"][batch_index]

            aligned_patch=examples["aligned_patches"][batch_index]
            aligned_patch_token=examples["aligned_patch_tokens"][batch_index]
            if 'group_ids' in examples:
                group_ids=examples["group_ids"][batch_index]
            else:
                group_ids = [-1]*len(bbox)

            previous_word_idx = None
            bbox_inputs = []
            aligned_patch_inputs=[]
            aligned_patch_token_inputs=[]
            word_start_marker=[]
            line_start_marker=[]
            word_inner_position_id = []

            group_ids_inputs = []

            line_start_end_marker = []
            
            for word_idx in word_ids:
                if word_idx is None:
                    bbox_inputs.append([0, 0, 0, 0])
                    aligned_patch_inputs.append(-100)
                    aligned_patch_token_inputs.append(-100)
                    word_start_marker.append(-100)
                    group_ids_inputs.append(-1)
                    # cur_position_id = 0
                # We set the label for the first token of each word.
                elif word_idx != previous_word_idx:
                    bbox_inputs.append(bbox[word_idx])
                    aligned_patch_inputs.append(aligned_patch[word_idx])
                    aligned_patch_token_inputs.append(aligned_patch_token[word_idx])
                    group_ids_inputs.append(group_ids[word_idx])
                    word_start_marker.append(1)
                    # cur_position_id = 0
                # For the other tokens in a word, we set the label to either the current label or -100, depending on
                # the label_all_tokens flag.
                else:
                    bbox_inputs.append(bbox[word_idx])
                    aligned_patch_inputs.append(aligned_patch[word_idx])
                    aligned_patch_token_inputs.append(aligned_patch_token[word_idx])
                    group_ids_inputs.append(group_ids[word_idx])
                    word_start_marker.append(0)
                    # cur_position_id += 1

                if bbox_inputs[-1] == [0,0,0,0]:
                    line_start_marker.append(-100)
                    cur_position_id = 0
                elif bbox_inputs[-1] == bbox_inputs[-2]:
                    line_start_marker.append(0)
                    cur_position_id += 1
                else:
                    cur_position_id = 0
                    line_start_marker.append(1)

                
                previous_word_idx = word_idx
                word_inner_position_id.append(cur_position_id)

            patch_token=examples['patch_tokens'][batch_index]
            bboxes.append(bbox_inputs)
            aligned_patches.append(aligned_patch_inputs)
            aligned_patch_tokens.append(aligned_patch_token_inputs)
            word_start_markers.append(word_start_marker)
            line_start_markers.append(line_start_marker)
            patch_tokens.append(patch_token)
            word_inner_position_ids.append(word_inner_position_id)
            all_group_ids.append(group_ids_inputs)

            ipath = examples["image_path"][batch_index]
            images.append(ipath)

            if 'highres_patch_tokens' in examples:
                patch_highres_tokens.append(examples['highres_patch_tokens'][batch_index])

            if 1:
                tmp_bboxes = np.array(bbox_inputs)
                line_start = np.array(line_start_marker)

                valid_bboxes = tmp_bboxes[line_start==1]
                n = len(valid_bboxes)

                # 相对位置
                relative_positions = -np.ones((n,n))*100
                for i in range(n):
                    for j in range(n):
                        relative_positions[i,j] = get_relative_position(valid_bboxes[i], valid_bboxes[j])
                # 距离
                relative_dists = -np.ones((n,n))*100
                for i in range(n):
                    for j in range(n):
                        dist = get_relative_dist(valid_bboxes[i], valid_bboxes[j])
                        relative_dists[i,j] = dist
                # 创建标志矩阵
                flag_matrix = np.zeros((n,n))
                for i in range(8):
                    dist_i = np.where(relative_positions==i, relative_dists, 1e+9)
                    min_indices = np.argmin(dist_i, axis=1)
                    flag_matrix[np.arange(n), min_indices] = 1
                flag_matrix[:,0] = -100

                relative_positions = relative_positions.reshape(-1).tolist()
                flag_matrix = flag_matrix.reshape(-1).tolist()

                all_relative_positions.append(relative_positions)
                all_relative_flags.append(flag_matrix)


        tokenized_inputs["bbox"] = bboxes
        tokenized_inputs['aligned_patch']=aligned_patches
        tokenized_inputs['aligned_patch_token'] = aligned_patch_tokens
        tokenized_inputs['word_start_marker'] = word_start_markers
        tokenized_inputs['line_start_marker'] = line_start_markers
        tokenized_inputs['patch_token'] = patch_tokens
        tokenized_inputs["image"] = images
        tokenized_inputs["word_inner_position_ids"] = word_inner_position_ids

        tokenized_inputs["relative_positions"] = all_relative_positions
        tokenized_inputs["flag_matrix"] = all_relative_flags

        

        if 'group_ids' in examples:
            tokenized_inputs["group_ids"] = all_group_ids

        if 'highres_patch_tokens' in examples:
            tokenized_inputs['patch_highres_tokens'] = patch_highres_tokens

        return tokenized_inputs


@dataclass
class DocVQACollator:
    tokenizer: LayoutLMv3TokenizerFast
    feature_extractor: LayoutLMv3FeatureExtractor
    pretrained_model_name: str
    padding: bool = True
    model: Optional[nn.Module] = None

    def __call__(self, batch: List):
        labels = [feature["labels"] for feature in batch] if "labels" in batch[0].keys() else None
        if labels is not None:
            max_label_length = max(len(l) for l in labels)
            for feature in batch:
                remainder = [self.tokenizer.pad_token_id] * (max_label_length - len(feature["labels"]))
                feature["label_ids"] = feature["labels"] + remainder
                # print(feature["labels"])
                feature.pop("labels")

        for feature in batch:
            if "image" in feature:
                image = Image.open(feature["image"]).convert("RGB")
                vis_features = self.feature_extractor(images=image, return_tensors='np')["pixel_values"][0]
                if "layoutlmv2" in self.pretrained_model_name:
                    feature["image"] = vis_features.tolist()
                else:
                    feature['pixel_values'] = vis_features.tolist()
                    if 'image' in feature:
                        feature.pop('image')

                # noimage train
                # if 'pixel_values' in feature:
                #     feature.pop('pixel_values')
                # if 'image' in feature:
                #     feature.pop('image')

        word_inner_position_ids = [feature.pop('word_inner_position_ids') for feature in batch]

        batch = self.tokenizer.pad(
            batch,
            padding=self.padding,
            pad_to_multiple_of=None,
            return_tensors="pt",
            return_attention_mask=True
        )

        # 是否去除 position_id 
        seq_len = batch['input_ids'].shape[1]
        no_position_id = True
        if no_position_id:
            word_inner_position_ids = [t + [0]* (seq_len-len(t)) for t in word_inner_position_ids]
            batch['position_ids'] = torch.tensor(np.array(word_inner_position_ids), dtype=torch.long, device=batch['input_ids'].device)
            # batch['position_ids'] = torch.zeros(batch['input_ids'].shape, dtype=torch.long, device=batch['input_ids'].device)
            

         # prepare decoder_input_ids
        if self.model is not None and hasattr(self.model, "prepare_decoder_input_ids_from_labels"):
            batch.pop("start_positions")
            batch.pop("end_positions")
            if "label_ids" in batch:
                decoder_input_ids = self.model.prepare_decoder_input_ids_from_labels(labels=batch["label_ids"])
                batch["decoder_input_ids"] = decoder_input_ids
                ## for validation, we don't have "labels
        if "label_ids" in batch:
            ## layoutlmv3 tokenizer issue, they don't allow "labels" key as a list..so we did a small trick
            batch["labels"] = batch.pop("label_ids")
        return batch



class MaskingGenerator:
    def __init__(
            self, input_size, num_masking_patches, min_num_patches=4, max_num_patches=None,
            min_aspect=0.3, max_aspect=None):
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.height, self.width = input_size

        self.num_patches = self.height * self.width
        self.num_masking_patches = num_masking_patches

        self.min_num_patches = min_num_patches
        self.max_num_patches = num_masking_patches if max_num_patches is None else max_num_patches

        max_aspect = max_aspect or 1 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def __repr__(self):
        repr_str = "Generator(%d, %d -> [%d ~ %d], max = %d, %.3f ~ %.3f)" % (
            self.height, self.width, self.min_num_patches, self.max_num_patches,
            self.num_masking_patches, self.log_aspect_ratio[0], self.log_aspect_ratio[1])
        return repr_str

    def get_shape(self):
        return self.height, self.width

    def _mask(self, mask, max_mask_patches):
        delta = 0
        for attempt in range(10):
            target_area = random.uniform(self.min_num_patches, max_mask_patches)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < self.width and h < self.height:
                top = random.randint(0, self.height - h)
                left = random.randint(0, self.width - w)

                num_masked = mask[top: top + h, left: left + w].sum()
                # Overlap
                if 0 < h * w - num_masked <= max_mask_patches:
                    for i in range(top, top + h):
                        for j in range(left, left + w):
                            if mask[i, j] == 0:
                                mask[i, j] = 1
                                delta += 1

                if delta > 0:
                    break
        return delta

    def __call__(self):
        mask = np.zeros(shape=self.get_shape(), dtype=np.int32)
        mask_count = 0
        while mask_count < self.num_masking_patches:
            max_mask_patches = self.num_masking_patches - mask_count
            max_mask_patches = min(max_mask_patches, self.max_num_patches)

            delta = self._mask(mask, max_mask_patches)
            if delta == 0:
                break
            else:
                mask_count += delta

        # maintain a fix number {self.num_masking_patches}
        if mask_count > self.num_masking_patches:
            delta = mask_count - self.num_masking_patches
            mask_x, mask_y = mask.nonzero()
            to_vis = np.random.choice(mask_x.shape[0], delta, replace=False)
            mask[mask_x[to_vis], mask_y[to_vis]] = 0

        elif mask_count < self.num_masking_patches:
            delta = self.num_masking_patches - mask_count
            mask_x, mask_y = (mask == 0).nonzero()
            to_mask = np.random.choice(mask_x.shape[0], delta, replace=False)
            mask[mask_x[to_mask], mask_y[to_mask]] = 1

        assert mask.sum() == self.num_masking_patches, f"mask: {mask}, mask count {mask.sum()}"

        return mask


@dataclass
class ReconstructCollator:
    tokenizer: LayoutLMv3TokenizerFast
    feature_extractor: LayoutLMv3FeatureExtractor
    pretrained_model_name: str
    padding: bool = True
    model: Optional[nn.Module]= None
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: Optional[int] = -100

    image_mask_generator=None

    def compute_cxcy(self, batch):
        bbox = batch['bbox']
        cx = torch.clip((bbox[:, :, 0] + bbox[:, :, 2])/2, 0, 1000)
        cy = torch.clip((bbox[:, :, 3] + bbox[:, :, 1])/2, 0, 1000)
        cx = cx / 1000 # 0 ~ 1
        cy = cy / 1000 # 0 ~ 1
        cxy = torch.concat([cx[:,:,None], cy[:,:,None]], dim=-1) # (b,seq,2)

        cxy = torch.round(cxy, decimals=3) # !!! 预测的时候同样只保留三位小数
        return cxy

    def __call__(self, features):

        images = None
        for feature in features:
            if "image" in feature:
                image = Image.open(feature["image"]).convert("RGB")
                vis_features = self.feature_extractor(images=image, return_tensors='np')["pixel_values"][0]
                feature['pixel_values'] = vis_features.tolist()
                if 'image' in feature:
                    feature.pop('image')
        
        if "pixel_values" in features[0]:
            image = np.array(features[0]['pixel_values'])
            # images = torch.stack([torch.tensor(d["pixel_values"]) for d in features])
            IMAGE_LEN = int(image.shape[-1] / 16) * int(image.shape[-1] / 16) + 1

        

        patch_tokens=torch.stack([torch.tensor(d.pop("patch_token")) for d in features])

        word_inner_position_ids = [feature.pop('word_inner_position_ids') for feature in features]

        if 'group_ids' in features[0]:
            group_ids = [feature.pop('group_ids') for feature in features]
        else:
            group_ids = None

        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            # Conversion to tensors will fail if we have labels as they are not of the same length yet.
            return_tensors=None,
            return_attention_mask=True,
        )

        has_bbox_input = "bbox" in features[0]
        has_aligned_patch="aligned_patch" in features[0]
        has_aligned_patch_token = "aligned_patch_token" in features[0]
        has_word_start_marker = "word_start_marker" in features[0]
        sequence_length = torch.tensor(batch["input_ids"]).shape[1]
        if has_bbox_input:
            batch["bbox"] = [bbox + [[0, 0, 0, 0]] * (sequence_length - len(bbox)) for bbox in batch["bbox"]]
        if has_aligned_patch:
            batch["aligned_patch"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch"]]
        if has_aligned_patch_token:
            batch["aligned_patch_token"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch_token"]]
        if has_word_start_marker:
            batch["word_start_marker"] = [x + [-100] * (sequence_length - len(x)) for x in batch["word_start_marker"]]

        batch = {k: torch.tensor(v, dtype=torch.int64) if isinstance(v[0], list) and k!='pixel_values' else v for k, v in batch.items()}
        batch['pixel_values'] = torch.tensor(batch['pixel_values'])

        mask_padding_len_mlm = IMAGE_LEN
        batch_size = batch['input_ids'].shape[0]
        
        labels_mlm = batch['input_ids']

        labels_cxy = self.compute_cxcy(batch)
        no_img = True
        if no_img:
            batch.pop('pixel_values')
            active_labels_cxy = labels_cxy
        else:
            active_labels_cxy = torch.cat( (labels_cxy, torch.full((batch_size, mask_padding_len_mlm, 2), 0) ), dim=1)

        batch['labels_reconstruct_cxy'] = active_labels_cxy


        # mask position
        # labels_cxy = self.mask_position(batch, unmasked_token_indices)
        # active_labels_cxy = torch.cat( (labels_cxy, torch.full((batch_size, mask_padding_len_mlm, 2), 0) ), dim=1) 
        # batch['labels_cxy'] = active_labels_cxy


        active_labels_mlm = torch.cat( (labels_mlm, torch.full((batch_size, mask_padding_len_mlm), -100) ),dim=1)
        # active_labels_mim = torch.cat( (torch.full((batch_size, mask_padding_len_mim), -100), labels_mim ) , dim=1)

        # batch['labels_mlm'] = active_labels_mlm.view(-1)
        # batch['labels_mim'] = active_labels_mim.view(-1)
        # batch['labels_wpa'] = active_labels_wpa.view(-1)
        # batch['labels'] = torch.cat([active_labels_mlm, active_labels_mim, active_labels_wpa], dim=1)
        # batch['labels'] = torch.cat([active_labels_mlm], dim=1)
        # batch['mask_patch'] = masked_patch_indices

        # TODO: 通过参数控制
        # 是否去除 position_id 
        # no_position_id = True
        # # if no_position_id and random.uniform(0,1)>0.5:
        # if no_position_id :
        #     word_inner_position_ids = [t + [0]* (sequence_length-len(t)) for t in word_inner_position_ids]
        #     batch['position_ids'] = torch.tensor(np.array(word_inner_position_ids), dtype=torch.long, device=batch['input_ids'].device)
        #     # batch['position_ids'] = torch.zeros(batch['input_ids'].shape, dtype=torch.long, device=batch['input_ids'].device)
        
        # if group_ids is not None:
        #     group_ids = [t + [-1]* (sequence_length-len(t)) for t in group_ids]
        #     batch['label_groupids'] = torch.tensor(np.array(group_ids), dtype=torch.long, device=batch['input_ids'].device)

        aligned_path = batch.pop("aligned_patch")
        aligned_patch_token=batch.pop("aligned_patch_token")
        word_start_marker=batch.pop('word_start_marker')
        if 'patch_highres_tokens' in batch:
            batch.pop('patch_highres_tokens')

        return batch


def calculate_overlap_area(b1, b2):
    # 计算两个矩形的重叠面积
    x_overlap = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    y_overlap = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    overlap_area = x_overlap * y_overlap
    return overlap_area

def get_relative_position(bbox1, bbox2):
    # 判断b2相对于b1的位置
    x1, y1, x2, y2 = bbox1
    a1, b1, a2, b2 = bbox2
    
    regions = {
        8: [x1, y1, x2, y2],    # 'overlap'
        0: [x1, 0, x2, y1],  # 'up'
        1: [x1, y2, x2, 1000], # 'down'
        2: [0, y1, x1, y2],    # 'left'
        3: [x2, y1, 1000, y2], # 'right'
        4: [0, 0, x1, y1],     # 'leftup'
        5: [0, y2, x1, 1000],  # 'leftdown'
        6: [x2, 0, 1000, y1],  # 'rightup'
        7: [x2, y2, 1000, 1000], # 'rightdown'
    }

    max_overlap_area = 0
    max_region = 8

    for region, coords in regions.items():
        overlap_area = calculate_overlap_area(coords, bbox2)
        if overlap_area > max_overlap_area:
            max_overlap_area = overlap_area
            max_region = region

    return max_region

import math
def get_relative_dist(bbox1, bbox2):
    x1, y1, x2, y2 = bbox1
    a1, b1, a2, b2 = bbox2
    cx1, cy1 = (x1 + x2)//2, (y1+y2)//2
    cx2, cy2 = (a1 + a2)//2, (b1+b2)//2
    dist = math.sqrt((cx1-cx2)*(cx1-cx2) + (cy1-cy2)*(cy1-cy2))
    return dist

@dataclass
class PretrainingCollator:
    tokenizer: LayoutLMv3TokenizerFast
    feature_extractor: LayoutLMv3FeatureExtractor
    pretrained_model_name: str
    padding: bool = True
    model: Optional[nn.Module]= None
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: Optional[int] = -100

    image_mask_generator=None

    def __call__(self, features):

        images = None
        for feature in features:
            if "image" in feature:
                image = Image.open(feature["image"]).convert("RGB")
                vis_features = self.feature_extractor(images=image, return_tensors='np')["pixel_values"][0]
                feature['pixel_values'] = vis_features.tolist()
                if 'image' in feature:
                    feature.pop('image')
        
        if "pixel_values" in features[0]:
            image = np.array(features[0]['pixel_values'])
            # images = torch.stack([torch.tensor(d["pixel_values"]) for d in features])
            IMAGE_LEN = int(image.shape[-1] / 16) * int(image.shape[-1] / 16) + 1

        patch_tokens=torch.stack([torch.tensor(d.pop("patch_token")) for d in features])

        word_inner_position_ids = [feature.pop('word_inner_position_ids') for feature in features]

        if 'group_ids' in features[0]:
            group_ids = [feature.pop('group_ids') for feature in features]
        else:
            group_ids = None

        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            # Conversion to tensors will fail if we have labels as they are not of the same length yet.
            return_tensors=None,
            return_attention_mask=True,
        )

        has_bbox_input = "bbox" in features[0]
        has_aligned_patch="aligned_patch" in features[0]
        has_aligned_patch_token = "aligned_patch_token" in features[0]
        has_word_start_marker = "word_start_marker" in features[0]
        has_line_start_marker = "line_start_marker" in features[0]
        sequence_length = torch.tensor(batch["input_ids"]).shape[1]
        if has_bbox_input:
            batch["bbox"] = [bbox + [[0, 0, 0, 0]] * (sequence_length - len(bbox)) for bbox in batch["bbox"]]
        if has_aligned_patch:
            batch["aligned_patch"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch"]]
        if has_aligned_patch_token:
            batch["aligned_patch_token"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch_token"]]
        if has_word_start_marker:
            batch["word_start_marker"] = [x + [-100] * (sequence_length - len(x)) for x in batch["word_start_marker"]]
        if has_line_start_marker:
            batch["line_start_marker"] = [x + [-100] * (sequence_length - len(x)) for x in batch["line_start_marker"]]

        # relative_position_labels, relative_flag_labels = self.compute_relation(batch)
        relative_position_labels, relative_flag_labels = self.compute_relation_fast(batch)
        if 'relative_positions' in batch:
            batch.pop('relative_positions')
        if 'flag_matrix' in batch:
            batch.pop('flag_matrix')

        batch['labels_relative_position'] = relative_position_labels
        batch['labels_relative_flag'] = relative_flag_labels

        batch = {k: torch.tensor(v, dtype=torch.int64) if isinstance(v[0], list) and k!='pixel_values' else v for k, v in batch.items()}
        batch['pixel_values'] = torch.tensor(batch['pixel_values'])
        inputs_text, labels_mlm, masked_token_indices, unmasked_token_indices = self.mask_text(batch)
        masked_patch_indices = self.mask_image(batch)
        labels_mim = masked_patch_indices * patch_tokens
        labels_mim = torch.where(labels_mim == 0, -100, labels_mim)
        tmp = torch.where(batch['aligned_patch']==-100, 0, batch['aligned_patch'])
        batch_size = tmp.shape[0]
        aligned_patch_mask_info = torch.gather(masked_patch_indices, 1,
                                               tmp)
        labels_wpa = unmasked_token_indices * (1 - aligned_patch_mask_info)
        labels_wpa = labels_wpa.type(torch.int64)
        labels_wpa = torch.where(unmasked_token_indices == 0, -100, labels_wpa)
        mask_padding_len_mlm = IMAGE_LEN
        mask_padding_len_mim = labels_mlm.shape[1]+1 # +1 for image_cls_token
        mask_padding_len_wpa = IMAGE_LEN
    

        

        # batch['line_start_marker'] 


        # mask position
        # labels_cxy = self.mask_position(batch, unmasked_token_indices)
        # active_labels_cxy = torch.cat( (labels_cxy, torch.full((batch_size, mask_padding_len_mlm, 2), 0) ), dim=1) 
        # batch['labels_cxy'] = active_labels_cxy


        active_labels_mlm = torch.cat( (labels_mlm, torch.full((batch_size, mask_padding_len_mlm), -100) ),dim=1)
        active_labels_mim = torch.cat( (torch.full((batch_size, mask_padding_len_mim), -100), labels_mim ) , dim=1)
        active_labels_wpa = torch.cat( (labels_wpa, torch.full((batch_size, mask_padding_len_wpa), -100) ), dim=1)

        batch['labels_mlm'] = active_labels_mlm.view(-1)
        batch['labels_mim'] = active_labels_mim.view(-1)
        # batch['labels_wpa'] = active_labels_wpa.view(-1)
        batch['labels'] = torch.cat([active_labels_mlm, active_labels_mim, active_labels_wpa], dim=1)
        batch['mask_patch'] = masked_patch_indices

        # TODO: 通过参数控制
        # 是否去除 position_id 
        no_position_id = True
        # if no_position_id and random.uniform(0,1)>0.5:
        if no_position_id :
            word_inner_position_ids = [t + [0]* (sequence_length-len(t)) for t in word_inner_position_ids]
            batch['position_ids'] = torch.tensor(np.array(word_inner_position_ids), dtype=torch.long, device=batch['input_ids'].device)
            # batch['position_ids'] = torch.zeros(batch['input_ids'].shape, dtype=torch.long, device=batch['input_ids'].device)
        
        # if group_ids is not None:
        #     group_ids = [t + [-1]* (sequence_length-len(t)) for t in group_ids]
        #     batch['label_groupids'] = torch.tensor(np.array(group_ids), dtype=torch.long, device=batch['input_ids'].device)

        aligned_path = batch.pop("aligned_patch")
        aligned_patch_token=batch.pop("aligned_patch_token")
        word_start_marker=batch.pop('word_start_marker')
        if 'patch_highres_tokens' in batch:
            batch.pop('patch_highres_tokens')

        return batch

    def compute_relation_fast(self, batch):
        line_start_marker = batch['line_start_marker']

        relative_positions = batch["relative_positions"] 
        flag_matrix =  batch["flag_matrix"] 

        relative_position_labels = []
        relative_flag_labels = []

        batch_size = len(line_start_marker)
        for i in range(batch_size):
            relative_positions_i = torch.tensor(relative_positions[i]).long()
            flag_matrix_i = torch.tensor(flag_matrix[i]).long()

            relative_position_labels.append(relative_positions_i)
            relative_flag_labels.append(flag_matrix_i)

        relative_position_labels = torch.cat(relative_position_labels, dim=0)
        relative_flag_labels = torch.cat(relative_flag_labels, dim=0)

        return relative_position_labels.long(), relative_flag_labels.long()



    def compute_relation(self, batch):
        line_start_marker = batch['line_start_marker']
        bbox_list = batch['bbox']

        relative_position_labels = []
        relative_flag_labels = []

        batch_size, seq_len = line_start_marker.shape
        for i in range(batch_size):
            bboxes = bbox_list[i]
            line_start = line_start_marker[i]

            valid_bboxes = bboxes[line_start==1]
            n = len(valid_bboxes)

            # 相对位置
            t1 = time.time()
            

            relative_positions = -torch.ones((n,n))*100
            for i in range(n):
                for j in range(n):
                    relative_positions[i,j] = get_relative_position(valid_bboxes[i], valid_bboxes[j])
            t2 = time.time()
            # 距离
            relative_dists = -torch.ones((n,n))*100
            for i in range(n):
                for j in range(n):
                    dist = get_relative_dist(valid_bboxes[i], valid_bboxes[j])
                    relative_dists[i,j] = dist
            t3 = time.time()
            # 创建标志矩阵
            flag_matrix = torch.zeros((n,n))
            for i in range(8):
                dist_i = torch.where(relative_positions==i, relative_dists, 1e+9)
                min_indices = torch.argmin(dist_i, axis=1)
                flag_matrix[torch.arange(n), min_indices] = 1
            flag_matrix[:,0] = -100
            t4 = time.time()

            print(f't2-t1 : {t2-t1}')
            print(f't3-t2 : {t3-t2}')
            print(f't4-t3 : {t4-t3}')

            relative_position_labels.append(relative_positions.reshape(-1))
            relative_flag_labels.append(flag_matrix.reshape(-1))

        relative_position_labels = torch.cat(relative_position_labels, dim=0)
        relative_flag_labels = torch.cat(relative_flag_labels, dim=0)

        return relative_position_labels.long(), relative_flag_labels.long()


        

    def mask_image(self,batch):
        batch_size=batch['input_ids'].shape[0]
        if self.image_mask_generator is None:
            image_mask_rate=0.4
            input_size=14
            num_masking_patches=int(input_size**2*image_mask_rate)
            self.image_mask_generator=MaskingGenerator(input_size=input_size, num_masking_patches=num_masking_patches, min_num_patches=16)
        masked_image_indices=[self.image_mask_generator().flatten() for _ in range(batch_size)]
        masked_image_indices=np.vstack(masked_image_indices)
        return torch.tensor(masked_image_indices, dtype=torch.int64)


    def mask_position(self, batch, unmasked_token_indices):
        word_start_marker = batch['word_start_marker']
        input_ids = batch['input_ids']
        bbox = batch['bbox']
        num_tokens = torch.sum(torch.where(input_ids >1 , 1, 0)).item()
        num_words = torch.sum(torch.where(word_start_marker ==1 , 1, 0)).item()
        labels_bbox = batch['bbox'].clone()
        token_probability = 0.2 # 0.2
        num_masked_tokens = int(num_tokens * token_probability)
        span_accept_rate = token_probability
        batch_size, seq_len = word_start_marker.shape
        masked_indices = torch.zeros(unmasked_token_indices.shape)

        def is_accepted():
            res=np.random.rand()
            return res < span_accept_rate

        masked_tokens = 0
        for i in range(batch_size):
            if masked_tokens > num_masked_tokens: break
            j = 0
            while j < seq_len-1 and masked_tokens <= num_masked_tokens:
                if word_start_marker[i, j] == 1 and unmasked_token_indices[i, j] == 1:
                    accepted = is_accepted()
                    if not accepted:
                        j += 1
                        continue
                    span_len = 1
                    cur_masked_words = 0
                    while j < seq_len-1:
                        masked_indices[i, j] = 1
                        masked_tokens += 1
                        j += 1
                        if j ==seq_len-1:
                            break
                        if word_start_marker[i, j] == 1:
                            cur_masked_words += 1
                        if cur_masked_words == span_len:
                            break
                j += 1

        masked_indices_bool = masked_indices.bool()

        cx = torch.clip((bbox[:, :, 0] + bbox[:, :, 2])/2, 0, 1000)
        cy = torch.clip((bbox[:, :, 3] + bbox[:, :, 1])/2, 0, 1000)
        cx = cx / 1000 # 0 ~ 1
        cy = cy / 1000 # 0 ~ 1
        cxy = torch.concat([cx[:,:,None], cy[:,:,None]], dim=-1) # (b,seq,2)
        labels_bbox = torch.round(cxy, decimals=3) # !!! 预测的时候同样只保留三位小数
        
        # 70% of the time, we replace masked bbox tokens with 1001
        # rest of the time, we keep the masked bbox tokens unchanged  -- 用于重构任务
        indices_replaced = torch.bernoulli(torch.full(bbox.shape[:2], 0.7)).bool() & masked_indices_bool
        bbox[indices_replaced] = 1001 
        # bbox[masked_indices_bool] = 1001 # 1001 作为position mask标志 
        
        labels_bbox[~masked_indices_bool] = -1

        # 挑选10%未mask的样本进行 重构预训练
        return labels_bbox


    def mask_text(self, batch):
        word_start_marker = batch['word_start_marker']
        input_ids = batch['input_ids']
        num_tokens = torch.sum(torch.where(input_ids >1 , 1, 0)).item()
        num_words = torch.sum(torch.where(word_start_marker ==1 , 1, 0)).item()
        labels_text = batch['input_ids'].clone()
        token_probability = 0.3
        poisson_rate = 3.0
        num_masked_tokens = int(num_tokens * token_probability)
        span_accept_rate =token_probability/ poisson_rate # 0.1
        batch_size, seq_len = word_start_marker.shape
        probability_matrix = torch.where(word_start_marker == 1, poisson_rate, 0.0)
        sampled_span_length = torch.poisson(probability_matrix)
        masked_indices = torch.zeros(sampled_span_length.shape)

        def is_accepted():
            res=np.random.rand()
            return res < span_accept_rate

        masked_tokens = 0
        for i in range(batch_size):
            if masked_tokens > num_masked_tokens: break
            j = 0
            while j < seq_len-1 and masked_tokens <= num_masked_tokens:
                if sampled_span_length[i, j] > 0 and word_start_marker[i, j] == 1:
                    accepted = is_accepted()
                    if not accepted:
                        j += 1
                        continue
                    span_len = sampled_span_length[i, j]
                    cur_masked_words = 0
                    while j < seq_len-1:
                        masked_indices[i, j] = 1
                        masked_tokens += 1
                        j += 1
                        if j ==seq_len-1:
                            break
                        if word_start_marker[i, j] == 1:
                            cur_masked_words += 1
                        if cur_masked_words == span_len:
                            break
                j += 1
        unmasked_token_indices=(1 - masked_indices) * torch.where(word_start_marker >= 0, 1, 0)
        masked_indices_bool = masked_indices.bool()

        labels_text[~masked_indices_bool] = -100  # We only compute loss on masked tokens

        # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
        indices_replaced = torch.bernoulli(torch.full(labels_text.shape, 0.8)).bool() & masked_indices_bool
        input_ids[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        # 10% of the time, we replace masked input tokens with random word
        indices_random = torch.bernoulli(torch.full(labels_text.shape, 0.5)).bool() & masked_indices_bool & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels_text.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        # The rest of the time (10% of the time) we keep the masked input tokens unchanged
        return input_ids, labels_text,masked_indices,unmasked_token_indices
    



@dataclass
class PretrainingCollatorV2:
    tokenizer: LayoutLMv3TokenizerFast
    feature_extractor: LayoutLMv3FeatureExtractor
    pretrained_model_name: str
    padding: bool = True
    model: Optional[nn.Module]= None
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: Optional[int] = -100

    image_mask_generator=None

    def __call__(self, features):

        images = None
        for feature in features:
            if "image" in feature:
                image = Image.open(feature["image"]).convert("RGB")
                vis_features = self.feature_extractor(images=image, return_tensors='np')["pixel_values"][0]
                feature['pixel_values'] = vis_features.tolist()
                if 'image' in feature:
                    feature.pop('image')
        
        if "pixel_values" in features[0]:
            image = np.array(features[0]['pixel_values'])
            # images = torch.stack([torch.tensor(d["pixel_values"]) for d in features])
            IMAGE_LEN = int(image.shape[-1] / 16) * int(image.shape[-1] / 16) + 1

        patch_tokens=torch.stack([torch.tensor(d.pop("patch_token")) for d in features])

        word_inner_position_ids = [feature.pop('word_inner_position_ids') for feature in features]

        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            # Conversion to tensors will fail if we have labels as they are not of the same length yet.
            return_tensors=None,
            return_attention_mask=True,
        )

        has_bbox_input = "bbox" in features[0]
        has_aligned_patch="aligned_patch" in features[0]
        has_aligned_patch_token = "aligned_patch_token" in features[0]
        has_word_start_marker = "word_start_marker" in features[0]
        sequence_length = torch.tensor(batch["input_ids"]).shape[1]
        if has_bbox_input:
            batch["bbox"] = [bbox + [[0, 0, 0, 0]] * (sequence_length - len(bbox)) for bbox in batch["bbox"]]
        if has_aligned_patch:
            batch["aligned_patch"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch"]]
        if has_aligned_patch_token:
            batch["aligned_patch_token"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch_token"]]
        if has_word_start_marker:
            batch["word_start_marker"] = [x + [-100] * (sequence_length - len(x)) for x in batch["word_start_marker"]]

        batch = {k: torch.tensor(v, dtype=torch.int64) if isinstance(v[0], list) and k!='pixel_values' else v for k, v in batch.items()}
        batch['pixel_values'] = torch.tensor(batch['pixel_values'])
        inputs_text, labels_mlm, masked_token_indices, unmasked_token_indices = self.mask_text(batch)
        masked_patch_indices = self.mask_image(batch)
        labels_mim = masked_patch_indices * patch_tokens
        labels_mim = torch.where(labels_mim == 0, -100, labels_mim)
        tmp = torch.where(batch['aligned_patch']==-100, 0, batch['aligned_patch'])
        batch_size = tmp.shape[0]
        aligned_patch_mask_info = torch.gather(masked_patch_indices, 1,
                                               tmp)
        labels_wpa = unmasked_token_indices * (1 - aligned_patch_mask_info)
        labels_wpa = labels_wpa.type(torch.int64)
        labels_wpa = torch.where(unmasked_token_indices == 0, -100, labels_wpa)
        mask_padding_len_mlm = IMAGE_LEN
        mask_padding_len_mim = labels_mlm.shape[1]+1 # +1 for image_cls_token
        mask_padding_len_wpa = IMAGE_LEN

        # cxy = self.compute_cxcy(batch)

        split_cxy = self.split_cxcy(batch)
        diff_cxy = self.diff_cxcy(batch)

        active_labels_mlm = torch.cat( (labels_mlm, torch.full((batch_size, mask_padding_len_mlm), -100) ),dim=1)
        active_labels_mim = torch.cat( (torch.full((batch_size, mask_padding_len_mim), -100), labels_mim ) , dim=1)
        active_labels_wpa = torch.cat( (labels_wpa, torch.full((batch_size, mask_padding_len_wpa), -100) ), dim=1)
        
        # compute_cxcy
        # active_labels_cxy = torch.cat( (cxy, torch.full((batch_size, mask_padding_len_mlm, 2), 0) ), dim=1) 
        # split_cxcy
        active_labels_split_cxy = torch.cat( (split_cxy, torch.full((batch_size, mask_padding_len_mlm), -100) ), dim=1).view(-1)
        # diff_cxcy
        active_labels_diff_cxy = diff_cxy # (b, seq, seq, 2)

        batch['labels_mlm'] = active_labels_mlm.view(-1)
        batch['labels_mim'] = active_labels_mim.view(-1)
        batch['labels_wpa'] = active_labels_wpa.view(-1)
        # batch['labels_cxy'] = active_labels_cxy
        batch['labels_split_cxy'] = active_labels_split_cxy
        # batch['labels_diff_cxy'] = active_labels_diff_cxy
        batch['labels'] = torch.cat([active_labels_mlm, active_labels_mim, active_labels_wpa], dim=1)
        batch['mask_patch'] = masked_patch_indices

        # TODO: 通过参数控制
        # 是否去除 position_id 
        # no_position_id = True
        # if no_position_id:
        #     word_inner_position_ids = [t + [0]* (sequence_length-len(t)) for t in word_inner_position_ids]
        #     batch['position_ids'] = torch.tensor(np.array(word_inner_position_ids), dtype=torch.long, device=batch['input_ids'].device)
        #     # batch['position_ids'] = torch.zeros(batch['input_ids'].shape, dtype=torch.long, device=batch['input_ids'].device)
        

        aligned_path = batch.pop("aligned_patch")
        aligned_patch_token=batch.pop("aligned_patch_token")
        word_start_marker=batch.pop('word_start_marker')
        if 'patch_highres_tokens' in batch:
            batch.pop('patch_highres_tokens')

        return batch

    def compute_cxcy(self, batch):
        bbox = batch['bbox']
        cx = torch.clip((bbox[:, :, 0] + bbox[:, :, 2])/2, 0, 1000)
        cy = torch.clip((bbox[:, :, 3] + bbox[:, :, 1])/2, 0, 1000)
        cx = cx / 1000 # 0 ~ 1
        cy = cy / 1000 # 0 ~ 1
        cxy = torch.concat([cx[:,:,None], cy[:,:,None]], dim=-1) # (b,seq,2)

        cxy = torch.round(cxy, decimals=3) # !!! 预测的时候同样只保留三位小数
        return cxy
    
    def diff_cxcy(self, batch):
        bbox = batch['bbox']
        cx = torch.clip((bbox[:, :, 0] + bbox[:, :, 2])/2, 0, 1000)
        cy = torch.clip((bbox[:, :, 3] + bbox[:, :, 1])/2, 0, 1000)
        cx = cx / 1000 # 0 ~ 1
        cy = cy / 1000 # 0 ~ 1
        cxy = torch.concat([cx[:,:,None], cy[:,:,None]], dim=-1) # (b,seq,2)

        cxy = torch.round(cxy, decimals=3) # !!! 预测的时候同样只保留三位小数

        b, seq, _ = cxy.shape
        xx = cxy.permute(0, 2, 1).unsqueeze(-1).expand(-1,-1,-1,seq) # (b, 2, seq, seq)
        diff = xx - xx.permute(0,1,3,2) # (b, 2, seq, seq)

        # 给定间隔tensor
        interval_tensor = torch.tensor([-0.1, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.1]) # 9-class
        class_diff = torch.bucketize(diff.contiguous(), interval_tensor)
        class_diff = class_diff.permute(0,2,3,1) # (b, seq, seq, 2)
        return class_diff

    
    def split_cxcy(self, batch):
        bbox = batch['bbox']
        cx = torch.clip((bbox[:, :, 0] + bbox[:, :, 2])/2, 0, 1000)
        cy = torch.clip((bbox[:, :, 3] + bbox[:, :, 1])/2, 0, 1000)

        dx = ( (cx- (1e-5) ) / 250).type(torch.LongTensor) # 避免出现1000/250=4 的情况
        dy = ( (cy- (1e-5) ) / 250).type(torch.LongTensor)

        label_cxy = dy*4 + dx 
        return label_cxy



    def mask_image(self,batch):
        batch_size=batch['input_ids'].shape[0]
        if self.image_mask_generator is None:
            image_mask_rate=0.4
            input_size=14
            num_masking_patches=int(input_size**2*image_mask_rate)
            self.image_mask_generator=MaskingGenerator(input_size=input_size, num_masking_patches=num_masking_patches, min_num_patches=16)
        masked_image_indices=[self.image_mask_generator().flatten() for _ in range(batch_size)]
        masked_image_indices=np.vstack(masked_image_indices)
        return torch.tensor(masked_image_indices, dtype=torch.int64)
        pass

    def mask_text(self, batch):
        word_start_marker = batch['word_start_marker']
        input_ids = batch['input_ids']
        num_tokens = torch.sum(torch.where(input_ids >1 , 1, 0)).item()
        num_words = torch.sum(torch.where(word_start_marker ==1 , 1, 0)).item()
        labels_text = batch['input_ids'].clone()
        token_probability = 0.3
        poisson_rate = 3.0
        num_masked_tokens = int(num_tokens * token_probability)
        span_accept_rate = (num_masked_tokens)/num_tokens/poisson_rate
        span_accept_rate =token_probability/ poisson_rate
        batch_size, seq_len = word_start_marker.shape
        probability_matrix = torch.where(word_start_marker == 1, poisson_rate, 0.0)
        sampled_span_length = torch.poisson(probability_matrix)
        masked_indices = torch.zeros(sampled_span_length.shape)

        def is_accepted():
            res=np.random.rand()
            return res < span_accept_rate

        masked_tokens = 0
        for i in range(batch_size):
            if masked_tokens > num_masked_tokens: break
            j = 0
            while j < seq_len-1 and masked_tokens <= num_masked_tokens:
                if sampled_span_length[i, j] > 0 and word_start_marker[i, j] == 1:
                    accepted = is_accepted()
                    if not accepted:
                        j += 1
                        continue
                    span_len = sampled_span_length[i, j]
                    cur_masked_words = 0
                    while j < seq_len-1:
                        masked_indices[i, j] = 1
                        masked_tokens += 1
                        j += 1
                        if j ==seq_len-1:
                            break
                        if word_start_marker[i, j] == 1:
                            cur_masked_words += 1
                        if cur_masked_words == span_len:
                            break
                j += 1
        unmasked_token_indices=(1 - masked_indices) * torch.where(word_start_marker >= 0, 1, 0)
        masked_indices_bool = masked_indices.bool()

        labels_text[~masked_indices_bool] = -100  # We only compute loss on masked tokens

        # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
        indices_replaced = torch.bernoulli(torch.full(labels_text.shape, 0.8)).bool() & masked_indices_bool
        input_ids[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        # 10% of the time, we replace masked input tokens with random word
        indices_random = torch.bernoulli(torch.full(labels_text.shape, 0.5)).bool() & masked_indices_bool & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels_text.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        # The rest of the time (10% of the time) we keep the masked input tokens unchanged
        return input_ids, labels_text, masked_indices, unmasked_token_indices



@dataclass
class HighResPretrainingCollatorV1:
    tokenizer: LayoutLMv3TokenizerFast
    feature_extractor: LayoutLMv3FeatureExtractor
    pretrained_model_name: str
    padding: bool = True
    model: Optional[nn.Module]= None
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: Optional[int] = -100

    image_mask_generator=None

    def __call__(self, features):

        images = None
        for feature in features:
            if "image" in feature:
                image = Image.open(feature["image"]).convert("RGB")
                vis_features = self.feature_extractor(images=image, return_tensors='np')["pixel_values"][0]
                feature['pixel_values'] = vis_features.tolist()
                if 'image' in feature:
                    feature.pop('image')
        
        if "pixel_values" in features[0]:
            image = np.array(features[0]['pixel_values'])
            # images = torch.stack([torch.tensor(d["pixel_values"]) for d in features])
            IMAGE_LEN = int(image.shape[-1] / 16) * int(image.shape[-1] / 16) + 1

        patch_tokens=torch.stack([torch.tensor(d.pop("patch_token")) for d in features]) # (b, 196)
        patch_highres_tokens=torch.stack([torch.tensor(d.pop("patch_highres_tokens")) for d in features]) # (b, 196, 16)

        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            # Conversion to tensors will fail if we have labels as they are not of the same length yet.
            return_tensors=None,
            return_attention_mask=True,
        )

        has_bbox_input = "bbox" in features[0]
        has_aligned_patch="aligned_patch" in features[0]
        has_aligned_patch_token = "aligned_patch_token" in features[0]
        has_word_start_marker = "word_start_marker" in features[0]
        sequence_length = torch.tensor(batch["input_ids"]).shape[1]
        if has_bbox_input:
            batch["bbox"] = [bbox + [[0, 0, 0, 0]] * (sequence_length - len(bbox)) for bbox in batch["bbox"]]
        if has_aligned_patch:
            batch["aligned_patch"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch"]]
        if has_aligned_patch_token:
            batch["aligned_patch_token"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch_token"]]
        if has_word_start_marker:
            batch["word_start_marker"] = [x + [-100] * (sequence_length - len(x)) for x in batch["word_start_marker"]]

        batch = {k: torch.tensor(v, dtype=torch.int64) if isinstance(v[0], list) and k!='pixel_values' else v for k, v in batch.items()}
        batch['pixel_values'] = torch.tensor(batch['pixel_values'])
        
        batchsize = len(batch['pixel_values'])

        num_masking_patches = 196 # 14*14
        masked_patch_indices = torch.zeros(batchsize, 196, dtype=torch.int64) 
        mask_image_index = [random.randint(0, num_masking_patches-1)  for _ in range(batchsize)] # 随机挑选一个进行mask，并恢复对应的高清patch
        masked_patch_indices[range(batchsize), mask_image_index] = 1

        labels_highres = patch_highres_tokens[range(batchsize), mask_image_index] # (b, 16)
        
        labels_mim = masked_patch_indices * patch_tokens
        labels_mim = torch.where(labels_mim == 0, -100, labels_mim)
        tmp = torch.where(batch['aligned_patch']==-100, 0, batch['aligned_patch'])
        batch_size = tmp.shape[0]
        aligned_patch_mask_info = torch.gather(masked_patch_indices, 1,tmp)
        labels_wpa = 1 - aligned_patch_mask_info
        labels_wpa = labels_wpa.type(torch.int64)
        mask_padding_len_mlm = IMAGE_LEN
        mask_padding_len_mim = sequence_length+1 # +1 for image_cls_token
        mask_padding_len_wpa = IMAGE_LEN

        highres_len = 16

        active_labels_mim = torch.cat( (torch.full((batch_size, mask_padding_len_mim), -100), labels_mim, torch.full((batch_size, highres_len), -100)) , dim=1)
        active_labels_wpa = torch.cat( (labels_wpa, torch.full((batch_size, mask_padding_len_wpa), -100), torch.full((batch_size, highres_len), -100)), dim=1)
        active_labels_highres = torch.cat( (torch.full((batch_size, sequence_length+IMAGE_LEN), -100),  labels_highres), dim=1)

        batch['labels_mim'] = active_labels_mim.view(-1)
        batch['labels_wpa'] = active_labels_wpa.view(-1)
        batch['labels_highres_mim'] = active_labels_highres.view(-1)
        batch['labels'] = torch.cat([active_labels_mim, active_labels_wpa, active_labels_highres], dim=1)
        batch['mask_patch'] = masked_patch_indices

        aligned_path = batch.pop("aligned_patch")
        aligned_patch_token=batch.pop("aligned_patch_token")
        word_start_marker=batch.pop('word_start_marker')

        return batch


@dataclass
class HighResPretrainingCollator:
    tokenizer: LayoutLMv3TokenizerFast
    feature_extractor: LayoutLMv3FeatureExtractor
    pretrained_model_name: str
    padding: bool = True
    model: Optional[nn.Module]= None
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: Optional[int] = -100

    image_mask_generator=None


    def __call__(self, features):

        images = None
        for feature in features:
            if "image" in feature:
                image = Image.open(feature["image"]).convert("RGB")
                vis_features = self.feature_extractor(images=image, return_tensors='np')["pixel_values"][0]
                # feature['pixel_values'] = vis_features.tolist()
                feature['pixel_values'] = vis_features
                if 'image' in feature:
                    feature.pop('image')
        
        if "pixel_values" in features[0]:
            image = np.array(features[0]['pixel_values'])
            # images = torch.stack([torch.tensor(d["pixel_values"]) for d in features])
            IMAGE_LEN = int(image.shape[-1] / 16) * int(image.shape[-1] / 16) + 1

        patch_tokens=torch.stack([torch.tensor(d.pop("patch_token")) for d in features]) # (b, 196)
        patch_highres_tokens=torch.stack([torch.tensor(d.pop("patch_highres_tokens")) for d in features]) # (b, 196, 16)

        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            # Conversion to tensors will fail if we have labels as they are not of the same length yet.
            return_tensors=None,
            return_attention_mask=True,
        )

        has_bbox_input = "bbox" in features[0]
        has_aligned_patch="aligned_patch" in features[0]
        has_aligned_patch_token = "aligned_patch_token" in features[0]
        has_word_start_marker = "word_start_marker" in features[0]
        sequence_length = torch.tensor(batch["input_ids"]).shape[1]
        if has_bbox_input:
            batch["bbox"] = [bbox + [[0, 0, 0, 0]] * (sequence_length - len(bbox)) for bbox in batch["bbox"]]
        if has_aligned_patch:
            batch["aligned_patch"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch"]]
        if has_aligned_patch_token:
            batch["aligned_patch_token"] = [x + [-100] * (sequence_length - len(x)) for x in batch["aligned_patch_token"]]
        if has_word_start_marker:
            batch["word_start_marker"] = [x + [-100] * (sequence_length - len(x)) for x in batch["word_start_marker"]]

        batch = {k: torch.tensor(v, dtype=torch.int64) if isinstance(v[0], list) and k!='pixel_values' else v for k, v in batch.items()}
        batch['pixel_values'] = torch.tensor(np.array(batch['pixel_values']))
        
        batchsize = len(batch['pixel_values'])

        split_index = [[ 0,  1,  2, 14, 15, 16, 28, 29, 30],
                       [ 3,  4,  5,  6, 17, 18, 19, 20, 31, 32, 33, 34],
                       [ 7,  8,  9, 10, 21, 22, 23, 24, 35, 36, 37, 38],
                       [11, 12, 13, 25, 26, 27, 39, 40, 41],
                       [42, 43, 44, 56, 57, 58, 70, 71, 72, 84, 85, 86],
                       [45, 46, 47, 48, 59, 60, 61, 62, 73, 74, 75, 76, 87, 88, 89, 90],
                       [49, 50, 51, 52, 63, 64, 65, 66, 77, 78, 79, 80, 91, 92, 93, 94],
                       [53, 54, 55, 67, 68, 69, 81, 82, 83, 95, 96, 97],
                       [ 98,  99, 100, 112, 113, 114, 126, 127, 128, 140, 141, 142],
                       [101, 102, 103, 104, 115, 116, 117, 118, 129, 130, 131, 132, 143,144, 145, 146],
                       [105, 106, 107, 108, 119, 120, 121, 122, 133, 134, 135, 136, 147,148, 149, 150],
                       [109, 110, 111, 123, 124, 125, 137, 138, 139, 151, 152, 153],
                       [154, 155, 156, 168, 169, 170, 182, 183, 184],
                       [157, 158, 159, 160, 171, 172, 173, 174, 185, 186, 187, 188],
                       [161, 162, 163, 164, 175, 176, 177, 178, 189, 190, 191, 192],
                       [165, 166, 167, 179, 180, 181, 193, 194, 195]]

        num_masking_patches = 196 # 14*14
        masked_patch_indices = torch.zeros(batchsize, 196, dtype=torch.int64) 
        mask_image_index = [random.randint(0, 15)  for _ in range(batchsize)] # 随机挑选一个进行mask，并恢复对应的高清patch
        for i in range(batchsize):
            patch_index = split_index[mask_image_index[i]]
            masked_patch_indices[i, patch_index] = 1

        # patch_highres_tokens: (b,196,16) -> (b,56,56) -> (b,16,196)
        tmp_tokens = patch_highres_tokens.view(batchsize, 14,14,4,4).permute(0,1,3,2,4).reshape(batchsize, 56,56)
        patch_highres_tokens = tmp_tokens.view(batchsize, 4, 14, 4, 14).permute(0, 1, 3, 2, 4).reshape(batchsize, 16, 196) # (196*16)

        labels_highres = patch_highres_tokens[range(batchsize), mask_image_index] # (b, 196)
        
        labels_mim = masked_patch_indices * patch_tokens
        labels_mim = torch.where(labels_mim == 0, -100, labels_mim)
        tmp = torch.where(batch['aligned_patch']==-100, 0, batch['aligned_patch'])
        batch_size = tmp.shape[0]
        aligned_patch_mask_info = torch.gather(masked_patch_indices, 1,
                                               tmp) # (b, seq_len)
        labels_wpa = 1 - aligned_patch_mask_info
        labels_wpa = labels_wpa.type(torch.int64)

        inputs_text, labels_mlm, _, _ = self.mask_text(batch, aligned_patch_mask_info)

        mask_padding_len_mlm = IMAGE_LEN
        mask_padding_len_mim = sequence_length+1 # +1 for image_cls_token
        mask_padding_len_wpa = IMAGE_LEN

        highres_len = labels_highres.shape[-1]

        active_labels_mlm = torch.cat( (labels_mlm, torch.full((batch_size, mask_padding_len_mlm), -100), torch.full((batch_size, highres_len), -100)),dim=1)
        active_labels_mim = torch.cat( (torch.full((batch_size, mask_padding_len_mim), -100), labels_mim, torch.full((batch_size, highres_len), -100)) , dim=1)
        active_labels_wpa = torch.cat( (labels_wpa, torch.full((batch_size, mask_padding_len_wpa), -100), torch.full((batch_size, highres_len), -100)), dim=1)
        active_labels_highres = torch.cat( (torch.full((batch_size, sequence_length+IMAGE_LEN), -100),  labels_highres), dim=1)

        batch['labels_mlm'] = active_labels_mlm.view(-1)
        batch['labels_mim'] = active_labels_mim.view(-1)
        batch['labels_wpa'] = active_labels_wpa.view(-1)
        batch['labels_highres_mim'] = active_labels_highres.view(-1)
        # batch['labels'] = torch.cat([active_labels_mlm, active_labels_mim, active_labels_wpa, active_labels_highres], dim=1)
        batch['labels'] = torch.cat([active_labels_mim, active_labels_wpa, active_labels_highres], dim=1)
        batch['mask_patch'] = masked_patch_indices
        batch['mask_highpatch_index'] = torch.tensor(mask_image_index)

        aligned_path = batch.pop("aligned_patch")
        aligned_patch_token=batch.pop("aligned_patch_token")
        word_start_marker=batch.pop('word_start_marker')

        return batch

    def compute_split_index(self):
        num_masking_patches = 196
        mask_patch_index = np.arange(0, num_masking_patches).reshape(14,14)

        # 14*14 只能不均匀划分
        split = np.cumsum([0,3,4,4,3])
        split_index = []
        for i in range(4):
            row_start, row_end = split[i], split[i+1]
            for j in range(4):
                col_start, col_end = split[j], split[j+1]
                split_index.append(mask_patch_index[row_start:row_end, col_start:col_end].reshape(-1)) 

    def mask_text(self, batch, aligned_patch_mask_info):
        word_start_marker = batch['word_start_marker']
        input_ids = batch['input_ids']
        num_tokens = torch.sum(torch.where(input_ids >1 , 1, 0)).item()
        num_words = torch.sum(torch.where(word_start_marker ==1 , 1, 0)).item()
        labels_text = batch['input_ids'].clone()
        token_probability = 0.3
        poisson_rate = 3.0
        num_masked_tokens = int(num_tokens * token_probability)
        span_accept_rate = (num_masked_tokens)/num_tokens/poisson_rate
        span_accept_rate =token_probability/ poisson_rate
        batch_size, seq_len = word_start_marker.shape
        probability_matrix = torch.where(word_start_marker == 1, poisson_rate, 0.0)
        sampled_span_length = torch.poisson(probability_matrix)
        masked_indices = torch.zeros(sampled_span_length.shape) # (b, seq_len)

        def is_accepted():
            res=np.random.rand()
            return res < span_accept_rate

        masked_tokens = 0
        for i in range(batch_size):
            if masked_tokens > num_masked_tokens: break
            j = 0
            while j < seq_len-1 and masked_tokens <= num_masked_tokens:
                if sampled_span_length[i, j] > 0 and word_start_marker[i, j] == 1:
                    accepted = is_accepted()
                    if not accepted:
                        j += 1
                        continue
                    span_len = sampled_span_length[i, j]
                    cur_masked_words = 0
                    while j < seq_len-1:
                        masked_indices[i, j] = 1
                        masked_tokens += 1
                        j += 1
                        if j ==seq_len-1:
                            break
                        if word_start_marker[i, j] == 1:
                            cur_masked_words += 1
                        if cur_masked_words == span_len:
                            break
                j += 1

        # image被mask，则对应的text不应该被mask
        masked_indices =  torch.where(aligned_patch_mask_info==1 , 0, masked_indices)

        unmasked_token_indices=(1 - masked_indices) * torch.where(word_start_marker >= 0, 1, 0)
        masked_indices_bool = masked_indices.bool()

        labels_text[~masked_indices_bool] = -100  # We only compute loss on masked tokens

        # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
        indices_replaced = torch.bernoulli(torch.full(labels_text.shape, 0.8)).bool() & masked_indices_bool
        input_ids[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        # 10% of the time, we replace masked input tokens with random word
        indices_random = torch.bernoulli(torch.full(labels_text.shape, 0.5)).bool() & masked_indices_bool & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels_text.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        # The rest of the time (10% of the time) we keep the masked input tokens unchanged
        return input_ids, labels_text,masked_indices,unmasked_token_indices
        



if __name__ == '__main__':
    from datasets import load_from_disk, DatasetDict
    from tqdm import tqdm
    
    dataset_file = 'data/docvqa_cached_extractive_all_lowercase_True_msr_True_extraction_v3_enumeration'
    dataset = load_from_disk(dataset_file)
    # data_root = '/mnt/cncv_zhangbei_nas/open_dataset/ocr/doc_vqa/icdar_vqa/task1_sp_docvqa/'
    # image_dir = {"train": f"{data_root}/train", "val": f"{data_root}/val", "test": f"{data_root}/test"}
    # use_msr = "msr_True" in dataset_file
    # tokenizer = LayoutLMv3TokenizerFast.from_pretrained('microsoft/layoutlmv3-base')
    # tokenized = dataset.map(tokenize_docvqa,
    #                         fn_kwargs={"tokenizer": tokenizer,
    #                                    "img_dir": image_dir,
    #                                    "use_msr_ocr": use_msr,
    #                                    "use_generation": False,
    #                                    "input_max_length": 4096,
    #                                    "doc_stride": 0,
    #                                    "ignore_unmatched_answer_span_during_train": False},
    #                         batched=True, num_proc=8,
    #                         load_from_cache_file=False,
    #                         remove_columns=dataset["val"].column_names)
    # error = 1
    # for i in range(len(tokenized['val'])):
    #     if tokenized['val'][i]['start_positions'] <=0:
    #         error+=1
    # print(error)
    # error(5349): 512 -> 349, 1024 -> 192, 2048 -> 165, 4096 -> 165
    # import pdb;pdb.set_trace()
    max_answer_length = -1
    max_input_length = -1
    from collections import Counter
    length_counter = Counter()
    split = "val"
    for obj in tqdm(dataset[split], total=len(dataset[split]), desc=split):
        for ans in obj["original_answer"]:
            if len(ans.split()) > max_answer_length:
                max_answer_length = len(ans)
        if len(obj["words"]) > 510:
            length_counter["500"] += 1
        if len(obj["words"]) > 600:
            length_counter["600"] += 1
        if len(obj["words"]) > 700:
            length_counter["700"] += 1
        if len(obj["words"]) > 800:
            length_counter["800"] += 1
        max_input_length = max(max_input_length, len(obj["words"]))

    print(f"maximum number of answer words: {max_answer_length}, maximum number of input words: {max_input_length}")
    print(length_counter)
    # feature_extractor = LayoutLMv3FeatureExtractor.from_pretrained('microsoft/layoutlmv3-base', apply_ocr=False)
    # collator = DocVQACollator(tokenizer, feature_extractor)
    # loader = DataLoader(new_eval_dataset.remove_columns("metadata"), batch_size=3, collate_fn=collator, num_workers=1)
    # for batch in loader:
    #     print(batch.input_ids)

