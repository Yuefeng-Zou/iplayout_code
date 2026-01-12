# Copyright (c) Alibaba, Inc. and its affiliates.

import copy
import logging
import math
import os
import re
import sys

import json
import torch
import torch.distributed as dist
import torch.nn as nn
from torchvision.ops import roi_align

from .modeling_layout_roberta import LayoutRobertaConfig
from .conv_fpn_trans import FPNTrans
from .modeling_layout_roberta import (
    LayoutRobertaModel, LayoutRobertaPreTrainedModel)
from .transformer_local import (
    TransformerDecoder, TransformerDecoderLayer)

from transformers.modeling_utils import PretrainedConfig, PreTrainedModel

__all__ = ['GeoVLDocModel']


class GeoVLDocModelOutputs(object):

    def __init__(
        self,
        text_features,
        text_mm_features,
        block_vis_features,
        block_vis_mm_features,
        image_mm_features,
    ):
        # [batch size, sequence length, hidden size]
        self.text_features = text_features
        # [batch size, sequence length, hidden size]
        self.text_mm_features = text_mm_features
        # [batch size, block num, hidden size]
        self.block_vis_features = block_vis_features
        # [batch size, block num, hidden size]
        self.block_vis_mm_features = block_vis_mm_features
        # [batch size, hidden size]
        self.image_mm_features = image_mm_features


class GeoVLDocModel(LayoutRobertaPreTrainedModel):
    def __init__(self, config, hard_negtive_sampling=False):
        super().__init__(config)
        self.config = config
        self.hard_negtive_sampling = hard_negtive_sampling

        if getattr(self.config, 'architectures', None):
            if self.config.architectures[0] == 'LayoutRobertaModel':
                self.text_encoder = LayoutRobertaModel(config)
            else:
                self.text_encoder = LayoutRobertaModel(config)
        else:
            self.text_encoder = LayoutRobertaModel(config)
        self.visual_encoder = FPNTrans(
            img_size=self.config.image_size, inner_vit=False)
        self.pool = nn.AdaptiveAvgPool2d([1, 1])
        self.vis_linear = nn.Linear(256, self.config.hidden_size)

        cross_modal_text_layer = TransformerDecoderLayer(
            self.config.hidden_size,
            self.config.num_attention_heads,
            self.config.intermediate_size,
            self_attn=True)
        self.cross_modal_text = TransformerDecoder(cross_modal_text_layer, 1)

        cross_modal_visual_layer = TransformerDecoderLayer(
            self.config.hidden_size,
            self.config.num_attention_heads,
            self.config.intermediate_size,
            self_attn=True)
        self.cross_modal_visual = TransformerDecoder(cross_modal_visual_layer, 1)

        self.init_weights()

    def forward(self,
                input_ids=None,
                image=None,
                bbox=None,
                bbox_4p_normalized=None,
                attention_mask=None,
                first_token_idxes=None,
                first_token_idxes_mask=None,
                token_type_ids=None,
                position_ids=None,
                head_mask=None,
                inputs_embeds=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                past_key_values=None,
                use_cache=None,
                output_attentions=None,
                output_hidden_states=None,
                return_dict=None,
                **kwargs):

        batch_size, seq_len = input_ids.shape

        return_dict = (
            return_dict
            if return_dict is not None else self.config.use_return_dict)

        kwargs['line_bbox'] = bbox
        # ################ get text representation ################
        if self.config.architectures[0] == 'LayoutRobertaModel':
            outputs = self.text_encoder(
                input_ids,
                bbox=bbox_4p_normalized,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs)
        else:
            outputs = self.text_encoder(
                input_ids,
                bbox=bbox_4p_normalized,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs)

        # sequence_output: [batch_size, seq_len, hidden_size]
        # pooled_output: [batch_size, hidden_size]
        sequence_output, pooled_output = outputs[:2]

        # ################ get visual representation ################
        _, num_first = first_token_idxes.shape
        B_batch_dim = torch.arange(0, batch_size, device=input_ids.device).reshape(
            batch_size, 1).expand(batch_size, num_first)

        feature_bbox = bbox[B_batch_dim, first_token_idxes]
        _, block_num, _ = feature_bbox.shape

        visual_out = self.visual_encoder(image)
        batch_idxs = torch.arange(0, batch_size, device=sequence_output.device).reshape(
            batch_size, 1).expand(batch_size, block_num).unsqueeze(-1)

        # [batch_size*block_num, 5]
        batch_idx_with_bbox = torch.cat((batch_idxs, feature_bbox), 2).reshape(
            batch_size * block_num, 5).to(dtype=visual_out['feat_ms'].dtype)

        if visual_out['feat_ms'].dtype == torch.float16:
            # [batch_size*block_num, 256, 1, 1]
            blk_vis_features = roi_align(
                visual_out['feat_ms'].to(torch.float32),
                batch_idx_with_bbox.to(torch.float32),
                1,
                spatial_scale=visual_out['feat_ms'].size(-1) / 1000.0)
            blk_vis_features = blk_vis_features.to(dtype=visual_out['feat_ms'].dtype)
        else:
            blk_vis_features = roi_align(
                visual_out['feat_ms'],
                batch_idx_with_bbox.to(torch.float32),
                1,
                spatial_scale=visual_out['feat_ms'].size(-1) / 1000.0)

        # [batch_size*block_num, 256]
        blk_vis_features = blk_vis_features.squeeze(2).squeeze(2).reshape(
            batch_size, block_num, 256)

        # visual block features:
        # blk_vis_features: [batch_size, block_num, hidden_size]
        blk_vis_features = self.vis_linear(blk_vis_features)
        blk_vis_features = blk_vis_features * first_token_idxes_mask.unsqueeze(2)
        # [batch_size, 256]
        full_img_features = self.pool(visual_out['feat_ms']).squeeze(2).squeeze(2)
        # [batch_size, hidden_size]
        full_img_features = self.vis_linear(full_img_features).unsqueeze(1)

        # ################ multi-modal fusion ################

        # cross attention inputs
        vis_inps = torch.cat((full_img_features, blk_vis_features), 1)

        glb_feat_attn = torch.ones((batch_size, 1)).to(input_ids.device)

        vis_mask = torch.cat((glb_feat_attn, first_token_idxes_mask), 1)

        # When we use transformer in torch.nn, the input size is
        # [seq_len, batch_size, hidden_size]
        # In attention_mask, 1 denotes masked
        new_attention_mask = (1 - attention_mask) > 0
        new_vis_mask = (1 - vis_mask) > 0

        text_mm_feat = self.cross_modal_text(
            tgt=sequence_output.transpose(0, 1),
            memory=vis_inps.transpose(0, 1),
            tgt_key_padding_mask=new_attention_mask,
            memory_key_padding_mask=new_vis_mask)

        vis_mm_feat = self.cross_modal_visual(
            tgt=vis_inps.transpose(0, 1),
            memory=sequence_output.transpose(0, 1),
            tgt_key_padding_mask=new_vis_mask,
            memory_key_padding_mask=new_attention_mask,
        )

        # [batch_size, seq_len, hidden_size]
        text_mm_feat = text_mm_feat.transpose(0, 1)
        # [batch_size, 1+block_num, hidden_size]
        vis_mm_feat = vis_mm_feat.transpose(0, 1)

        # image_mm_features = vis_mm_feat[:, 0, :]
        block_vis_mm_features = vis_mm_feat[:, 1:]

        return GeoVLDocModelOutputs(
            text_features=sequence_output,
            text_mm_features=text_mm_feat,
            block_vis_features=blk_vis_features,
            block_vis_mm_features=block_vis_mm_features,
            image_mm_features=vis_mm_feat,
        )


if __name__=="__main__":
    import sys
    sys.path.append('../..')
    # from donut import VLDocForTokenSequenceClassification
    from processing import Processor, ImageProcessor
    from tokenization import VLDocXLMTokenizer
    from datasets import load_dataset
    from transformers import LayoutXLMTokenizer
    import os.path as osp
    from transformers import LayoutLMv3Config

    # m = VLDocForTokenSequenceClassification('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding', 4,4)
    # m.vldoc = VLDocForDocVLEmbedding.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding')
    
    # dataset = load_dataset("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/examples/vdu/dataset/waybill", split='train', cache_dir='/mnt/cncv_zhangbei_nas/xiaoxing/huggingface/datasets')
    model = VLDocForDocVLEmbedding.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding')
    # model = VLDocForDocVLEmbedding(LayoutRobertaConfig.from_json_file('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding/config.json'))
    print(model)
    model_cfg_path = osp.join("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding", 'config.json')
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
    proc = Processor(
        max_seq_length=model_cfg['max_seq_length'],
        max_block_num=model_cfg['max_block_num'],
        img_processor=img_proc,
        tokenizer=tokenizer,
        width=model_cfg['image_size'][1],
        height=model_cfg['image_size'][0],
    )
    # doc_VL_emb_pipeline = pipeline(task='document-vl-embedding', model=model)
    # processor = Processor.from_pretrained('/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding')
    # context = ['This is an example document', 'All ocr boxes are inserted into this list']
    # layout = [[381, 91, 505, 115], [738, 96, 804, 122]]  # all boxes are resized between 0 - 1000
    # labels = [1, 0]
    input = {
        'images': ['/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding/data/demo.png'], 
        'ocr_info_paths': ['/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/damo/multi-modal_convnext-roberta-base_vldoc-embedding/data/demo.json']
    }
    ocr_infos = []
    for one_ocr_info_path in input['ocr_info_paths']:
        with open(one_ocr_info_path, 'r') as f:
            ocr_info = json.load(f)
            ocr_info = ocr_info['form']
            ocr_infos.append(ocr_info)

    proc_input = {'images': input['images'], 'ocr_infos': ocr_infos}
    # encodings = proc(**proc_input)
    # for k, v in encodings.items():
    #     encodings[k] = encodings[k].cuda()
    # model_output = model(**encodings)
    # model_output

    sample = dataset[0]
    words = sample['words']
    bboxes = sample['bboxes']
    word_labels = sample['ner_tags']

    xlmtokenizer = LayoutXLMTokenizer.from_pretrained("/mnt/cncv_zhangbei_nas/xiaoxing/dev_projects/donut/weights/layoutlmv3-base-chinese")
    res = xlmtokenizer(words, boxes=bboxes, word_labels=word_labels, padding="max_length", truncation=True, return_tensors="pt")
    
    my_ocr_infos = []
    for w, b, l in zip(words, bboxes, word_labels):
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
    myencodings = proc(**proc_input)
    for k, v in myencodings.items():
        myencodings[k] = myencodings[k].cpu()
    
    labels = torch.full(myencodings['input_ids'].size(), -100)
    
    first_token_idxes = myencodings['first_token_idxes']
    for i in range(first_token_idxes.size(1)):
        if first_token_idxes[0][i] == 0:
            break
        idx = first_token_idxes[0][i]
        labels[0][idx] = word_labels[i]
    model_output = model(**myencodings)
    model_output