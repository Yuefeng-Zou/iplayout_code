import torch.nn as nn
import torch
from typing import Optional, Union, List, Tuple, Dict
from transformers.models.bart.modeling_bart import shift_tokens_right, BartDecoder, BartConfig
from transformers.models.layoutlmv3.modeling_layoutlmv3 import (
    LayoutLMv3PreTrainedModel,
    LayoutLMv3TextEmbeddings,
    LayoutLMv3Encoder,
    LayoutLMv3Layer,
    LayoutLMv3Model,
    LayoutLMv3PatchEmbeddings,
    LayoutLMv3Config)
from transformers.models.roberta.modeling_roberta import RobertaPreTrainedModel, RobertaLayer, RobertaConfig
from transformers.modeling_outputs import ModelOutput, Seq2SeqLMOutput, Seq2SeqModelOutput, BaseModelOutputWithPastAndCrossAttentions, MaskedLMOutput, BaseModelOutput
from transformers.utils import logging
from torch.nn import CrossEntropyLoss
from dataclasses import dataclass
from torch.nn.parameter import Parameter

import time

logger = logging.get_logger(__name__)




class PositionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.x_position_embeddings = nn.Embedding(config.max_2d_position_embeddings, config.coordinate_size)
        self.y_position_embeddings = nn.Embedding(config.max_2d_position_embeddings, config.coordinate_size)
        self.h_position_embeddings = nn.Embedding(config.max_2d_position_embeddings, config.shape_size)
        self.w_position_embeddings = nn.Embedding(config.max_2d_position_embeddings, config.shape_size)

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, bbox,):

        left_position_embeddings = self.x_position_embeddings(bbox[:, :, 0])
        upper_position_embeddings = self.y_position_embeddings(bbox[:, :, 1])
        right_position_embeddings = self.x_position_embeddings(bbox[:, :, 2])
        lower_position_embeddings = self.y_position_embeddings(bbox[:, :, 3])
        h_position_embeddings = self.h_position_embeddings(torch.clip(bbox[:, :, 3] - bbox[:, :, 1], 0, 1023))
        w_position_embeddings = self.w_position_embeddings(torch.clip(bbox[:, :, 2] - bbox[:, :, 0], 0, 1023))

        spatial_position_embeddings = torch.cat(
            [
                left_position_embeddings,
                upper_position_embeddings,
                right_position_embeddings,
                lower_position_embeddings,
                h_position_embeddings,
                w_position_embeddings,
            ],
            dim=-1,
        ) # [b,n,1024]

        query_layer = self.transpose_for_scores(self.query(spatial_position_embeddings))
        key_layer = self.transpose_for_scores(self.key(spatial_position_embeddings))

        # 除法放在 self.has_spatial_attention_bias 中做
        # attention_scores = torch.matmul(query_layer / math.sqrt(self.attention_head_size), key_layer.transpose(-1, -2))
        attention_scores = torch.matmul(query_layer , key_layer.transpose(-1, -2))

        return attention_scores


class LayoutLMv3MaskEncoder(LayoutLMv3Encoder):
    def __init__(self, config):
        super().__init__(config)
        
        self.pos_encoder = PositionAttention(config)

    def _cal_2d_pos_emb(self, hidden_states, bbox):

        attention_scores = self.pos_encoder(bbox)
        return attention_scores

class LayoutLMv3MaskTextEmbeddings(LayoutLMv3TextEmbeddings):
    def __init__(self, config):
        super().__init__(config)

    def forward(
        self,
        input_ids=None,
        bbox=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
    ):
        if position_ids is None:
            if input_ids is not None:
                # Create the position ids from the input token ids. Any padded tokens remain padded.
                position_ids = self.create_position_ids_from_input_ids(input_ids, self.padding_idx).to(
                    input_ids.device
                )
            else:
                position_ids = self.create_position_ids_from_inputs_embeds(inputs_embeds)

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=self.position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)

        embeddings = inputs_embeds + token_type_embeddings

        # position_embeddings = self.position_embeddings(position_ids)
        # embeddings += position_embeddings

        spatial_position_embeddings = self.calculate_spatial_position_embeddings(bbox)

        embeddings = embeddings + spatial_position_embeddings

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class LayoutLMv3MaskModel(LayoutLMv3Model):
    '''不改动LayoutLMv3Model任何网络结构,只添加了image_mask_token参数,并支持传递mask_patch,对图像embedding进行mask
    '''
    _keys_to_ignore_on_load_missing = [r"image_mask_token", r"highimage_query_token"]

    def __init__(self, config):
        super().__init__(config)

        # 使用自定义的Encoder，配合  --no_relative_attention_bias  使用
        # self.encoder = LayoutLMv3MaskEncoder(config)

        # self.embeddings = LayoutLMv3MaskTextEmbeddings(config)

        if config.visual_embed:
            self.image_mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

            self.highimage_query_token = nn.Parameter(torch.zeros(1, 196, config.hidden_size))

            self.init_highres_bbox()


    def forward_image(self, pixel_values, mask_patch=None, highres=False):
        # 重载 forward_image 函数
        # pixel_values: [b, c, h, w]
        # mask_patch:   [b, seq_len], 1表示被mask, 0表示不变

        embeddings = self.patch_embed(pixel_values) # b, 196, 768
        batch_size, seq_len, _ = embeddings.size()

        if mask_patch is not None:
            # replace the masked visual tokens by mask_token
            image_mask_token = self.image_mask_token.expand(batch_size, seq_len, -1)
            w = mask_patch.unsqueeze(-1).type_as(image_mask_token)

            embeddings = embeddings * (1 - w) + image_mask_token * w

        # add [CLS] token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)

        # add position embeddings
        if self.pos_embed is not None:
            embeddings = embeddings + self.pos_embed

        # add [highres query] token
        if highres:
            query_tokens = self.highimage_query_token.expand(batch_size, -1, -1)
            embeddings = torch.cat((embeddings, query_tokens), dim=1)

        embeddings = self.pos_drop(embeddings)
        embeddings = self.norm(embeddings)

        return embeddings
    
    def init_highres_bbox(self, image_size=(14, 14), max_len=250):
        """
        Create the bounding boxes for the visual (patch) tokens.
        """
        visual_bbox_x = torch.div(
            torch.arange(0, max_len * (image_size[1] + 1), max_len), image_size[1], rounding_mode="trunc"
        )
        visual_bbox_y = torch.div(
            torch.arange(0, max_len * (image_size[0] + 1), max_len), image_size[0], rounding_mode="trunc"
        )
        visual_bbox = torch.stack(
            [
                visual_bbox_x[:-1].repeat(image_size[0], 1),
                visual_bbox_y[:-1].repeat(image_size[1], 1).transpose(0, 1),
                visual_bbox_x[1:].repeat(image_size[0], 1),
                visual_bbox_y[1:].repeat(image_size[1], 1).transpose(0, 1),
            ],
            dim=-1,
        ).view(-1, 4)
        self.highres_bbox = visual_bbox

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        bbox: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        mask_patch: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        highres: Optional[bool] = False,
        mask_highpatch_index: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, BaseModelOutput]:
        r"""  重载forward函数
        Returns:

        Examples:

        ```python
        >>> from transformers import AutoProcessor, AutoModel
        >>> from datasets import load_dataset

        >>> processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        >>> model = AutoModel.from_pretrained("microsoft/layoutlmv3-base")

        >>> dataset = load_dataset("nielsr/funsd-layoutlmv3", split="train")
        >>> example = dataset[0]
        >>> image = example["image"]
        >>> words = example["tokens"]
        >>> boxes = example["bboxes"]

        >>> encoding = processor(image, words, boxes=boxes, return_tensors="pt")

        >>> outputs = model(**encoding)
        >>> last_hidden_states = outputs.last_hidden_state
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None:
            input_shape = input_ids.size()
            batch_size, seq_length = input_shape
            device = input_ids.device
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
            batch_size, seq_length = input_shape
            device = inputs_embeds.device
        elif pixel_values is not None:
            batch_size = len(pixel_values)
            device = pixel_values.device
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds or pixel_values")

        if input_ids is not None or inputs_embeds is not None:
            if attention_mask is None:
                attention_mask = torch.ones(((batch_size, seq_length)), device=device)
            if token_type_ids is None:
                token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)
            if bbox is None:
                bbox = torch.zeros(tuple(list(input_shape) + [4]), dtype=torch.long, device=device)

            embedding_output = self.embeddings(
                input_ids=input_ids,
                bbox=bbox,
                position_ids=position_ids,
                token_type_ids=token_type_ids,
                inputs_embeds=inputs_embeds,
            )

        final_bbox = final_position_ids = None
        patch_height = patch_width = None
        if pixel_values is not None:
            patch_height, patch_width = int(pixel_values.shape[2] / self.config.patch_size), int(
                pixel_values.shape[3] / self.config.patch_size
            )
            visual_embeddings = self.forward_image(pixel_values, mask_patch, highres)
            visual_attention_mask = torch.ones(
                (batch_size, visual_embeddings.shape[1]), dtype=torch.long, device=device
            )
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, visual_attention_mask], dim=1)
            else:
                attention_mask = visual_attention_mask

            if self.config.has_relative_attention_bias or self.config.has_spatial_attention_bias:
                if self.config.has_spatial_attention_bias:
                    visual_bbox = self.calculate_visual_bbox(device, dtype=torch.long, batch_size=batch_size)
                    if bbox is not None:
                        if highres:
                            # add highres query token bbox
                            # query_box = torch.tensor([[0,0,0,0]]*(visual_embeddings.shape[1]-197)).expand(batch_size, -1, -1).to(device).type(torch.long)
                            dx = mask_highpatch_index % 4 * 250
                            dy = mask_highpatch_index // 4 * 250
                            dxy = torch.vstack([dx, dy,dx,dy]).t().unsqueeze(1).expand(-1,196,-1).to(device).type(torch.long) # (b,196,4)
                            query_box = (self.highres_bbox.expand(batch_size, -1, -1).to(device).type(torch.long) + dxy).to(device).type(torch.long)

                            final_bbox = torch.cat([bbox, visual_bbox, query_box], dim=1)
                        else:
                            final_bbox = torch.cat([bbox, visual_bbox], dim=1)
                    else:
                        final_bbox = visual_bbox

                visual_position_ids = torch.arange(
                    0, visual_embeddings.shape[1], dtype=torch.long, device=device
                ).repeat(batch_size, 1)
                if input_ids is not None or inputs_embeds is not None:
                    # FIXME
                    # import pdb;pdb.set_trace()
                    # if position_ids is None:
                    position_ids = torch.arange(0, input_shape[1], device=device).unsqueeze(0)
                    position_ids = position_ids.expand(input_shape)
                    final_position_ids = torch.cat([position_ids, visual_position_ids], dim=1)
                else:
                    final_position_ids = visual_position_ids

            if input_ids is not None or inputs_embeds is not None:
                embedding_output = torch.cat([embedding_output, visual_embeddings], dim=1)
            else:
                embedding_output = visual_embeddings

            embedding_output = self.LayerNorm(embedding_output)
            embedding_output = self.dropout(embedding_output)
        elif self.config.has_relative_attention_bias or self.config.has_spatial_attention_bias:
            if self.config.has_spatial_attention_bias:
                final_bbox = bbox
            if self.config.has_relative_attention_bias:
                position_ids = self.embeddings.position_ids[:, : input_shape[1]]
                position_ids = position_ids.expand_as(input_ids)
                final_position_ids = position_ids

        extended_attention_mask: torch.Tensor = self.get_extended_attention_mask(
            attention_mask, None, device, dtype=embedding_output.dtype
        )

        # Prepare head mask if needed
        # 1.0 in head_mask indicate we keep the head
        # attention_probs has shape bsz x n_heads x N x N
        # input head_mask has shape [num_heads] or [num_hidden_layers x num_heads]
        # and head_mask is converted to shape [num_hidden_layers x batch x num_heads x seq_length x seq_length]
        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

        encoder_outputs = self.encoder(
            embedding_output,
            bbox=final_bbox,
            position_ids=final_position_ids,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            patch_height=patch_height,
            patch_width=patch_width,
        )

        sequence_output = encoder_outputs[0]

        if not return_dict:
            return (sequence_output,) + encoder_outputs[1:]

        return BaseModelOutput(
            last_hidden_state=sequence_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

class MaskedLMLossOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    loss_dict = None


class LayoutLMv3ForPretraining(LayoutLMv3PreTrainedModel):
    _keys_to_ignore_on_load_unexpected = [r"pooler"]
    _keys_to_ignore_on_load_missing = [r"position_ids"]

    def __init__(self, config, highres=False):
        super().__init__(config)

        self.vocab_size=config.vocab_size
        self.wpa_size= 2 # config.wpa_size
        self.image_vocab_size=8192 # config.image_vocab_size

        self.layoutlmv3 = LayoutLMv3MaskModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.classifier_mlm=nn.Linear(config.hidden_size, config.vocab_size)
        self.classifier_mim = nn.Linear(config.hidden_size, self.image_vocab_size)
        self.classifier_wpa = MLMClassifier(config.hidden_dropout_prob, config.hidden_size, self.wpa_size)


        # self.pair_feat_extractor = nn.Linear(config.hidden_size, config.hidden_size//2)
        self.pair_geometric_head = PairGeometricHead(config.hidden_size, 1)
        self.multi_pairs_geometric_head = MultiPairsGeometricHeadEXPv2(config.hidden_size)


        self.feat_cxy = nn.Sequential(
                            nn.Linear(config.hidden_size, config.hidden_size),
                            nn.Tanh(),
                        )
        # self.feat_cxy = LayoutExtractor(config.hidden_dropout_prob, config.hidden_size)

        self.reconstruct_cxy = nn.Linear(config.hidden_size, 2)

        self.regression_cxy = nn.Linear(config.hidden_size, 2)
        
        self.classifier_relative_position = nn.Linear(2*config.hidden_size, 9)
        self.classifier_relative_flag = nn.Linear(2*config.hidden_size, 2)

        # self.diff_cxy = MLMClassifier(config.hidden_dropout_prob,config.hidden_size, config.hidden_size)
        self.classifier_diff_cxy = nn.Linear(config.hidden_size, 2*9)

        self.classifier_split_cxy = nn.Linear(config.hidden_size, 16)

        self.classifier_group = MLMClassifier(config.hidden_dropout_prob,config.hidden_size, config.hidden_size)

        self.highres = highres
        # if self.highres:
        #     self.classifier_highres_mim = nn.Linear(config.hidden_size, self.image_vocab_size)

        self.init_weights()

    def forward(
        self,
        input_ids=None,
        bbox=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        pixel_values=None,
        labels_mlm=None,
        labels_mim=None,
        labels_wpa=None,
        labels_highres_mim=None,
        mask_patch=None,
        mask_highpatch_index=None,
        labels_cxy=None,
        labels_reconstruct_cxy=None,
        labels_split_cxy=None,
        labels_diff_cxy=None,
        label_groupids=None,

        labels_relative_position=None,
        labels_relative_flag=None,
        line_start_marker=None,

        pair_select_indexs=None,
        pair_direction_labels=None,
        pair_distance_labels=None,
        multipair_select_indexs=None,
        multipair_direction_labels=None,

        multipair_sample_indexs=None,
        multipair_sample_labels=None,
    ):
        r"""
        labels (:obj:`torch.LongTensor` of shape :obj:`(batch_size, sequence_length)`, `optional`):
            Labels for computing the token classification loss. Indices should be in ``[0, ..., config.num_labels -
            1]``.
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.layoutlmv3(
            input_ids,
            bbox=bbox,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            pixel_values=pixel_values,
            mask_patch=mask_patch,
            highres=self.highres,
            mask_highpatch_index=mask_highpatch_index,
        )

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]

        sequence_output = outputs[0]

        sequence_output = self.dropout(sequence_output)
        logits_mlm = self.classifier_mlm(sequence_output)
        logits_mim=self.classifier_mim(sequence_output)
        logits_wpa=self.classifier_wpa(sequence_output)

        feats_cxy = self.feat_cxy(sequence_output)

        loss_fct = CrossEntropyLoss()
        loss_fct_flag = CrossEntropyLoss(weight=torch.tensor([0.1, 1.0], device=feats_cxy.device))
        active_logits_mlm=logits_mlm.view(-1,self.vocab_size)
        active_logits_mim = logits_mim.view(-1, self.image_vocab_size)
        active_logits_wpa = logits_wpa.view(-1, self.wpa_size)

        loss = 0.0
        loss_dict = {}
        if labels_mlm is not None:
            # t1 = time.time()
            loss_mlm=loss_fct(active_logits_mlm,labels_mlm)
            loss += loss_mlm
            loss_dict['loss_mlm'] = loss_mlm
            print('loss_mlm: ', loss_mlm)
            # t2 = time.time()
            # print(f'time labels_mlm: {t2-t1}')
        if labels_mim is not None:
            loss_mim=loss_fct(active_logits_mim,labels_mim)
            loss += loss_mim
            loss_dict['loss_mim'] = loss_mim
            # print('loss_mim: ', loss_mim)
        if labels_wpa is not None:
            loss_wpa=loss_fct(active_logits_wpa,labels_wpa)
            loss += loss_wpa
            loss_dict['loss_wpa'] = loss_wpa
            # print('loss_wpa: ', loss_wpa)
        if labels_highres_mim is not None:
            # logits_highres_mim = self.classifier_highres_mim(sequence_output)
            logits_highres_mim = self.classifier_mim(sequence_output)
            active_logits_highres_mim = logits_highres_mim.view(-1, self.image_vocab_size)

            loss_highres_mim=loss_fct(active_logits_highres_mim, labels_highres_mim)
            loss += loss_highres_mim
            # print('loss_highres_mim: ', loss_highres_mim)
        if labels_cxy is not None: # 回归坐标
            # import pdb;pdb.set_trace()
            valid_cxy = ((labels_cxy[:,:,0]+labels_cxy[:,:,1]) > 0)

            logits_cxy = self.regression_cxy(feats_cxy) # (b,s,2)
            logits_cxy = torch.sigmoid(logits_cxy)

            # import pdb;pdb.set_trace()
            active_logits_cxy = logits_cxy[valid_cxy]
            activate_labels_cxy = labels_cxy[valid_cxy]

            dxy_margin = 0.003
            loss_cxy = torch.mean(torch.clamp(torch.abs(active_logits_cxy - activate_labels_cxy) - dxy_margin, 0))
            loss_cxy = loss_cxy * 10

            loss += loss_cxy
            print('loss_cxy: ', loss_cxy)

        if labels_reconstruct_cxy is not None:
            # import pdb;pdb.set_trace()
            valid_cxy = ((labels_reconstruct_cxy[:,:,0]+labels_reconstruct_cxy[:,:,1]) > 0)

            logits_cxy = self.reconstruct_cxy(sequence_output) # (b,s,2)
            logits_cxy = torch.sigmoid(logits_cxy)

            # import pdb;pdb.set_trace()
            active_logits_cxy = logits_cxy[valid_cxy]
            activate_labels_cxy = labels_reconstruct_cxy[valid_cxy]

            dxy_margin = 0.003
            loss_cxy = torch.mean(torch.clamp(torch.abs(active_logits_cxy - activate_labels_cxy) - dxy_margin, 0))
            loss_cxy = loss_cxy * 10

            loss += loss_cxy
            print('loss_reconstruct_cxy: ', loss_cxy)

        if pair_select_indexs is not None:
            # geo_feats = self.pair_feat_extractor(sequence_output)
            geo_feats = sequence_output
            # loss_pair = self.pair_geometric_head(geo_feats, pair_select_indexs, pair_direction_labels, pair_distance_labels)
            loss_set = self.multi_pairs_geometric_head(geo_feats, multipair_select_indexs, multipair_direction_labels,
                                                        multipair_sample_indexs, multipair_sample_labels)

            # loss += (loss_pair * 0.2 + loss_set)
            loss +=  loss_set
            # print('loss_pair: ', loss_pair)
            print('loss_set: ', loss_set)

        if labels_relative_position is not None:
            # t1 = time.time()
            # feats_cxy : (b,s,hidden)
            if pixel_values is not None:
                active_feats = feats_cxy[:,:-197,:] # (b, 512, hidden)
            else:
                active_feats = feats_cxy
            
            b, seq, hidden = active_feats.shape
            all_logits_position = []
            all_logits_flag = []
            for i in range(b):
                
                valid_feats = active_feats[i][line_start_marker[i]==1] # (n, hidden)
                n = len(valid_feats)

                xx = valid_feats.permute(1,0).unsqueeze(-1).expand(-1,-1,n) # (hidden, n, n)
                diff = torch.cat([xx, xx.permute(0,2,1)], dim=0) # (2*hidden, n, n)
                diff = diff.permute(1,2,0) # (n,n,2*hidden)

                active_logits_position = self.classifier_relative_position(diff).reshape(-1, 9)
                active_logits_flag = self.classifier_relative_flag(diff).reshape(-1, 2)

                all_logits_position.append(active_logits_position)
                all_logits_flag.append(active_logits_flag)
            
            all_logits_position = torch.cat(all_logits_position, dim=0)
            all_logits_flag = torch.cat(all_logits_flag, dim=0)
            # import pdb;pdb.set_trace()
            valid_label_flag = labels_relative_position>=0 # 排除-1的情况 [0,0,0,0]
            loss_relation_position = loss_fct(all_logits_position[valid_label_flag], labels_relative_position[valid_label_flag])
            loss_relation_flag = loss_fct_flag(all_logits_flag, labels_relative_flag)

            loss += loss_relation_position + loss_relation_flag
            print('loss_relation_position: ', loss_relation_position)
            print('loss_relation_flag: ', loss_relation_flag)
            # t2 = time.time()
            # print(f'time labels_relative_position: {t2-t1}')

        if labels_diff_cxy is not None: # 相对位置分类
            # import pdb;pdb.set_trace()
            logits_cxy = feats_cxy # (b,s,hidden)

            if pixel_values is not None:
                active_logits_cxy = logits_cxy[:,:-197,:] # (b, 512, hidden)
            else:
                active_logits_cxy = logits_cxy
            b, seq, hidden = active_logits_cxy.shape
            xx = active_logits_cxy.permute(0, 2, 1).unsqueeze(-1).expand(-1,-1,-1,seq) # (b, hidden, seq, seq)
            diff = xx - xx.permute(0,1,3,2) # (b, hidden, seq, seq)
            diff = diff.permute(0,2,3,1) # (b, seq, seq, hidden)
            
            active_logits_diff = self.classifier_diff_cxy(diff).reshape(-1,9) # (b, seq, seq, 18) -> (-1, 9)

            loss_diff_cxy=loss_fct(active_logits_diff, labels_diff_cxy.reshape(-1))

            loss += loss_diff_cxy
            print('loss_diff_cxy: ', loss_diff_cxy)
        if labels_split_cxy is not None:

            logits_cxy = self.classifier_split_cxy(feats_cxy) # (b,s,2)
            active_logits_cxy = logits_cxy.view(-1, 16)
            
            loss_split_cxy = loss_fct(active_logits_cxy, labels_split_cxy)

            loss += loss_split_cxy
            print('loss_split_cxy: ', loss_split_cxy)


        if label_groupids is not None:
            from .triplet_loss import triplet_loss

            feats = self.classifier_group(sequence_output) # (b, s, hidden)
            if pixel_values is not None:
                text_feats = feats[:,:-197,:] # (b, 512, hidden)
            else:
                text_feats = feats
            b, seq, hidden = text_feats.shape
            loss_group = 0
            # import pdb;pdb.set_trace()
            for feat, target in zip(text_feats, label_groupids):
                activate_target = target[target >= 0]
                active_feat = feat[target >= 0]
                if len(activate_target) > 0:
                    loss_tmp = triplet_loss(active_feat, activate_target, margin=0.3, norm_feat=True, hard_mining=False)
                    loss_group += loss_tmp
            loss_group = loss_group / b * 8
            loss += loss_group
            print('loss_group: ', loss_group)

        # import pdb;pdb.set_trace()

        predictions_mlm=torch.argmax(logits_mlm, dim=2)
        predictions_mim = torch.argmax(logits_mim, dim=2)
        predictions_wpa = torch.argmax(logits_wpa, dim=2)
        predictions=torch.cat([predictions_mlm,predictions_mim,predictions_wpa],dim=1)
        # predictions = feats_cxy

        # return MaskedLMOutput(
        #     loss=loss,
        #     logits=predictions,
        #     hidden_states=outputs.hidden_states,
        #     attentions=outputs.attentions,
        # )
        return MaskedLMLossOutput(
            loss=loss,
            logits=predictions,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            loss_dict=loss_dict,
        )

class MLMClassifier(nn.Module):
    """
    Head for sentence-level classification tasks.
    Reference: RobertaClassificationHead
    """

    def __init__(self, dropout_rate, in_size,out_size):
        super().__init__()
        self.dense = nn.Linear(in_size, in_size)
        self.dropout = nn.Dropout(dropout_rate)
        self.out_proj = nn.Linear(in_size, out_size)

    def forward(self, x):
        # x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
        # x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x

class LayoutExtractor(nn.Module):
    """
    Head for sentence-level classification tasks.
    Reference: RobertaClassificationHead
    """

    def __init__(self, dropout_rate, in_size):
        super().__init__()
        self.dense = nn.Linear(in_size, in_size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return x


class PairGeometricHead(nn.Module):
    def __init__(self, hidden_size, out=2):
        super(PairGeometricHead, self).__init__()
        
        # new_hidden_size = hidden_size
        new_hidden_size = hidden_size//2
        self.rel_layer = nn.Linear(hidden_size, new_hidden_size)

        self.bilinear = nn.Bilinear(new_hidden_size, new_hidden_size, out, bias=False)

        self.direction_project = nn.Linear(new_hidden_size*2, 9)

        self.loss_func = CrossEntropyLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, feats, pair_select_indexs, pair_direction_labels, pair_distance_labels):
        # feats: (b, n, dim)
        # pair_select_indexs: (b, 32, 2)
        # pair_direction_labels: (b, 32)
        # pair_distance_labels: (b, 32)
        # import pdb;pdb.set_trace()
        feats = self.rel_layer(feats)
        
        head_feat = torch.gather(feats, dim=1, index=pair_select_indexs[:,:,0:1].expand(-1, -1, feats.size(-1)))
        tail_feat = torch.gather(feats, dim=1, index=pair_select_indexs[:,:,1:2].expand(-1, -1, feats.size(-1)))
        rel_blk = self.bilinear(head_feat, tail_feat).squeeze(-1) # [batch_size, block_num*block_num]

        hidden_states = torch.concat([head_feat, tail_feat], dim=-1)
        logit_direction = self.direction_project(hidden_states)
        loss_direction = self.loss_func(logit_direction.reshape(-1,9), pair_direction_labels.reshape(-1))

        # import pdb;pdb.set_trace()
        loss_distant = self.bce_loss(rel_blk.reshape(-1), pair_distance_labels.reshape(-1).float())

        loss = loss_direction + loss_distant
        print('loss_direction: ', loss_direction)
        print('loss_distant: ', loss_distant)
        return loss



from torch.nn import TransformerDecoderLayer, TransformerDecoder
# from .transformer_local import TransformerDecoderLayer, TransformerDecoder
class MultiPairsGeometricHeadEXPv2(nn.Module):
    def __init__(self, hidden_size):
        super(MultiPairsGeometricHeadEXPv2, self).__init__()
        self.rel_layer = nn.Linear(hidden_size*2, hidden_size)

        # enc_layer = nn.TransformerEncoderLayer(
        #     hidden_size, 2, hidden_size, batch_first=True)  # 96
        # self.trenc = nn.TransformerEncoder(enc_layer, 1)  # 2
        # dec_layer = TransformerDecoderLayer(
        #     hidden_size, 2, hidden_size, batch_first=True, self_attn=False)  # 96
        dec_layer = TransformerDecoderLayer(
            hidden_size, 2, hidden_size, batch_first=True)  # 96
        self.trdec = TransformerDecoder(dec_layer, 1) # 1
        self.fc = nn.Linear(hidden_size, 2)

        self.loss_func = CrossEntropyLoss()
        # self.loss_func = nn.BCEWithLogitsLoss()

    def forward(self, feats, multipair_select_indexs, multipair_direction_labels, multipair_sample_indexs, multipair_sample_labels):
        # feats: (b, n, dim)
        # multipair_select_indexs: (b, 40, 2)
        # multipair_direction_labels: (b, 40)
        # import pdb;pdb.set_trace()
        h_hidden_states = torch.gather(feats, dim=1, index=multipair_select_indexs[:,:,0:1].expand(-1, -1, feats.size(-1)))
        t_hidden_states = torch.gather(feats, dim=1, index=multipair_select_indexs[:,:,1:2].expand(-1, -1, feats.size(-1)))

        hidden_states = torch.concat([h_hidden_states, t_hidden_states], dim=-1)
        hidden_states = self.rel_layer(hidden_states)

        if multipair_sample_indexs is not None:

            sample_h_hidden_states = torch.gather(feats, dim=1, index=multipair_sample_indexs[:,:,0:1].expand(-1, -1, feats.size(-1)))
            sample_t_hidden_states = torch.gather(feats, dim=1, index=multipair_sample_indexs[:,:,1:2].expand(-1, -1, feats.size(-1)))

            sample_hidden_states = torch.concat([sample_h_hidden_states, sample_t_hidden_states], dim=-1)
            sample_hidden_states = self.rel_layer(sample_hidden_states)

            # sample_hidden_states = self.trenc(sample_hidden_states)
            # hidden_states = self.trenc(hidden_states)

            refined_pair = self.trdec(sample_hidden_states, hidden_states)
            logits_ref = self.fc(refined_pair).squeeze()
            loss = self.loss_func(logits_ref.reshape(-1,2), multipair_sample_labels.reshape(-1))
            # loss = self.loss_func(logits_ref.reshape(-1), multipair_sample_labels.reshape(-1).float())

        else:
            # hidden_states = self.trenc(hidden_states)
            refined_pair = self.trdec(hidden_states, hidden_states)
            logits_ref = self.fc(refined_pair).squeeze()

            loss = self.loss_func(logits_ref.reshape(-1,2), multipair_direction_labels.reshape(-1))
            # loss = self.loss_func(logits_ref.reshape(-1), multipair_direction_labels.reshape(-1).float())
        
        return loss