import copy
import math
import os
import re
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import PIL
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageOps
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.swin_transformer import SwinTransformer
from torchvision import transforms
from torchvision.transforms.functional import resize, rotate
from transformers import (LayoutLMv3Config, LayoutLMv3Model,
                          LayoutLMv3PreTrainedModel, LayoutLMv3Processor,
                          LayoutLMv3Tokenizer, LayoutXLMProcessor, MBartConfig,
                          MBartForCausalLM, RobertaTokenizer,
                          XLMRobertaTokenizer, LayoutLMv2PreTrainedModel)
from transformers.file_utils import ModelOutput
from transformers.modeling_outputs import (SequenceClassifierOutput,
                                           TokenClassifierOutput)
from transformers.modeling_utils import PretrainedConfig, PreTrainedModel

from .ERNIELayout import (ErnieLayoutConfig, ErnieLayoutForQuestionAnswering,
                          ErnieLayoutForSequenceClassification,
                          ErnieLayoutForTokenClassification, ErnieLayoutModel,
                          ErnieLayoutModelEXP, ErnieLayoutPretrainedModel)
from .LayoutLMv3 import *
from .VLDoc import GeoVLDocModel, LayoutRobertaPreTrainedModel, TransformerDecoderLayer, TransformerDecoder


class SwinEncoder(nn.Module):
    r"""
    Donut encoder based on SwinTransformer
    Set the initial weights and configuration with a pretrained SwinTransformer and then
    modify the detailed configurations as a Donut Encoder

    Args:
        input_size: Input image size (width, height)
        align_long_axis: Whether to rotate image if height is greater than width
        window_size: Window size(=patch size) of SwinTransformer
        encoder_layer: Number of layers of SwinTransformer encoder
        name_or_path: Name of a pretrained model name either registered in huggingface.co. or saved in local.
                      otherwise, `swin_base_patch4_window12_384` will be set (using `timm`).
    """

    def __init__(
        self,
        input_size: List[int],
        align_long_axis: bool,
        window_size: int,
        encoder_layer: List[int],
        name_or_path: Union[str, bytes, os.PathLike] = None,
    ):
        super().__init__()
        self.input_size = input_size
        self.align_long_axis = align_long_axis
        self.window_size = window_size
        self.encoder_layer = encoder_layer

        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
            ]
        )

        self.model = SwinTransformer(
            img_size=self.input_size,
            depths=self.encoder_layer,
            window_size=self.window_size,
            patch_size=4,
            embed_dim=128,
            num_heads=[4, 8, 16, 32],
            num_classes=0,
        )

        # weight init with swin
        if not name_or_path:
            swin_state_dict = timm.create_model("swin_base_patch4_window12_384", pretrained=True).state_dict()
            new_swin_state_dict = self.model.state_dict()
            for x in new_swin_state_dict:
                if x.endswith("relative_position_index") or x.endswith("attn_mask"):
                    pass
                elif (
                    x.endswith("relative_position_bias_table")
                    and self.model.layers[0].blocks[0].attn.window_size[0] != 12
                ):
                    pos_bias = swin_state_dict[x].unsqueeze(0)[0]
                    old_len = int(math.sqrt(len(pos_bias)))
                    new_len = int(2 * window_size - 1)
                    pos_bias = pos_bias.reshape(1, old_len, old_len, -1).permute(0, 3, 1, 2)
                    pos_bias = F.interpolate(pos_bias, size=(new_len, new_len), mode="bicubic", align_corners=False)
                    new_swin_state_dict[x] = pos_bias.permute(0, 2, 3, 1).reshape(1, new_len ** 2, -1).squeeze(0)
                else:
                    new_swin_state_dict[x] = swin_state_dict[x]
            self.model.load_state_dict(new_swin_state_dict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, num_channels, height, width)
        """
        # 相较于官方transformer的实现，未添加位置信息，剔除了head分类头
        x = self.model.patch_embed(x)
        x = self.model.pos_drop(x)
        x = self.model.layers(x)
        return x

    def prepare_input(self, img: PIL.Image.Image, random_padding: bool = False) -> torch.Tensor:
        """
        Convert PIL Image to tensor according to specified input_size after following steps below:
            - resize
            - rotate (if align_long_axis is True and image is not aligned longer axis with canvas)
            - pad
        """
        img = img.convert("RGB")
        if self.align_long_axis and (
            (self.input_size[0] > self.input_size[1] and img.width > img.height)
            or (self.input_size[0] < self.input_size[1] and img.width < img.height)
        ):
            img = rotate(img, angle=-90, expand=True)
        img = resize(img, min(self.input_size))
        img.thumbnail((self.input_size[1], self.input_size[0]))
        delta_width = self.input_size[1] - img.width
        delta_height = self.input_size[0] - img.height
        if random_padding:
            pad_width = np.random.randint(low=0, high=delta_width + 1)
            pad_height = np.random.randint(low=0, high=delta_height + 1)
        else:
            pad_width = delta_width // 2
            pad_height = delta_height // 2
        padding = (
            pad_width,
            pad_height,
            delta_width - pad_width,
            delta_height - pad_height,
        )
        return self.to_tensor(ImageOps.expand(img, padding))


class BARTDecoder(nn.Module):
    """
    Donut Decoder based on Multilingual BART
    Set the initial weights and configuration with a pretrained multilingual BART model,
    and modify the detailed configurations as a Donut decoder

    Args:
        decoder_layer:
            Number of layers of BARTDecoder
        max_position_embeddings:
            The maximum sequence length to be trained
        name_or_path:
            Name of a pretrained model name either registered in huggingface.co. or saved in local,
            otherwise, `hyunwoongko/asian-bart-ecjk` will be set (using `transformers`)
    """

    def __init__(
        self, decoder_layer: int, max_position_embeddings: int, name_or_path: Union[str, bytes, os.PathLike] = None
    ):
        super().__init__()
        self.decoder_layer = decoder_layer
        self.max_position_embeddings = max_position_embeddings

        self.tokenizer = XLMRobertaTokenizer.from_pretrained(
            "hyunwoongko/asian-bart-ecjk" if not name_or_path else name_or_path
        )

        self.model = MBartForCausalLM(
            config=MBartConfig(
                is_decoder=True,
                is_encoder_decoder=False,
                add_cross_attention=True,
                decoder_layers=self.decoder_layer,
                max_position_embeddings=self.max_position_embeddings,
                vocab_size=len(self.tokenizer),
                scale_embedding=True,
                add_final_layer_norm=True,
            )
        )
        self.model.forward = self.forward  # to get cross attentions and utilize `generate` function

        self.model.config.is_encoder_decoder = True  # to get cross-attention
        self.add_special_tokens(["<sep/>"])  # <sep/> is used for representing a list in a JSON
        self.model.model.decoder.embed_tokens.padding_idx = self.tokenizer.pad_token_id
        self.model.prepare_inputs_for_generation = self.prepare_inputs_for_inference

        # weight init with asian-bart
        if not name_or_path:
            bart_state_dict = MBartForCausalLM.from_pretrained("hyunwoongko/asian-bart-ecjk").state_dict()
            new_bart_state_dict = self.model.state_dict()
            for x in new_bart_state_dict:
                if x.endswith("embed_positions.weight") and self.max_position_embeddings != 1024:
                    new_bart_state_dict[x] = torch.nn.Parameter(
                        self.resize_bart_abs_pos_emb(
                            bart_state_dict[x],
                            self.max_position_embeddings
                            + 2,  # https://github.com/huggingface/transformers/blob/v4.11.3/src/transformers/models/mbart/modeling_mbart.py#L118-L119
                        )
                    )
                elif x.endswith("embed_tokens.weight") or x.endswith("lm_head.weight"):
                    new_bart_state_dict[x] = bart_state_dict[x][: len(self.tokenizer), :]
                else:
                    new_bart_state_dict[x] = bart_state_dict[x]
            self.model.load_state_dict(new_bart_state_dict)

    def add_special_tokens(self, list_of_tokens: List[str]):
        """
        Add special tokens to tokenizer and resize the token embeddings
        """
        newly_added_num = self.tokenizer.add_special_tokens({"additional_special_tokens": sorted(set(list_of_tokens))})
        if newly_added_num > 0:
            self.model.resize_token_embeddings(len(self.tokenizer))

    def prepare_inputs_for_inference(self, input_ids: torch.Tensor, encoder_outputs: torch.Tensor, past=None, use_cache: bool = None, attention_mask: torch.Tensor = None):
        """
        Args:
            input_ids: (batch_size, sequence_lenth)
        Returns:
            input_ids: (batch_size, sequence_length)
            attention_mask: (batch_size, sequence_length)
            encoder_hidden_states: (batch_size, sequence_length, embedding_dim)
        """
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id).long()
        if past is not None:
            input_ids = input_ids[:, -1:]
        output = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past,
            "use_cache": use_cache,
            "encoder_hidden_states": encoder_outputs.last_hidden_state,
        }
        return output

    def forward(
        self,
        input_ids,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = None,
        output_attentions: Optional[torch.Tensor] = None,
        output_hidden_states: Optional[torch.Tensor] = None,
        return_dict: bool = None,
    ):
        """
        A forward fucntion to get cross attentions and utilize `generate` function

        Source:
        https://github.com/huggingface/transformers/blob/v4.11.3/src/transformers/models/mbart/modeling_mbart.py#L1669-L1810

        Args:
            input_ids: (batch_size, sequence_length)
            attention_mask: (batch_size, sequence_length)
            encoder_hidden_states: (batch_size, sequence_length, hidden_size)

        Returns:
            loss: (1, )
            logits: (batch_size, sequence_length, hidden_dim)
            hidden_states: (batch_size, sequence_length, hidden_size)
            decoder_attentions: (batch_size, num_heads, sequence_length, sequence_length)
            cross_attentions: (batch_size, num_heads, sequence_length, sequence_length)
        """
        output_attentions = output_attentions if output_attentions is not None else self.model.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.model.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.model.config.use_return_dict
        outputs = self.model.model.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        logits = self.model.lm_head(outputs[0])

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, self.model.config.vocab_size), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return ModelOutput(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            decoder_attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
        )

    @staticmethod
    def resize_bart_abs_pos_emb(weight: torch.Tensor, max_length: int) -> torch.Tensor:
        """
        Resize position embeddings
        Truncate if sequence length of Bart backbone is greater than given max_length,
        else interpolate to max_length
        """
        if weight.shape[0] > max_length:
            weight = weight[:max_length, ...]
        else:
            weight = (
                F.interpolate(
                    weight.permute(1, 0).unsqueeze(0),
                    size=max_length,
                    mode="linear",
                    align_corners=False,
                )
                .squeeze(0)
                .permute(1, 0)
            )
        return weight


class Decoder(nn.Module):
    """
    Donut Decoder based on Multilingual BART
    Set the initial weights and configuration with a pretrained multilingual BART model,
    and modify the detailed configurations as a Donut decoder

    Args:
        decoder_layer:
            Number of layers of BARTDecoder
        max_position_embeddings:
            The maximum sequence length to be trained
        name_or_path:
            Name of a pretrained model name either registered in huggingface.co. or saved in local,
            otherwise, `hyunwoongko/asian-bart-ecjk` will be set (using `transformers`)
    """

    def __init__(
        self, decoder_layer: int, max_position_embeddings: int, name_or_path: Union[str, bytes, os.PathLike] = None
    ):
        super().__init__()
        self.decoder_layer = decoder_layer
        self.max_position_embeddings = max_position_embeddings

        # self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base" if not name_or_path else name_or_path)

        # self.tokenizer = BertTokenizer.from_pretrained("fnlp/bart-large-chinese" if not name_or_path else name_or_path)
        self.tokenizer = XLMRobertaTokenizer.from_pretrained("hyunwoongko/asian-bart-ecjk" if not name_or_path else name_or_path)
        if self.tokenizer.eos_token is None:
            print('========eos_token is None, update it.========')
            self.tokenizer.eos_token = self.tokenizer.sep_token

        self.model = MBartForCausalLM(
            config=MBartConfig(
                d_model=768,
                is_decoder=True,
                is_encoder_decoder=False,
                add_cross_attention=True,
                decoder_layers=self.decoder_layer,
                max_position_embeddings=self.max_position_embeddings,
                vocab_size=len(self.tokenizer),
                scale_embedding=True,
                add_final_layer_norm=True,
            )
        )
        # self.add_rare_words(rare_words='/mnt/cncv_zhangbei_nas/xiaoxing/donut/dataset/chars.txt')
        self.model.forward = self.forward  # to get cross attentions and utilize `generate` function
        self.model.config.is_encoder_decoder = True  # to get cross-attention
        self.add_special_tokens(["<sep/>"])  # <sep/> is used for representing a list in a JSON
        self.model.model.decoder.embed_tokens.padding_idx = self.tokenizer.pad_token_id
        self.model.prepare_inputs_for_generation = self.prepare_inputs_for_inference

        # weight init
        # if not name_or_path:
        #     # bart_state_dict = MBartForCausalLM.from_pretrained("facebook/mbart-large-50").state_dict()
        #     bart_state_dict = MBartForCausalLM.from_pretrained("hyunwoongko/asian-bart-ecjk").state_dict()
        #     new_bart_state_dict = self.model.state_dict()
        #     for x in new_bart_state_dict:
        #         if x.endswith("embed_positions.weight") and self.max_position_embeddings != 1024:
        #             new_bart_state_dict[x] = torch.nn.Parameter(
        #                 self.resize_bart_abs_pos_emb(
        #                     bart_state_dict[x],
        #                     self.max_position_embeddings
        #                     + 2,  # https://github.com/huggingface/transformers/blob/v4.11.3/src/transformers/models/mbart/modeling_mbart.py#L118-L119
        #                 )
        #             )
        #         elif x.endswith("embed_tokens.weight") or x.endswith("lm_head.weight"):
        #             new_bart_state_dict[x] = bart_state_dict[x][: len(self.tokenizer), :]
        #         else:
        #             new_bart_state_dict[x] = bart_state_dict[x]
        #     self.model.load_state_dict(new_bart_state_dict)

    def add_special_tokens(self, list_of_tokens: List[str]):
        """
        Add special tokens to tokenizer and resize the token embeddings
        """
        newly_added_num = self.tokenizer.add_special_tokens({"additional_special_tokens": sorted(set(list_of_tokens))})
        if newly_added_num > 0:
            self.model.resize_token_embeddings(len(self.tokenizer))

    def add_rare_words(self, rare_words):
        print(f'tokenizers length: {len(self.tokenizer)}')
        with open(rare_words, 'r') as f:
            words = f.readlines()
        words = list(map(lambda x: x.strip(), words))
        newly_added_num = self.tokenizer.add_tokens(words)
        if newly_added_num > 0:
            self.model.resize_token_embeddings(len(self.tokenizer))
        print(f'added rare words, tokenizers length: {len(self.tokenizer)}')

    def prepare_inputs_for_inference(self, input_ids: torch.Tensor, encoder_outputs: torch.Tensor, past=None, use_cache: bool = None, attention_mask: torch.Tensor = None):
        """
        Args:
            input_ids: (batch_size, sequence_lenth)
        Returns:
            input_ids: (batch_size, sequence_length)
            attention_mask: (batch_size, sequence_length)
            encoder_hidden_states: (batch_size, sequence_length, embedding_dim)
        """
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id).long()
        if past is not None:
            input_ids = input_ids[:, -1:]
        output = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past,
            "use_cache": use_cache,
            "encoder_hidden_states": encoder_outputs.last_hidden_state,
        }
        return output

    def forward(
        self,
        input_ids,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = None,
        output_attentions: Optional[torch.Tensor] = None,
        output_hidden_states: Optional[torch.Tensor] = None,
        return_dict: bool = None,
    ):
        """
        A forward fucntion to get cross attentions and utilize `generate` function

        Source:
        https://github.com/huggingface/transformers/blob/v4.11.3/src/transformers/models/mbart/modeling_mbart.py#L1669-L1810

        Args:
            input_ids: (batch_size, sequence_length)
            attention_mask: (batch_size, sequence_length)
            encoder_hidden_states: (batch_size, sequence_length, hidden_size)

        Returns:
            loss: (1, )
            logits: (batch_size, sequence_length, hidden_dim)
            hidden_states: (batch_size, sequence_length, hidden_size)
            decoder_attentions: (batch_size, num_heads, sequence_length, sequence_length)
            cross_attentions: (batch_size, num_heads, sequence_length, sequence_length)
        """
        output_attentions = output_attentions if output_attentions is not None else self.model.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.model.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.model.config.use_return_dict
        outputs = self.model.model.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        logits = self.model.lm_head(outputs[0])

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, self.model.config.vocab_size), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return ModelOutput(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            decoder_attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
        )

    @staticmethod
    def resize_bart_abs_pos_emb(weight: torch.Tensor, max_length: int) -> torch.Tensor:
        """
        Resize position embeddings
        Truncate if sequence length of Bart backbone is greater than given max_length,
        else interpolate to max_length
        """
        if weight.shape[0] > max_length:
            weight = weight[:max_length, ...]
        else:
            weight = (
                F.interpolate(
                    weight.permute(1, 0).unsqueeze(0),
                    size=max_length,
                    mode="linear",
                    align_corners=False,
                )
                .squeeze(0)
                .permute(1, 0)
            )
        return weight


class DonutConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`DonutModel`]. It is used to
    instantiate a Donut model according to the specified arguments, defining the model architecture

    Args:
        input_size:
            Input image size (canvas size) of Donut.encoder, SwinTransformer in this codebase
        align_long_axis:
            Whether to rotate image if height is greater than width
        window_size:
            Window size of Donut.encoder, SwinTransformer in this codebase
        encoder_layer:
            Depth of each Donut.encoder Encoder layer, SwinTransformer in this codebase
        decoder_layer:
            Number of hidden layers in the Donut.decoder, such as BART
        max_position_embeddings
            Trained max position embeddings in the Donut decoder,
            if not specified, it will have same value with max_length
        max_length:
            Max position embeddings(=maximum sequence length) you want to train
        name_or_path:
            Name of a pretrained model name either registered in huggingface.co. or saved in local
    """

    model_type = "donut"

    def __init__(
        self,
        input_size: List[int] = [2560, 1920],
        align_long_axis: bool = False,
        window_size: int = 10,
        encoder_layer: List[int] = [2, 2, 14, 2],
        decoder_layer: int = 4,
        max_position_embeddings: int = None,
        max_length: int = 1536,
        name_or_path: Union[str, bytes, os.PathLike] = "",
        **kwargs,
    ):
        super().__init__()
        self.input_size = input_size
        self.align_long_axis = align_long_axis
        self.window_size = window_size
        self.encoder_layer = encoder_layer
        self.decoder_layer = decoder_layer
        self.max_position_embeddings = max_length if max_position_embeddings is None else max_position_embeddings
        self.max_length = max_length
        self.name_or_path = name_or_path


class LayoutLMv3MultiHeadConfig(LayoutLMv3Config):
    r"""
    This is the configuration class to store the configuration of a [`DonutModel`]. It is used to
    instantiate a Donut model according to the specified arguments, defining the model architecture

    Args:
        input_size:
            Input image size (canvas size) of Donut.encoder, SwinTransformer in this codebase
        align_long_axis:
            Whether to rotate image if height is greater than width
        window_size:
            Window size of Donut.encoder, SwinTransformer in this codebase
        encoder_layer:
            Depth of each Donut.encoder Encoder layer, SwinTransformer in this codebase
        decoder_layer:
            Number of hidden layers in the Donut.decoder, such as BART
        max_position_embeddings
            Trained max position embeddings in the Donut decoder,
            if not specified, it will have same value with max_length
        max_length:
            Max position embeddings(=maximum sequence length) you want to train
        name_or_path:
            Name of a pretrained model name either registered in huggingface.co. or saved in local
    """

    model_type = "layoutlmv3_multihead"

    def __init__(
        self,
        num_token_labels,
        num_seq_labels,
        **kwargs,
    ):
        super().__init__()
        self.num_seq_labels = num_seq_labels
        self.num_token_labels = num_token_labels


class DonutModel(PreTrainedModel):
    r"""
    Donut: an E2E OCR-free Document Understanding Transformer.
    The encoder maps an input document image into a set of embeddings,
    the decoder predicts a desired token sequence, that can be converted to a structured format,
    given a prompt and the encoder output embeddings
    """
    config_class = DonutConfig
    base_model_prefix = "donut"

    def __init__(self, config: DonutConfig):
        super().__init__(config)
        self.config = config
        self.encoder = SwinEncoder(
            input_size=self.config.input_size,
            align_long_axis=self.config.align_long_axis,
            window_size=self.config.window_size,
            encoder_layer=self.config.encoder_layer,
            name_or_path=self.config.name_or_path,
        )
        self.decoder = BARTDecoder(
            max_position_embeddings=self.config.max_position_embeddings,
            decoder_layer=self.config.decoder_layer,
            name_or_path=self.config.name_or_path,
        )

    def forward(self, image_tensors: torch.Tensor, decoder_input_ids: torch.Tensor, decoder_labels: torch.Tensor):
        """
        Calculate a loss given an input image and a desired token sequence,
        the model will be trained in a teacher-forcing manner

        Args:
            image_tensors: (batch_size, num_channels, height, width)
            decoder_input_ids: (batch_size, sequence_length, embedding_dim)
            decode_labels: (batch_size, sequence_length)
        """
        encoder_outputs = self.encoder(image_tensors)
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_outputs,
            labels=decoder_labels,
        )
        return decoder_outputs

    def _forward(self, image_tensors, prompt_tensors):
        # 自定义forward函数，用于转出onnx
        # prompt_tensors = self.decoder.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        # device = torch.device("cuda")
        # image_tensors = image_tensors.half()
        # image_tensors = image_tensors.to(device)
        last_hidden_state = self.encoder(image_tensors)

        encoder_outputs = ModelOutput(last_hidden_state=last_hidden_state, attentions=None)

        if len(encoder_outputs.last_hidden_state.size()) == 1:
            encoder_outputs.last_hidden_state = encoder_outputs.last_hidden_state.unsqueeze(0)
        if len(prompt_tensors.size()) == 1:
            prompt_tensors = prompt_tensors.unsqueeze(0)

        # get decoder output
        decoder_output = self.decoder.model.generate(
            decoder_input_ids=prompt_tensors,
            encoder_outputs=encoder_outputs,
            min_length=50,
            max_length=self.config.max_length,
            early_stopping=True,
            pad_token_id=self.decoder.tokenizer.pad_token_id,
            eos_token_id=self.decoder.tokenizer.eos_token_id,
            use_cache=True,
            num_beams=1,
            bad_words_ids=[[self.decoder.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
            output_attentions=False,
        )
        return decoder_output.sequences
        # output = []
        # for seq in self.decoder.tokenizer.batch_decode(decoder_output.sequences):
        #     seq = seq.replace(self.decoder.tokenizer.eos_token, "").replace(self.decoder.tokenizer.pad_token, "")
        #     seq = re.sub(r"<.*?>", "", seq, count=1).strip()  # remove first task start token

        #     # output.append(self.token2json(seq))
        #     output.append(seq)
        # # output = torch.Tensor(output)
        # return "1,5,5"

    def inference(
        self,
        image: PIL.Image = None,
        prompt: str = None,
        image_tensors: Optional[torch.Tensor] = None,
        prompt_tensors: Optional[torch.Tensor] = None,
        return_json: bool = True,
        return_attentions: bool = False,
    ):
        """
        Generate a token sequence in an auto-regressive manner,
        the generated token sequence is convereted into an ordered JSON format

        Args:
            image: input document image (PIL.Image)
            prompt: task prompt (string) to guide Donut Decoder generation
            image_tensors: (1, num_channels, height, width)
                convert prompt to tensor if image_tensor is not fed
            prompt_tensors: (1, sequence_length)
                convert image to tensor if prompt_tensor is not fed
        """
        # prepare backbone inputs (image and prompt)
        if image is None and image_tensors is None:
            raise ValueError("Expected either image or image_tensors")
        if all(v is None for v in {prompt, prompt_tensors}):
            raise ValueError("Expected either prompt or prompt_tensors")

        if image_tensors is None:
            image_tensors = self.encoder.prepare_input(image).unsqueeze(0)

        if self.device.type == "cuda":  # half is not compatible in cpu implementation.
            image_tensors = image_tensors.half()
            image_tensors = image_tensors.to(self.device)

        if prompt_tensors is None:
            prompt_tensors = self.decoder.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]

        prompt_tensors = prompt_tensors.to(self.device)

        last_hidden_state = self.encoder(image_tensors)
        if self.device.type != "cuda":
            last_hidden_state = last_hidden_state.to(torch.float32)

        encoder_outputs = ModelOutput(last_hidden_state=last_hidden_state, attentions=None)

        if len(encoder_outputs.last_hidden_state.size()) == 1:
            encoder_outputs.last_hidden_state = encoder_outputs.last_hidden_state.unsqueeze(0)
        if len(prompt_tensors.size()) == 1:
            prompt_tensors = prompt_tensors.unsqueeze(0)

        # get decoder output
        decoder_output = self.decoder.model.generate(
            decoder_input_ids=prompt_tensors,
            encoder_outputs=encoder_outputs,
            max_length=self.config.max_length,
            early_stopping=True,
            pad_token_id=self.decoder.tokenizer.pad_token_id,
            eos_token_id=self.decoder.tokenizer.eos_token_id,
            use_cache=True,
            num_beams=1,
            bad_words_ids=[[self.decoder.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
            output_attentions=return_attentions,
        )

        output = {"predictions": list()}
        for seq in self.decoder.tokenizer.batch_decode(decoder_output.sequences):
            seq = seq.replace(self.decoder.tokenizer.eos_token, "").replace(self.decoder.tokenizer.pad_token, "")
            seq = re.sub(r"<.*?>", "", seq, count=1).strip()  # remove first task start token
            if return_json:
                output["predictions"].append(self.token2json(seq))
            else:
                output["predictions"].append(seq)

        if return_attentions:
            output["attentions"] = {
                "self_attentions": decoder_output.decoder_attentions,
                "cross_attentions": decoder_output.cross_attentions,
            }

        return output

    def json2token(self, obj: Any, update_special_tokens_for_json_key: bool = True, sort_json_key: bool = True):
        """
        Convert an ordered JSON object into a token sequence
        """
        if type(obj) == dict:
            if len(obj) == 1 and "text_sequence" in obj:
                return obj["text_sequence"]
            else:
                output = ""
                if sort_json_key:
                    keys = sorted(obj.keys(), reverse=True)
                else:
                    keys = obj.keys()
                for k in keys:
                    if update_special_tokens_for_json_key:
                        self.decoder.add_special_tokens([fr"<s_{k}>", fr"</s_{k}>"])
                    output += (
                        fr"<s_{k}>"
                        + self.json2token(obj[k], update_special_tokens_for_json_key, sort_json_key)
                        + fr"</s_{k}>"
                    )
                return output
        elif type(obj) == list:
            return r"<sep/>".join(
                [self.json2token(item, update_special_tokens_for_json_key, sort_json_key) for item in obj]
            )
        else:
            obj = str(obj)
            if f"<{obj}/>" in self.decoder.tokenizer.all_special_tokens:
                obj = f"<{obj}/>"  # for categorical special tokens
            return obj

    def token2json(self, tokens, is_inner_value=False):
        """
        Convert a (generated) token seuqnce into an ordered JSON format
        """
        output = dict()

        while tokens:
            start_token = re.search(r"<s_(.*?)>", tokens, re.IGNORECASE)
            if start_token is None:
                break
            key = start_token.group(1)
            end_token = re.search(fr"</s_{key}>", tokens, re.IGNORECASE)
            start_token = start_token.group()
            if end_token is None:
                tokens = tokens.replace(start_token, "")
            else:
                end_token = end_token.group()
                start_token_escaped = re.escape(start_token)
                end_token_escaped = re.escape(end_token)
                content = re.search(f"{start_token_escaped}(.*?){end_token_escaped}", tokens, re.IGNORECASE)
                if content is not None:
                    content = content.group(1).strip()
                    if r"<s_" in content and r"</s_" in content:  # non-leaf node
                        value = self.token2json(content, is_inner_value=True)
                        if value:
                            if len(value) == 1:
                                value = value[0]
                            output[key] = value
                    else:  # leaf nodes
                        output[key] = []
                        for leaf in content.split(r"<sep/>"):
                            leaf = leaf.strip()
                            if (
                                leaf in self.decoder.tokenizer.get_added_vocab()
                                and leaf[0] == "<"
                                and leaf[-2:] == "/>"
                            ):
                                leaf = leaf[1:-2]  # for categorical special tokens
                            output[key].append(leaf)
                        if len(output[key]) == 1:
                            output[key] = output[key][0]

                tokens = tokens[tokens.find(end_token) + len(end_token):].strip()
                if tokens[:6] == r"<sep/>":  # non-leaf nodes
                    return [output] + self.token2json(tokens[6:], is_inner_value=True)

        if len(output):
            return [output] if is_inner_value else output
        else:
            return [] if is_inner_value else {"text_sequence": tokens}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, bytes, os.PathLike],
        *model_args,
        **kwargs,
    ):
        r"""
        Instantiate a pretrained donut model from a pre-trained model configuration

        Args:
            pretrained_model_name_or_path:
                Name of a pretrained model name either registered in huggingface.co. or saved in local,
                e.g., `naver-clova-ix/donut-base`, or `naver-clova-ix/donut-base-finetuned-rvlcdip`
        """
        model = super(DonutModel, cls).from_pretrained(pretrained_model_name_or_path, revision="official", *model_args, **kwargs)

        # truncate or interplolate position embeddings of donut decoder
        max_length = kwargs.get("max_length", model.config.max_position_embeddings)
        if (
            max_length != model.config.max_position_embeddings
        ):  # if max_length of trained model differs max_length you want to train
            model.decoder.model.model.decoder.embed_positions.weight = torch.nn.Parameter(
                model.decoder.resize_bart_abs_pos_emb(
                    model.decoder.model.model.decoder.embed_positions.weight,
                    max_length
                    + 2,  # https://github.com/huggingface/transformers/blob/v4.11.3/src/transformers/models/mbart/modeling_mbart.py#L118-L119
                )
            )
            model.config.max_position_embeddings = max_length

        return model


class DonutModelv2(PreTrainedModel):
    r"""
    Donut: an E2E OCR-free Document Understanding Transformer.
    The encoder maps an input document image into a set of embeddings,
    the decoder predicts a desired token sequence, that can be converted to a structured format,
    given a prompt and the encoder output embeddings
    """
    config_class = DonutConfig
    # base_model_prefix = "donutv2"

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        model_config = LayoutLMv3Model.from_pretrained("microsoft/layoutlmv3-base").config
        # model_config.num_hidden_layers = 4
        self.layoutlmv3 = LayoutLMv3Model(model_config)

        self.decoder = Decoder(
            max_position_embeddings=config.max_length,
            decoder_layer=config.decoder_layer,
            name_or_path=config.name_or_path,
        )
        # layoutlmv3-base-chinese使用layoutlmv3processor存在bug
        self.processer = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        # self.processer.feature_extractor.size = {"height":config.input_size[0], "width":config.input_size[1]}
        # print("=========update layoutlmv3 tokenizer===========")
        # self.layoutlmv3.resize_token_embeddings(len(self.processer.tokenizer))
        if not config.name_or_path:
            print("===========init encoder state dict=============")
            # encoder_stat_dict = LayoutLMv3Model.from_pretrained("xhyi/layoutlmv3_docvqa_t11c5000").state_dict()
            encoder_stat_dict = LayoutLMv3Model.from_pretrained("microsoft/layoutlmv3-large").state_dict()
            self.layoutlmv3.load_state_dict(encoder_stat_dict, strict=False)

    def forward(self, input_ids, attention_mask, bbox, pixel_values, decoder_input_ids: torch.Tensor, decoder_labels: torch.Tensor):
        """
        Calculate a loss given an input image and a desired token sequence,
        the model will be trained in a teacher-forcing manner

        Args:
            image_tensors: (batch_size, num_channels, height, width)
            decoder_input_ids: (batch_size, sequence_length, embedding_dim)
            decode_labels: (batch_size, sequence_length)
        """
        encoder_outputs = self.layoutlmv3(input_ids=input_ids, attention_mask=attention_mask, bbox=bbox, pixel_values=pixel_values)
        last_hidden_state = encoder_outputs.last_hidden_state
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=last_hidden_state,
            labels=decoder_labels,
        )
        return decoder_outputs

    def inference(
        self,
        sample=None,
        encoding=None,
        prompt: str = None,
        prompt_tensors: Optional[torch.Tensor] = None,
        return_json: bool = True,
        return_attentions: bool = False,
    ):
        """
        Generate a token sequence in an auto-regressive manner,
        the generated token sequence is convereted into an ordered JSON format

        Args:
            image: input document image (PIL.Image)
            prompt: task prompt (string) to guide Donut Decoder generation
            image_tensors: (1, num_channels, height, width)
                convert prompt to tensor if image_tensor is not fed
            prompt_tensors: (1, sequence_length)
                convert image to tensor if prompt_tensor is not fed
        """
        assert encoding is not None or sample is not None
        if sample is not None:
            encoding = self.processer(sample['image'], sample['words'],
                                      boxes=sample['bboxes'],
                                      padding="max_length",
                                      truncation=True,
                                      return_tensors="pt")
        # prepare backbone inputs (image and prompt)
        if all(v is None for v in {prompt, prompt_tensors}):
            raise ValueError("Expected either prompt or prompt_tensors")

        if self.device.type == "cuda":  # half is not compatible in cpu implementation.
            encoding['pixel_values'] = encoding['pixel_values'].half()
            encoding['pixel_values'] = encoding['pixel_values'].to(self.device)
            encoding['input_ids'] = encoding['input_ids'].to(self.device)
            encoding['attention_mask'] = encoding['attention_mask'].to(self.device)
            encoding['bbox'] = encoding['bbox'].to(self.device)
        encoder_outputs = self.layoutlmv3(**encoding)
        if prompt_tensors is None:
            prompt_tensors = self.decoder.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
            # torch.concat([encoding['input_ids'], prompt_tensors])

        prompt_tensors = prompt_tensors.to(self.device)

        if self.device.type != "cuda":
            last_hidden_state = last_hidden_state.to(torch.float32)

        if len(encoder_outputs.last_hidden_state.size()) == 1:
            encoder_outputs.last_hidden_state = encoder_outputs.last_hidden_state.unsqueeze(0)
        if len(prompt_tensors.size()) == 1:
            prompt_tensors = prompt_tensors.unsqueeze(0)
        # get decoder output
        decoder_output = self.decoder.model.generate(
            decoder_input_ids=prompt_tensors,
            encoder_outputs=encoder_outputs,
            max_length=self.config.max_length,
            early_stopping=True,
            pad_token_id=self.decoder.tokenizer.pad_token_id,
            eos_token_id=self.decoder.tokenizer.eos_token_id,
            use_cache=True,
            num_beams=1,
            bad_words_ids=[[self.decoder.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
            output_attentions=return_attentions,
        )

        output = {"predictions": list()}
        for seq in self.decoder.tokenizer.batch_decode(decoder_output.sequences):
            seq = seq.replace(self.decoder.tokenizer.eos_token, "").replace(self.decoder.tokenizer.pad_token, "")
            # seq = seq.replace(" ", "")
            seq = re.sub(r"<.*?>", "", seq, count=1).strip()  # remove first task start token
            if return_json:
                output["predictions"].append(self.token2json(seq))
            else:
                output["predictions"].append(seq)

        if return_attentions:
            output["attentions"] = {
                "self_attentions": decoder_output.decoder_attentions,
                "cross_attentions": decoder_output.cross_attentions,
            }

        return output

    def json2token(self, obj: Any, update_special_tokens_for_json_key: bool = True, sort_json_key: bool = True):
        """
        Convert an ordered JSON object into a token sequence
        """
        if type(obj) == dict:
            if len(obj) == 1 and "text_sequence" in obj:
                return obj["text_sequence"]
            else:
                output = ""
                if sort_json_key:
                    keys = sorted(obj.keys(), reverse=True)
                else:
                    keys = obj.keys()
                for k in keys:
                    if update_special_tokens_for_json_key:
                        self.decoder.add_special_tokens([fr"<s_{k}>", fr"</s_{k}>"])
                    output += (
                        fr"<s_{k}>"
                        + self.json2token(obj[k], update_special_tokens_for_json_key, sort_json_key)
                        + fr"</s_{k}>"
                    )
                return output
        elif type(obj) == list:
            return r"<sep/>".join(
                [self.json2token(item, update_special_tokens_for_json_key, sort_json_key) for item in obj]
            )
        else:
            obj = str(obj)
            if f"<{obj}/>" in self.decoder.tokenizer.all_special_tokens:
                obj = f"<{obj}/>"  # for categorical special tokens
            return obj

    def token2json(self, tokens, is_inner_value=False):
        """
        Convert a (generated) token seuqnce into an ordered JSON format
        """
        output = dict()

        while tokens:
            start_token = re.search(r"<s_(.*?)>", tokens, re.IGNORECASE)
            if start_token is None:
                break
            key = start_token.group(1)
            end_token = re.search(fr"</s_{key}>", tokens, re.IGNORECASE)
            start_token = start_token.group()
            if end_token is None:
                tokens = tokens.replace(start_token, "")
            else:
                end_token = end_token.group()
                start_token_escaped = re.escape(start_token)
                end_token_escaped = re.escape(end_token)
                content = re.search(f"{start_token_escaped}(.*?){end_token_escaped}", tokens, re.IGNORECASE)
                if content is not None:
                    content = content.group(1).strip()
                    if r"<s_" in content and r"</s_" in content:  # non-leaf node
                        value = self.token2json(content, is_inner_value=True)
                        if value:
                            if len(value) == 1:
                                value = value[0]
                            output[key] = value
                    else:  # leaf nodes
                        output[key] = []
                        for leaf in content.split(r"<sep/>"):
                            leaf = leaf.strip()
                            if (
                                leaf in self.decoder.tokenizer.get_added_vocab()
                                and leaf[0] == "<"
                                and leaf[-2:] == "/>"
                            ):
                                leaf = leaf[1:-2]  # for categorical special tokens
                            output[key].append(leaf)
                        if len(output[key]) == 1:
                            output[key] = output[key][0]

                tokens = tokens[tokens.find(end_token) + len(end_token):].strip()
                if tokens[:6] == r"<sep/>":  # non-leaf nodes
                    return [output] + self.token2json(tokens[6:], is_inner_value=True)

        if len(output):
            return [output] if is_inner_value else output
        else:
            return [] if is_inner_value else {"text_sequence": tokens}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, bytes, os.PathLike],
        *model_args,
        **kwargs,
    ):
        r"""
        Instantiate a pretrained donut model from a pre-trained model configuration

        Args:
            pretrained_model_name_or_path:
                Name of a pretrained model name either registered in huggingface.co. or saved in local,
                e.g., `naver-clova-ix/donut-base`, or `naver-clova-ix/donut-base-finetuned-rvlcdip`
        """
        model = super(DonutModelv2, cls).from_pretrained(pretrained_model_name_or_path, revision="official", *model_args, **kwargs)

        # truncate or interplolate position embeddings of donut decoder
        max_length = kwargs.get("max_length", model.config.max_position_embeddings)
        if (
            max_length != model.config.max_position_embeddings
        ):  # if max_length of trained model differs max_length you want to train
            model.decoder.model.model.decoder.embed_positions.weight = torch.nn.Parameter(
                model.decoder.resize_bart_abs_pos_emb(
                    model.decoder.model.model.decoder.embed_positions.weight,
                    max_length
                    + 2,  # https://github.com/huggingface/transformers/blob/v4.11.3/src/transformers/models/mbart/modeling_mbart.py#L118-L119
                )
            )
            model.config.max_position_embeddings = max_length

        return model


class LayoutLMv3ForTokenSequenceClassification(LayoutLMv3PreTrainedModel):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = LayoutLMv3Config

    def __init__(self, config, num_seq_labels, num_token_labels, train_sequence=True, train_token=True):
        super().__init__(config)
        self.num_token_labels = num_token_labels
        self.num_seq_labels = num_seq_labels
        self.layoutlmv3 = LayoutLMv3Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        assert (train_sequence | train_token) == True
        self.train_sequence = train_sequence
        self.train_token = train_token
        
        if self.train_token:
            if self.num_token_labels < 10:
                self.token_classifier = nn.Linear(config.hidden_size, self.num_token_labels)
            else:
                self.token_classifier = LayoutLMv3ClassificationHeadForTokenSeq(config, pool_feature=False, num_labels=self.num_token_labels)
        if self.train_sequence:
            self.sequence_classifier = LayoutLMv3ClassificationHeadForTokenSeq(config, pool_feature=False, num_labels=self.num_seq_labels)

        self.init_weights()

    def onnx_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        bbox: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, TokenClassifierOutput]:

        outputs = self.layoutlmv3(
            input_ids,
            bbox=bbox,
            attention_mask=attention_mask,
            token_type_ids=None,
            position_ids=None,
            head_mask=None,
            inputs_embeds=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=True,
            pixel_values=pixel_values,
        )

        logits, sequence_logits, token_logits = None, None, None

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]
        if self.train_token:
            # only take the text part of the output representations
            # output[0].shape[1] = seq_length + [CLS] + image_token(224*224/(16*16))
            token_output = outputs[0][:, :seq_length]
            token_output = self.dropout(token_output)
            token_logits = self.token_classifier(token_output)

        if self.train_sequence:
            sequence_output = outputs[0][:, 0, :]
            sequence_logits = self.sequence_classifier(sequence_output)

        if self.train_token and self.train_sequence:
            return token_logits, sequence_logits
        elif self.train_token:
            return token_logits
        elif self.train_sequence:
            return sequence_logits
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        bbox: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, TokenClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the token classification loss. Indices should be in `[0, ..., config.num_labels - 1]`.
        Returns:
        Examples:
        ```python
        >>> from transformers import AutoProcessor, AutoModelForTokenClassification
        >>> from datasets import load_dataset
        >>> processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        >>> model = AutoModelForTokenClassification.from_pretrained("microsoft/layoutlmv3-base", num_labels=7)
        >>> dataset = load_dataset("nielsr/funsd-layoutlmv3", split="train")
        >>> example = dataset[0]
        >>> image = example["image"]
        >>> words = example["tokens"]
        >>> boxes = example["bboxes"]
        >>> word_labels = example["ner_tags"]
        >>> encoding = processor(image, words, boxes=boxes, word_labels=word_labels, return_tensors="pt")
        >>> outputs = model(**encoding)
        >>> loss = outputs.loss
        >>> logits = outputs.logits
        ```"""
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
        )

        sequence_logits, token_logits = None, None

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]
        if self.train_token:
            # only take the text part of the output representations
            # output[0].shape[1] = seq_length + ([CLS] + image_token(224*224/(16*16)))
            token_output = outputs[0][:, :seq_length]
            token_output = self.dropout(token_output)
            token_logits = self.token_classifier(token_output)
        
        if self.train_sequence:
            if pixel_values is None:
                sequence_output = outputs[0][:, 0, :]
            else:
                sequence_output = outputs[0][:, seq_length, :]
            sequence_logits = self.sequence_classifier(sequence_output)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            if self.train_token:
                token_labels = labels[:, :-1].contiguous()
                token_loss = loss_fct(token_logits.view(-1, self.num_token_labels), token_labels.view(-1))
                loss = token_loss

            if self.train_sequence:
                sequence_labels = labels[:, -1].contiguous()
                sequence_loss = loss_fct(sequence_logits.view(-1, self.num_seq_labels), sequence_labels.view(-1))

                loss = loss + sequence_loss if self.train_token else sequence_loss

        # logits = torch.concat([token_logits, sequence_logits], -1)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return ((loss,) + output) if loss is not None else output

        # return TokenClassifierOutput(
        #     loss=loss,
        #     logits=(token_logits, sequence_logits),
        #     hidden_states=outputs.hidden_states,
        #     attentions=outputs.attentions,
        # )

        return ModelOutput(
            loss=loss,
            token_logits=token_logits,
            sequence_logits=sequence_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class LayoutLMv3EXPForTokenSequenceClassification(LayoutLMv3ForTokenSequenceClassification):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = LayoutLMv3Config

    def __init__(self, config, num_seq_labels, num_token_labels, train_sequence=True, train_token=True):
        super().__init__(config, num_seq_labels, num_token_labels, train_sequence, train_token)
        self.num_token_labels = num_token_labels
        self.num_seq_labels = num_seq_labels
        self.layoutlmv3 = LayoutLMv3ModelEXP(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        assert (train_sequence | train_token) == True
        self.train_sequence = train_sequence
        self.train_token = train_token
        
        if self.train_token:
            if self.num_token_labels < 10:
                self.token_classifier = nn.Linear(config.hidden_size, self.num_token_labels)
            else:
                self.token_classifier = LayoutLMv3ClassificationHeadForTokenSeq(config, pool_feature=False, num_labels=self.num_token_labels)
        if self.train_sequence:
            self.sequence_classifier = LayoutLMv3ClassificationHeadForTokenSeq(config, pool_feature=False, num_labels=self.num_seq_labels)

        self.init_weights()

class ErnieLayoutForTokenSequenceClassification(ErnieLayoutPretrainedModel):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = ErnieLayoutConfig

    def __init__(self, config, num_seq_labels, num_token_labels, train_sequence=True, train_token=True):
        super().__init__(config)
        self.num_token_labels = num_token_labels
        self.num_seq_labels = num_seq_labels
        self.ernie_layout = ErnieLayoutModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        assert (train_sequence | train_token) == True
        self.train_sequence = train_sequence
        self.train_token = train_token
        if self.train_token:
            self.token_classifier = nn.Linear(config.hidden_size, self.num_token_labels)
        if self.train_sequence:
            self.sequence_classifier = nn.Linear(config.hidden_size * 3, self.num_seq_labels)

        self.init_weights()

    def _calc_visual_bbox(self, image_feature_pool_shape, bbox, device, final_shape):
        visual_bbox_x = torch.div(
            torch.arange(
                0,
                1000 * (image_feature_pool_shape[1] + 1),
                1000,
                device=device,
                dtype=bbox.dtype,
            ),
            self.config.image_feature_pool_shape[1],
            rounding_mode="floor",
        )
        visual_bbox_y = torch.div(
            torch.arange(
                0,
                1000 * (self.config.image_feature_pool_shape[0] + 1),
                1000,
                device=device,
                dtype=bbox.dtype,
            ),
            self.config.image_feature_pool_shape[0],
            rounding_mode="floor",
        )
        visual_bbox = torch.stack(
            [
                visual_bbox_x[:-1].repeat(image_feature_pool_shape[0], 1),
                visual_bbox_y[:-1].repeat(image_feature_pool_shape[1], 1).transpose(0, 1),
                visual_bbox_x[1:].repeat(image_feature_pool_shape[0], 1),
                visual_bbox_y[1:].repeat(image_feature_pool_shape[1], 1).transpose(0, 1),
            ],
            dim=-1,
        ).view(-1, bbox.size(-1))

        visual_bbox = visual_bbox.repeat(final_shape[0], 1, 1)

        return visual_bbox

    def get_input_embeddings(self):
        return self.ernie_layout.embeddings.word_embeddings

    def resize_position_embeddings(self, new_num_position_embeddings):
        """
        Resizes position embeddings of the model if `new_num_position_embeddings != config.max_position_embeddings`.

        Arguments:
            new_num_position_embeddings (`int`):
                The number of new position embedding matrix. If position embeddings are learned, increasing the size
                will add newly initialized vectors at the end, whereas reducing the size will remove vectors from the
                end.
        """
        self.ernie_layout.resize_position_embeddings(
            new_num_position_embeddings)

    def forward(
            self,
            input_ids=None,
            bbox=None,
            pixel_values=None,
            attention_mask=None,
            token_type_ids=None,
            position_ids=None,
            head_mask=None,
            labels=None,
            **kwargs
    ):
        sequence_logits, token_logits = None, None

        input_shape = input_ids.size()
        device = input_ids.device

        visual_shape = list(input_shape)
        visual_shape[1] = self.ernie_layout.config.image_feature_pool_shape[0] * \
            self.ernie_layout.config.image_feature_pool_shape[1]
        visual_shape = torch.Size(visual_shape)
        final_shape = list(input_shape)
        final_shape[1] = final_shape[1] + visual_shape[1]
        final_shape = torch.Size(final_shape)
        visual_bbox = self._calc_visual_bbox(self.config.image_feature_pool_shape, bbox, device, final_shape)

        visual_position_ids = torch.arange(0, visual_shape[1], dtype=torch.long, device=device).repeat(
            input_shape[0], 1
        )

        initial_image_embeddings = self.ernie_layout._calc_img_embeddings(
            image=pixel_values,
            bbox=visual_bbox,
            position_ids=visual_position_ids,
        )

        outputs = self.ernie_layout(
            input_ids=input_ids,
            bbox=bbox,
            image=pixel_values,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )
        seq_length = input_ids.shape[1]
        
        if self.train_token:
            # token cls output
            token_output = outputs[0][:, :seq_length]
            token_output = self.dropout(token_output)
            token_logits = self.token_classifier(token_output)

        if self.train_sequence:
            # sequence cls output
            sequence_output, final_image_embeddings = outputs[0][:, :seq_length], outputs[0][:, seq_length:]
            cls_final_output = sequence_output[:, 0, :]
            # average-pool the visual embeddings
            pooled_initial_image_embeddings = initial_image_embeddings.mean(dim=1)
            pooled_final_image_embeddings = final_image_embeddings.mean(dim=1)
            # concatenate with cls_final_output
            sequence_output = torch.cat([
                cls_final_output, pooled_initial_image_embeddings,
                pooled_final_image_embeddings
            ], dim=1)

            sequence_output = self.dropout(sequence_output)
            sequence_logits = self.sequence_classifier(sequence_output)

            # sequence_output = outputs[0][:, seq_length, :]
            # sequence_logits = self.sequence_classifier(sequence_output)
        loss, token_loss, sequence_loss = None, None, None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            if self.train_token:
                token_labels = labels[:, :-1].contiguous()
                if attention_mask is not None:
                    active_loss = attention_mask.view(-1) == 1
                    active_logits = token_logits.view(-1, self.num_token_labels)[active_loss]
                    active_labels = token_labels.view(-1)[active_loss]
                    token_loss = loss_fct(active_logits, active_labels)
                else:
                    token_loss = loss_fct(token_logits.view(-1, self.num_token_labels), token_labels.view(-1))
                
                loss = token_loss
            
            if self.train_sequence:            
                sequence_labels = labels[:, -1].contiguous()
                sequence_loss = loss_fct(sequence_logits.view(-1, self.num_seq_labels), sequence_labels.view(-1))

                loss = loss + sequence_loss if self.train_token else sequence_loss

        return ModelOutput(
            loss=loss,
            token_logits=token_logits,
            sequence_logits=sequence_logits,
            # hidden_states=outputs.hidden_states,
            # attentions=outputs.attentions,
        )


class ErnieLayoutEXPForTokenSequenceClassification(ErnieLayoutForTokenSequenceClassification):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = ErnieLayoutConfig

    def __init__(self, config, num_seq_labels, num_token_labels, train_sequence=True, train_token=True):
        super().__init__(config, num_seq_labels, num_token_labels, train_sequence, train_token)
        self.num_token_labels = num_token_labels
        self.num_seq_labels = num_seq_labels
        self.ernie_layout = ErnieLayoutModelEXP(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        assert (train_sequence | train_token) == True
        self.train_sequence = train_sequence
        self.train_token = train_token
        if self.train_token:
            self.token_classifier = nn.Linear(config.hidden_size, self.num_token_labels)
        if self.train_sequence:
            self.sequence_classifier = nn.Linear(config.hidden_size * 3, self.num_seq_labels)

        self.init_weights()

class VLDocForTokenSequenceClassification(LayoutRobertaPreTrainedModel):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]

    base_model_prefix = "geo_vl_doc_model"
    def __init__(self, config, num_seq_labels, num_token_labels, train_sequence=True, train_token=True):
        super().__init__(config)
        self.num_token_labels = num_token_labels
        self.num_seq_labels = num_seq_labels
        # self.vldoc = VLDocForDocVLEmbedding(config.pretrained_model_name_or_path)
        self.geo_vl_doc_model = GeoVLDocModel(config)
        self.dropout = nn.Dropout(0.1)
        
        assert (train_sequence | train_token) == True
        self.train_sequence = train_sequence
        self.train_token = train_token
        
        if self.train_token:
            self.token_classifier = nn.Linear(config.hidden_size, self.num_token_labels)
        if self.train_sequence:
            self.sequence_classifier = nn.Linear(config.hidden_size, self.num_seq_labels)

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
                labels=None,
                **kwargs):
        """
        Args:
            - input_ids: :math:`(B, T, E)`, the input tokens, where B is the batch size,
              T is the max token size, E is the embedding dimension.
            - image: :math:`(B, C, H, W)`, normalized images.
            - bbox: :math:`(B, T, 4)`, segment boxes denoted by top-left and bottom-right
              vertexes whose values are normalized to [0, 1000).
            - bbox_4p_normalized: :math:`(B, T, 8)`, word boxes denoted by 4 vertexes, whose
              values are normalized to [0, 1).
            - attention_mask: :math:`(B, T)`, mask for input tokens, where 0 means masked.
            - first_token_idxes: :math:`(B, S)`, indexes of the corresponding first tokens
              of all segments, where S is the max segment size.
            - first_token_idxes_mask: :math:`(B, S)`, mask for segments, where 0 means masked.
        Optional:
            - line_rank_id: :math:`(B, T)`, orders of segments.
            - line_rank_inner_id: :math:`(B, T)`, BIE-like tags.

        To be more specific, please refer to the class `TextLayoutSerializer` in
          `modelscope/models/multi_modal/vldoc/processing.py`.
        """
        vldoc_output = self.geo_vl_doc_model(input_ids=input_ids,
                                  image=image,
                                  bbox=bbox,
                                  bbox_4p_normalized=bbox_4p_normalized,
                                  attention_mask=attention_mask,
                                  first_token_idxes=first_token_idxes,
                                  first_token_idxes_mask=first_token_idxes_mask,
                                  token_type_ids=token_type_ids,
                                  position_ids=position_ids,
                                  head_mask=head_mask,
                                  inputs_embeds=inputs_embeds,
                                  encoder_hidden_states=encoder_hidden_states,
                                  encoder_attention_mask=encoder_attention_mask,
                                  past_key_values=past_key_values,
                                  use_cache=use_cache,
                                  output_attentions=output_attentions,
                                  output_hidden_states=output_hidden_states,
                                  return_dict=return_dict,
                                  **kwargs)


        sequence_logits, token_logits = None, None

        img_embedding = vldoc_output.image_mm_features  # (1, 1+block_num, 768)
        text_embedding = vldoc_output.text_mm_features  # (1, 512, 768)

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]
        # only take the text part of the output representations
        # output[0].shape[1] = seq_length + [CLS] + image_token(224*224/(16*16))
        if self.train_token:
            token_output = text_embedding[:, :seq_length]
            token_output = self.dropout(token_output)
            token_logits = self.token_classifier(token_output)

        if self.train_sequence:
            sequence_output = img_embedding[:, 0]
            sequence_logits = self.sequence_classifier(sequence_output)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            if self.train_token:
                token_labels = labels[:, :-1].contiguous()
                token_loss = loss_fct(token_logits.view(-1, self.num_token_labels), token_labels.view(-1))
                loss = token_loss

            if self.train_sequence:
                sequence_labels = labels[:, -1].contiguous()
                sequence_loss = loss_fct(sequence_logits.view(-1, self.num_seq_labels), sequence_labels.view(-1))

                loss = loss + sequence_loss if self.train_token else sequence_loss

        # logits = torch.concat([token_logits, sequence_logits], -1)

        return ModelOutput(
            loss=loss,
            token_logits=token_logits,
            sequence_logits=sequence_logits
        )


class BiaffineAttention(nn.Module):
    """Implements a biaffine attention operator for binary relation classification.
    PyTorch implementation of the biaffine attention operator from "End-to-end neural relation
    extraction using deep biaffine attention" (https://arxiv.org/abs/1812.11275) which can be used
    as a classifier for binary relation classification.
    Args:
        in_features (int): The size of the feature dimension of the inputs.
        out_features (int): The size of the feature dimension of the output.
    Shape:
        - x_1: `(N, *, in_features)` where `N` is the batch dimension and `*` means any number of
          additional dimensisons.
        - x_2: `(N, *, in_features)`, where `N` is the batch dimension and `*` means any number of
          additional dimensions.
        - Output: `(N, *, out_features)`, where `N` is the batch dimension and `*` means any number
            of additional dimensions.
    Examples:
        >>> batch_size, in_features, out_features = 32, 100, 4
        >>> biaffine_attention = BiaffineAttention(in_features, out_features)
        >>> x_1 = torch.randn(batch_size, in_features)
        >>> x_2 = torch.randn(batch_size, in_features)
        >>> output = biaffine_attention(x_1, x_2)
        >>> print(output.size())
        torch.Size([32, 4])
    """

    def __init__(self, in_features, out_features):
        super(BiaffineAttention, self).__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.bilinear = nn.Bilinear(in_features, in_features, out_features, bias=False)
        self.linear = nn.Linear(2 * in_features, out_features, bias=True)

        self.reset_parameters()

    def forward(self, x_1, x_2):
        return self.bilinear(x_1, x_2) + self.linear(torch.cat((x_1, x_2), dim=-1))

    def reset_parameters(self):
        self.bilinear.reset_parameters()
        self.linear.reset_parameters()

class MyBilinear(nn.Module):
    def __init__(self, in1, in2, out, bias=True):
        super(MyBilinear, self).__init__()
        self.weight = nn.Parameter(torch.randn(out, in1, in2))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out))
        else:
            self.bias = None
        torch.nn.init.xavier_normal_(self.weight, 0.1)
    
    def forward(self, x1, x2):
        '''
        input:
        x1: [b, T1, in1]
        x2: [b, T2, in2]
        output:
        y: [b, T1, T2, out]
        '''
        y = torch.einsum('bim,omn->bino', x1, self.weight) # [b, T1, in2, out]
        y = torch.einsum('bino,bjn->bijo', y, x2) # [b, T1, T2, out]
        if self.bias is not None:
            y = y + self.bias.contiguous().view(1, 1, 1, -1)
        return y

class PairGeometricHead(nn.Module):
    def __init__(self, hidden_size, out=2):
        super(PairGeometricHead, self).__init__()
        # new_hidden_size = hidden_size
        new_hidden_size = hidden_size//2
        self.rel_layer = nn.Linear(hidden_size, new_hidden_size)

        self.bilinear = nn.Bilinear(new_hidden_size, new_hidden_size, out, bias=False)

    def forward(self, head, tail):
        # hidden_states：[batch size, block_num, hidden]
        head = self.rel_layer(head)
        tail = self.rel_layer(tail)
        rel_blk = self.bilinear(head, tail).squeeze(-1) # [batch_size, block_num, block_num]
        return rel_blk

from torch.nn import TransformerDecoderLayer, TransformerDecoder
class MultiPairsGeometricHeadEXPV3(nn.Module):
    def __init__(self, hidden_size):
        super(MultiPairsGeometricHeadEXPV3, self).__init__()
        self.rel_layer = nn.Linear(hidden_size*2, hidden_size)

        # enc_layer = nn.TransformerEncoderLayer(
        #     hidden_size, 2, hidden_size, batch_first=True)  # 96
        # self.trenc = nn.TransformerEncoder(enc_layer, 1)  # 2
        dec_layer = TransformerDecoderLayer(
                        hidden_size, 2, hidden_size, batch_first=True)  # 96
        # dec_layer = TransformerDecoderLayer(
        #                 hidden_size, 2, hidden_size, batch_first=True, self_attn=False)  # 96
        self.trdec = TransformerDecoder(dec_layer, 1) # 1
        self.fc = nn.Linear(hidden_size, 2)

        self.max_rel_enc = 96

    def forward(self, h_hidden_states, t_hidden_states, logits_prev, block_mask=None):
        """
        Args:
            hidden_states (TYPE): [batch size, block_num, hidden_size]
            logits_prev: [batch_size, block_num, block_num]
            block_mask: [batch_size, block_num]
        """

        hidden_states = torch.concat([h_hidden_states, t_hidden_states], dim=-1)
        hidden_states = self.rel_layer(hidden_states)
        score_prev = torch.sigmoid(logits_prev)
        score_prev.detach_()
        # import pdb;pdb.set_trace()
        # max_valid = max(min(self.max_rel_enc, sum(score_prev>0.5)), 1) # Restrict the number of relations to save memory usage
        # sort_index = score_prev.argsort(descending=True)
        # valid_index = sort_index[:max_valid]
        # pos_states = hidden_states[:, valid_index]

        pos_states = hidden_states[:, score_prev>0.5]
        # pos_states = self.trenc(pos_states)
        refined_pair = self.trdec(hidden_states, pos_states)
        logits_ref = self.fc(refined_pair).squeeze()

        return logits_ref


class MultiPairsGeometricHeadEXPV4(nn.Module):
    def __init__(self, hidden_size):
        super(MultiPairsGeometricHeadEXPV4, self).__init__()
        self.rel_layer = nn.Linear(hidden_size*2, hidden_size)

        # enc_layer = nn.TransformerEncoderLayer(
        #     hidden_size, 2, hidden_size)  # 96
        # self.trenc = nn.TransformerEncoder(enc_layer, 1)  # 2
        dec_layer = TransformerDecoderLayer(
                        hidden_size, 2, hidden_size, batch_first=True)  # 96
        self.trdec = TransformerDecoder(dec_layer, 1) # 1
        self.fc = nn.Linear(hidden_size, 2)

        self.max_rel_enc = 100 # 30

        # new_hidden_size = hidden_size//2
        # self.rel_layer = nn.Linear(hidden_size, new_hidden_size)
        # self.bilinear = nn.Bilinear(new_hidden_size, new_hidden_size, out, bias=False)

        self.loss_fct = nn.CrossEntropyLoss()


    def forward(self, h_hidden_states, t_hidden_states, logits_prev, labels):
        """
        Args:
            hidden_states (TYPE): [batch size, block_num, hidden_size]
            logits_prev: [batch_size, block_num, block_num]
            block_mask: [batch_size, block_num]
        """

        hidden_states = torch.concat([h_hidden_states, t_hidden_states], dim=-1)
        hidden_states = self.rel_layer(hidden_states)
        score_prev = torch.sigmoid(logits_prev)
        score_prev.detach_()
        thres = 0.3
        max_valid = max(self.max_rel_enc, sum(score_prev>thres)) # 
        sort_index = score_prev.argsort(descending=True)
        select_index = sort_index[:max_valid]

        # import pdb;pdb.set_trace()
        # if self.training:
        #     select_index = (labels>0) | (score_prev>thres)
        # else:
        #     select_index = score_prev>thres
        # sort_index = score_prev.argsort(descending=True)
        # select_index = sort_index[:100]
        # pos_states = hidden_states[:, valid_index]

        pos_states = hidden_states[:, select_index]
        pos_labels = labels[select_index]

        if len(pos_labels) == 0:
            return 0, score_prev

        # refined_pair = self.trdec(hidden_states, pos_states)
        # logits_ref = self.fc(refined_pair).reshape(-1, 2)
        # loss = self.loss_fct(logits_ref, labels)
        # return loss, logits_ref.softmax(-1)[:,1]

        # pos_states = self.trenc(pos_states)
        refined_pair = self.trdec(pos_states, hidden_states)
        logits_ref = self.fc(refined_pair).reshape(-1, 2)
        
        # print(logits_ref.shape, pos_labels.shape)
        loss = self.loss_fct(logits_ref, pos_labels)

        probs = score_prev.clone()
        probs.detach_()
        probs[select_index] = logits_ref.softmax(-1)[:,1]
        return loss, probs



class MultiPairsGeometricHeadEXPV5(nn.Module):
    def __init__(self, hidden_size):
        super(MultiPairsGeometricHeadEXPV5, self).__init__()


        self.max_rel_enc = 30

        self.bilinear = nn.Bilinear(hidden_size, hidden_size, 2, bias=False)

        self.loss_fct = nn.CrossEntropyLoss()


    def forward(self, h_hidden_states, t_hidden_states, logits_prev, labels):
        """
        Args:
            hidden_states (TYPE): [batch size, block_num, hidden_size]
            logits_prev: [batch_size, block_num, block_num]
            block_mask: [batch_size, block_num]
        """

        score_prev = torch.sigmoid(logits_prev)
        score_prev.detach_()
        # import pdb;pdb.set_trace()
        thres = 0.3
        max_valid = max(self.max_rel_enc, sum(score_prev>thres)) # 
        sort_index = score_prev.argsort(descending=True)
        select_index = sort_index[:max_valid]

        # import pdb;pdb.set_trace()
        # if self.training:
        #     select_index = (labels>0) | (score_prev>thres)
        # else:
        #     select_index = score_prev>thres
        # sort_index = score_prev.argsort(descending=True)
        # select_index = sort_index[:100]
        # pos_states = hidden_states[:, valid_index]

        h_states = h_hidden_states[:, select_index]
        t_states = t_hidden_states[:, select_index]
        pos_labels = labels[select_index]

        if len(pos_labels) == 0:
            return 0, score_prev

        # refined_pair = self.trdec(hidden_states, pos_states)
        # logits_ref = self.fc(refined_pair).reshape(-1, 2)
        # loss = self.loss_fct(logits_ref, labels)
        # return loss, logits_ref.softmax(-1)[:,1]
        
        refined_pair = self.bilinear(h_states, t_states)
        logits_ref = refined_pair.reshape(-1, 2)
        
        # print(logits_ref.shape, pos_labels.shape)
        loss = self.loss_fct(logits_ref, pos_labels)

        probs = score_prev.clone()
        probs.detach_()
        probs[select_index] = logits_ref.softmax(-1)[:,1]
        return loss, probs


class MultiPairsGeometricHeadEXP(nn.Module):
    def __init__(self, config):
        super(MultiPairsGeometricHeadEXP, self).__init__()
        self.config = config
        # self.rel_layer = nn.Linear(self.config.hidden_size*2, self.config.hidden_size)

        # enc_layer = nn.TransformerEncoderLayer(
        #     self.config.hidden_size, 2, self.config.hidden_size)  # 96
        # self.trenc = nn.TransformerEncoder(enc_layer, 1)  # 2
        dec_layer = TransformerDecoderLayer(
            self.config.hidden_size, 2, self.config.hidden_size, self_attn=False)  # 96
        self.trdec = TransformerDecoder(dec_layer, 1) # 1
        self.fc = nn.Linear(self.config.hidden_size, 2)

        self.max_rel_enc = 96

    def forward(self, h_hidden_states, t_hidden_states, logits_prev, block_mask=None):
        hidden_states = torch.concat([h_hidden_states, t_hidden_states], dim=-1)
        score_prev = torch.sigmoid(logits_prev).unsqueeze(-1).unsqueeze(0)
        # postive_idx = torch.nonzero(score_prev > 0.5).squeeze()
        # positive_states = hidden_states[:, postive_idx]
        refined_pair = self.trdec(hidden_states, hidden_states * score_prev)
        logits_ref = self.fc(refined_pair).squeeze()
        
        return logits_ref

class RegionExtractionDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.entity_emb = nn.Embedding(3, config.hidden_size, scale_grad_by_freq=True)
        projection = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
        )
        self.ffnn_head = copy.deepcopy(projection)
        self.ffnn_tail = copy.deepcopy(projection)
        self.rel_classifier = BiaffineAttention(config.hidden_size // 2, 2)
        self.loss_fct = nn.CrossEntropyLoss()

    def build_relation(self, relations, entities):
        batch_size = len(relations)
        new_relations = []
        for b in range(batch_size):
            if len(entities[b]["start"]) <= 2:
                entities[b] = {"end": [1, 1], "label": [0, 0], "start": [0, 0]}
            all_possible_relations = set(
                [
                    (i, j)
                    for i in range(len(entities[b]["label"]))
                    for j in range(len(entities[b]["label"]))
                    if entities[b]["label"][i] == 1 and entities[b]["label"][j] == 2
                ]
            )
            if len(all_possible_relations) == 0:
                all_possible_relations = set([(0, 1)])
            positive_relations = set(list(zip(relations[b]["head"], relations[b]["tail"])))
            negative_relations = all_possible_relations - positive_relations
            positive_relations = set([i for i in positive_relations if i in all_possible_relations])
            reordered_relations = list(positive_relations) + list(negative_relations)
            relation_per_doc = {"head": [], "tail": [], "label": []}
            relation_per_doc["head"] = [i[0] for i in reordered_relations]
            relation_per_doc["tail"] = [i[1] for i in reordered_relations]
            relation_per_doc["label"] = [1] * len(positive_relations) + [0] * (
                len(reordered_relations) - len(positive_relations)
            )
            assert len(relation_per_doc["head"]) != 0
            new_relations.append(relation_per_doc)
        return new_relations, entities

    def get_predicted_relations(self, logits, relations, entities):
        pred_relations = []
        for i, logit in enumerate(logits):
            pred_label = logit.agrmax(-1)
            # pred_label = torch.sigmoid(logit)>0.5
            if pred_label != 1:
                continue
            rel = {}
            rel["head_id"] = relations["head"][i]
            rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
            rel["head_type"] = entities["label"][rel["head_id"]]

            rel["tail_id"] = relations["tail"][i]
            rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
            rel["tail_type"] = entities["label"][rel["tail_id"]]
            rel["type"] = 1
            pred_relations.append(rel)
        return pred_relations

    def forward(self, hidden_states, entities, relations):
        batch_size, max_n_words, context_dim = hidden_states.size()
        device = hidden_states.device
        relations, entities = self.build_relation(relations, entities)
        loss = 0
        all_pred_relations = []
        for b in range(batch_size):
            head_entities = torch.tensor(relations[b]["head"], device=device)
            tail_entities = torch.tensor(relations[b]["tail"], device=device)
            relation_labels = torch.tensor(relations[b]["label"], device=device)
            entities_start_index = torch.tensor(entities[b]["start"], device=device)
            entities_labels = torch.tensor(entities[b]["label"], device=device)
            head_index = entities_start_index[head_entities]
            head_label = entities_labels[head_entities]
            head_label_repr = self.entity_emb(head_label)

            tail_index = entities_start_index[tail_entities]
            tail_label = entities_labels[tail_entities]
            tail_label_repr = self.entity_emb(tail_label)

            head_repr = torch.cat(
                (hidden_states[b][head_index], head_label_repr),
                dim=-1,
            )
            tail_repr = torch.cat(
                (hidden_states[b][tail_index], tail_label_repr),
                dim=-1,
            )
            heads = self.ffnn_head(head_repr)
            tails = self.ffnn_tail(tail_repr)
            logits = self.rel_classifier(heads, tails)
            loss += self.loss_fct(logits, relation_labels)
            pred_relations = self.get_predicted_relations(logits, relations[b], entities[b])
            all_pred_relations.append(pred_relations)
        return loss, all_pred_relations

class RegionExtractionDecoderForAllEntities(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.entity_emb = nn.Embedding(3, config.hidden_size, scale_grad_by_freq=True)
        projection = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
        )
        self.ffnn_head = copy.deepcopy(projection)
        self.ffnn_tail = copy.deepcopy(projection)
        # projection = nn.Sequential(
        #     # nn.Linear(config.hidden_size, config.hidden_size),
        #     # nn.ReLU(),
        #     # nn.Dropout(config.hidden_dropout_prob),
        #     nn.Linear(config.hidden_size, config.hidden_size // 2),
        #     # nn.ReLU(),
        #     # nn.Dropout(config.hidden_dropout_prob),
        # )
        # self.ffnn_head = copy.deepcopy(projection)
        # # self.ffnn_tail = copy.deepcopy(projection)
        # self.ffnn_tail = self.ffnn_head
        self.rel_classifier = BiaffineAttention(config.hidden_size // 2, 2)
        self.loss_fct = nn.CrossEntropyLoss()

    def build_relation(self, relations, entities):
        batch_size = len(relations)
        new_relations = []
        for b in range(batch_size):
            if len(entities[b]["start"]) <= 2:
                entities[b] = {"end": [1, 1], "label": [0, 0], "start": [0, 0]}
            # all_possible_relations = set(
            #     [
            #         (i, j)
            #         for i in range(len(entities[b]["label"]))
            #         for j in range(len(entities[b]["label"]))
            #     ]
            # )
            all_possible_relations = [
                                    (i, j)
                                    for i in range(len(entities[b]["label"]))
                                    for j in range(len(entities[b]["label"]))
                                ]
            
            if len(all_possible_relations) == 0:
                all_possible_relations = set([(0, 1)])
            positive_relations = set(list(zip(relations[b]["head"], relations[b]["tail"])))
            # negative_relations = all_possible_relations - positive_relations
            # positive_relations = set([i for i in positive_relations if i in all_possible_relations])
            # reordered_relations = list(positive_relations) + list(negative_relations)
            relation_per_doc = {"head": [], "tail": [], "label": []}
            relation_per_doc["head"] = [i[0] for i in all_possible_relations]
            relation_per_doc["tail"] = [i[1] for i in all_possible_relations]
            relation_per_doc["label"] = [int(x in positive_relations) for x in all_possible_relations]
            assert len(relation_per_doc["head"]) != 0
            new_relations.append(relation_per_doc)
        return new_relations, entities

    def get_predicted_relations(self, logits, relations, entities):
        pred_relations = []
        if 0:
            def cal_distance(box0, box1):
                    return np.sqrt(abs(box0[0]-box1[0])**2 + abs(box0[1]-box1[1])**2)
            
            prob_linking = torch.softmax(logits, -1)[:,-1]
            pos_thres = 0.5
            prob_linking2 = torch.where(
                    prob_linking >= pos_thres, \
                    prob_linking,
                    torch.zeros_like(prob_linking))
            n_node = int(np.sqrt(prob_linking2.shape[0]))
            prob_matrix = prob_linking2.view(n_node, n_node).transpose(1, 0)
            threshold = torch.topk(prob_matrix, k=1)[0][:, -1]
            threshold = (threshold - 1e-3) * (threshold > pos_thres).float() # 1e-3
            # threshold = 0
            threshold = threshold.expand(n_node, n_node).reshape(n_node*n_node)
            for i, (pred_label_sigmoid, pred_logit) in enumerate(zip(prob_linking2, logits)):
                pred_prob = torch.softmax(pred_logit, -1)[1]
                pred_label = pred_prob>pos_thres
                cur_rel_threshold = threshold[i]
                if pred_label_sigmoid > cur_rel_threshold and pred_label == 1:
                    rel = {}
                    rel["head_id"] = relations["head"][i]
                    rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
                    rel["head_type"] = entities["label"][rel["head_id"]]

                    rel["tail_id"] = relations["tail"][i]
                    rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
                    rel["tail_type"] = entities["label"][rel["tail_id"]]
                    rel["type"] = 1
                    pred_relations.append(rel)
        else:
            for i, pred_label in enumerate(logits.argmax(-1)):
                if pred_label != 1:
                    continue
                rel = {}
                rel["head_id"] = relations["head"][i]
                rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
                rel["head_type"] = entities["label"][rel["head_id"]]

                rel["tail_id"] = relations["tail"][i]
                rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
                rel["tail_type"] = entities["label"][rel["tail_id"]]
                rel["type"] = 1
                pred_relations.append(rel)
        return pred_relations

    def forward(self, hidden_states, entities, relations):
        batch_size, max_n_words, context_dim = hidden_states.size()
        device = hidden_states.device
        relations, entities = self.build_relation(relations, entities)
        loss = 0
        all_pred_relations = []
        for b in range(batch_size):
            head_entities = torch.tensor(relations[b]["head"], device=device)
            tail_entities = torch.tensor(relations[b]["tail"], device=device)
            relation_labels = torch.tensor(relations[b]["label"], device=device)
            entities_start_index = torch.tensor(entities[b]["start"], device=device)
            # entities_labels = torch.tensor(entities[b]["label"], device=device)
            head_index = entities_start_index[head_entities]
            # head_label = entities_labels[head_entities]
            # head_label_repr = self.entity_emb(head_label)

            tail_index = entities_start_index[tail_entities]
            # tail_label = entities_labels[tail_entities]
            # tail_label_repr = self.entity_emb(tail_label)

            # head_repr = torch.cat(
            #     (hidden_states[b][head_index], head_label_repr),
            #     dim=-1,
            # )
            # tail_repr = torch.cat(
            #     (hidden_states[b][tail_index], tail_label_repr),
            #     dim=-1,
            # )
            head_repr = hidden_states[b][head_index]
            tail_repr = hidden_states[b][tail_index]
            heads = self.ffnn_head(head_repr)
            tails = self.ffnn_tail(tail_repr)
            logits = self.rel_classifier(heads, tails)
            loss += self.loss_fct(logits, relation_labels)
            pred_relations = self.get_predicted_relations(logits, relations[b], entities[b])
            all_pred_relations.append(pred_relations)
        return loss, all_pred_relations

class RegionExtractionDecoderEXP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.entity_emb = nn.Embedding(3, config.hidden_size, scale_grad_by_freq=True)
        projection = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
        )
        self.ffnn_head = copy.deepcopy(projection)
        self.ffnn_tail = copy.deepcopy(projection)
        self.pair_geometric_head = PairGeometricHead(config)
        self.multi_pairs_geometric_head = MultiPairsGeometricHead(config)
        # self.rel_classifier = BiaffineAttention(config.hidden_size // 2, 2)
        self.loss_fct = nn.CrossEntropyLoss()

    def build_relation(self, relations, entities):
        batch_size = len(relations)
        new_relations = []
        for b in range(batch_size):
            if len(entities[b]["start"]) <= 2:
                entities[b] = {"end": [1, 1], "label": [0, 0], "start": [0, 0]}
            all_possible_relations = set(
                [
                    (i, j)
                    for i in range(len(entities[b]["label"]))
                    for j in range(len(entities[b]["label"]))
                ]
            )
            if len(all_possible_relations) == 0:
                all_possible_relations = set([(0, 1)])
            positive_relations = set(list(zip(relations[b]["head"], relations[b]["tail"])))
            # negative_relations = all_possible_relations - positive_relations
            # positive_relations = set([i for i in positive_relations if i in all_possible_relations])
            # reordered_relations = list(positive_relations) + list(negative_relations)
            relation_per_doc = {"head": [], "tail": [], "label": []}
            relation_per_doc["head"] = [i[0] for i in all_possible_relations]
            relation_per_doc["tail"] = [i[1] for i in all_possible_relations]
            relation_per_doc["label"] = [int(x in positive_relations) for x in all_possible_relations]
            assert len(relation_per_doc["head"]) != 0
            new_relations.append(relation_per_doc)
        return new_relations, entities

    def get_predicted_relations(self, logits, relations, entities):
        pred_relations = []
        for i, pred_label in enumerate(logits.argmax(-1)):
            if pred_label != 1:
                continue
            rel = {}
            rel["head_id"] = relations["head"][i]
            rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
            rel["head_type"] = entities["label"][rel["head_id"]]

            rel["tail_id"] = relations["tail"][i]
            rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
            rel["tail_type"] = entities["label"][rel["tail_id"]]
            rel["type"] = 1
            pred_relations.append(rel)
        return pred_relations

    def forward(self, hidden_states, entities, relations):
        batch_size, max_n_words, context_dim = hidden_states.size()
        device = hidden_states.device
        relations, entities = self.build_relation(relations, entities)
        loss = 0
        max_repr = 10
        all_pred_relations = []
        for b in range(batch_size):
            head_entities = torch.tensor(relations[b]["head"], device=device)
            tail_entities = torch.tensor(relations[b]["tail"], device=device)
            relation_labels = torch.tensor(relations[b]["label"], device=device)
            entities_start_index = torch.tensor(entities[b]["start"], device=device)
            entities_end_index = torch.tensor(entities[b]["end"], device=device)
            # entities_labels = torch.tensor(entities[b]["label"], device=device)
            head_index = entities_start_index[head_entities]
            tail_index = entities_start_index[tail_entities]

            # head_repr = torch.cat(
            #     (hidden_states[b][head_index], head_label_repr),
            #     dim=-1,
            # )
            # tail_repr = torch.cat(
            #     (hidden_states[b][tail_index], tail_label_repr),
            #     dim=-1,
            # )
            # for i, j in zip(entities_start_index, entities_end_index):
            #     if j - i > max_repr:
            #         j = i + max_repr
            #         head_repr = hidden_states[b][i:j]
            #     else:
            #         head_repr = hidden_states[b][i:i + max_repr]
            #         head_repr[j-i:max_repr] = 0
            head_repr = hidden_states[b][head_index]
            tail_repr = hidden_states[b][tail_index]
            # head_repr = head_repr.unsqueeze(0)
            # tail_repr = tail_repr.unsqueeze(0)
            heads = self.ffnn_head(head_repr)
            tails = self.ffnn_tail(tail_repr)
            logits4linking = self.pair_geometric_head(heads, tails)
            logits = self.multi_pairs_geometric_head(heads.unsqueeze(0), tails.unsqueeze(0), logits4linking, None)
            loss += self.loss_fct(logits, relation_labels)
            pred_relations = self.get_predicted_relations(logits, relations[b], entities[b])
            all_pred_relations.append(pred_relations)
        return loss, all_pred_relations

class RegionExtractionDecoderEXPv2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.entity_emb = nn.Embedding(3, config.hidden_size, scale_grad_by_freq=True)
        projection = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
        )
        self.ffnn_head = copy.deepcopy(projection)
        self.ffnn_tail = copy.deepcopy(projection)
        self.pair_geometric_head = PairGeometricHead(config, out=1)
        self.multi_pairs_geometric_head = MultiPairsGeometricHeadEXP(config)
        # self.rel_classifier = BiaffineAttention(config.hidden_size // 2, 2)
        self.loss_fct = nn.CrossEntropyLoss()

    def build_relation(self, relations, entities):
        batch_size = len(relations)
        new_relations = []
        for b in range(batch_size):
            if len(entities[b]["start"]) <= 2:
                entities[b] = {"end": [1, 1], "label": [0, 0], "start": [0, 0]}
            all_possible_relations = set(
                [
                    (i, j)
                    for i in range(len(entities[b]["label"]))
                    for j in range(len(entities[b]["label"]))
                ]
            )
            if len(all_possible_relations) == 0:
                all_possible_relations = set([(0, 1)])
            positive_relations = set(list(zip(relations[b]["head"], relations[b]["tail"])))
            # negative_relations = all_possible_relations - positive_relations
            # positive_relations = set([i for i in positive_relations if i in all_possible_relations])
            # reordered_relations = list(positive_relations) + list(negative_relations)
            relation_per_doc = {"head": [], "tail": [], "label": []}
            relation_per_doc["head"] = [i[0] for i in all_possible_relations]
            relation_per_doc["tail"] = [i[1] for i in all_possible_relations]
            relation_per_doc["label"] = [int(x in positive_relations) for x in all_possible_relations]
            assert len(relation_per_doc["head"]) != 0
            new_relations.append(relation_per_doc)
        return new_relations, entities

    def get_predicted_relations(self, logits, relations, entities):
        pred_relations = []
        for i, pred_label in enumerate(logits.argmax(-1)):
            if pred_label != 1:
                continue
            rel = {}
            rel["head_id"] = relations["head"][i]
            rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
            rel["head_type"] = entities["label"][rel["head_id"]]

            rel["tail_id"] = relations["tail"][i]
            rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
            rel["tail_type"] = entities["label"][rel["tail_id"]]
            rel["type"] = 1
            pred_relations.append(rel)
        return pred_relations

    def forward(self, hidden_states, entities, relations):
        batch_size, max_n_words, context_dim = hidden_states.size()
        device = hidden_states.device
        relations, entities = self.build_relation(relations, entities)
        loss = 0
        max_repr = 10
        all_pred_relations = []
        for b in range(batch_size):
            head_entities = torch.tensor(relations[b]["head"], device=device)
            tail_entities = torch.tensor(relations[b]["tail"], device=device)
            relation_labels = torch.tensor(relations[b]["label"], device=device)
            entities_start_index = torch.tensor(entities[b]["start"], device=device)
            entities_end_index = torch.tensor(entities[b]["end"], device=device)
            # entities_labels = torch.tensor(entities[b]["label"], device=device)
            head_index = entities_start_index[head_entities]
            tail_index = entities_start_index[tail_entities]
            head_repr = hidden_states[b][head_index]
            tail_repr = hidden_states[b][tail_index]
            # head_repr = head_repr.unsqueeze(0)
            # tail_repr = tail_repr.unsqueeze(0)
            heads = self.ffnn_head(head_repr)
            tails = self.ffnn_tail(tail_repr)
            logits4linking = self.pair_geometric_head(heads, tails)
            logits = self.multi_pairs_geometric_head(heads.unsqueeze(0), tails.unsqueeze(0), logits4linking, None)
            loss += self.loss_fct(logits, relation_labels)
            pred_relations = self.get_predicted_relations(logits, relations[b], entities[b])
            all_pred_relations.append(pred_relations)
        return loss, all_pred_relations


class RegionExtractionDecoderEXPv3(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        # self.pair_feat_extractor = nn.Linear(config.hidden_size, config.hidden_size//2)

        self.pair_geometric_head = PairGeometricHead(config.hidden_size, out=1)
        self.multi_pairs_geometric_head = MultiPairsGeometricHeadEXPV3(config.hidden_size)
        # self.multi_pairs_geometric_head = MultiPairsGeometricHeadEXPV4(config.hidden_size)
        # self.multi_pairs_geometric_head = MultiPairsGeometricHeadEXPV5(config.hidden_size)

        # self.loss_fct = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0]))
        self.loss_fct = nn.CrossEntropyLoss()

        self.loss_r0 = nn.BCEWithLogitsLoss()
        self.loss_r1 = nn.BCEWithLogitsLoss()

    def build_relation(self, relations, entities):
        batch_size = len(relations)
        new_relations = []
        for b in range(batch_size):
            if len(entities[b]["start"]) <= 2:
                entities[b] = {"end": [1, 1], "label": [0, 0], "start": [0, 0]}
            all_possible_relations = ([
                    (i, j)
                    for i in range(len(entities[b]["label"]))
                    for j in range(len(entities[b]["label"]))
                ])
            if len(all_possible_relations) == 0:
                all_possible_relations = [(0, 1)]
            positive_relations = set(list(zip(relations[b]["head"], relations[b]["tail"])))
            # negative_relations = all_possible_relations - positive_relations
            # positive_relations = set([i for i in positive_relations if i in all_possible_relations])
            # reordered_relations = list(positive_relations) + list(negative_relations)
            relation_per_doc = {"head": [], "tail": [], "label": []}
            relation_per_doc["head"] = [i[0] for i in all_possible_relations]
            relation_per_doc["tail"] = [i[1] for i in all_possible_relations]
            relation_per_doc["label"] = [int(x in positive_relations) for x in all_possible_relations]
            assert len(relation_per_doc["head"]) != 0
            new_relations.append(relation_per_doc)
        return new_relations, entities

    def get_predicted_relations(self, logits, relations, entities, logits_2=None):
        pred_relations = []
        if 1:
            def cal_distance(box0, box1):
                    return np.sqrt(abs(box0[0]-box1[0])**2 + abs(box0[1]-box1[1])**2)
            
            prob_linking = torch.softmax(logits, -1)[:,-1]
            # prob_linking = torch.sigmoid(logits)
            # prob_linking = logits
            pos_thres = 0.5
            prob_linking2 = torch.where(
                    prob_linking >= pos_thres, \
                    prob_linking,
                    torch.zeros_like(prob_linking))
            n_node = int(np.sqrt(prob_linking2.shape[0]))
            prob_matrix = prob_linking2.view(n_node, n_node).transpose(1, 0)
            threshold = torch.topk(prob_matrix, k=1)[0][:, -1]
            threshold = (threshold - 1e-3) * (threshold > pos_thres).float() # 1e-3
            # threshold = 0
            threshold = threshold.expand(n_node, n_node).reshape(n_node*n_node)
            for i, (pred_label_sigmoid, pred_logit) in enumerate(zip(prob_linking2, logits)):
                pred_prob = torch.softmax(pred_logit, -1)[1]
                # pred_prob = torch.sigmoid(pred_logit)
                # pred_prob = pred_logit
                pred_label = pred_prob>pos_thres
                cur_rel_threshold = threshold[i]
                if pred_label_sigmoid > cur_rel_threshold and pred_label == 1:
                    rel = {}
                    rel["head_id"] = relations["head"][i]
                    rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
                    rel["head_type"] = entities["label"][rel["head_id"]]

                    rel["tail_id"] = relations["tail"][i]
                    rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
                    rel["tail_type"] = entities["label"][rel["tail_id"]]
                    rel["type"] = 1
                    pred_relations.append(rel)
        else:
            for i, logit in enumerate(logits):
                # import pdb;pdb.set_trace()
                prob = torch.softmax(logit, dim=-1)[1]
                # prob = torch.sigmoid(logit)
                # prob = logit
                pred_label = int(prob>0.5)
                if pred_label != 1:
                    continue
                rel = {}
                rel["head_id"] = relations["head"][i]
                rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
                rel["head_type"] = entities["label"][rel["head_id"]]

                rel["tail_id"] = relations["tail"][i]
                rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
                rel["tail_type"] = entities["label"][rel["tail_id"]]
                rel["type"] = 1
                rel["prob"] = prob.item()
                pred_relations.append(rel)
            
            if logits_2 is not None:
                pred_relations_2 = []
                for i, logit in enumerate(logits_2):
                    prob = torch.sigmoid(logit)
                    pred_label = int(prob>0.5)
                    if pred_label != 1:
                        continue
                    rel = {}
                    rel["head_id"] = relations["head"][i]
                    rel["head"] = (entities["start"][rel["head_id"]], entities["end"][rel["head_id"]])
                    rel["head_type"] = entities["label"][rel["head_id"]]

                    rel["tail_id"] = relations["tail"][i]
                    rel["tail"] = (entities["start"][rel["tail_id"]], entities["end"][rel["tail_id"]])
                    rel["tail_type"] = entities["label"][rel["tail_id"]]
                    rel["type"] = 1
                    rel["prob"] = prob.item()
                    pred_relations_2.append(rel)
                # import pdb;pdb.set_trace()

                # pred2 = set([(t['head_id'],t['tail_id']) for t in pred_relations_2])
                # pred_relations = [t for t in pred_relations if (t['head_id'],t['tail_id']) in pred2]
                # tmp_relations = [t for t in pred_relations if (t['head_id'],t['tail_id']) not in pred2]

                # pred_relations_2.extend(tmp_relations)
                # pred_relations = pred_relations_2
        # print([t['prob'] for t in pred_relations])
        return pred_relations

    def forward(self, hidden_states, entities, relations):
        batch_size, max_n_words, context_dim = hidden_states.size()
        device = hidden_states.device
        relations, entities = self.build_relation(relations, entities)
        loss = 0
        max_repr = 10
        all_pred_relations = []
        for b in range(batch_size):
            head_entities = torch.tensor(relations[b]["head"], device=device)
            tail_entities = torch.tensor(relations[b]["tail"], device=device)
            relation_labels = torch.tensor(relations[b]["label"], device=device)
            entities_start_index = torch.tensor(entities[b]["start"], device=device)
            entities_end_index = torch.tensor(entities[b]["end"], device=device)
            # entities_labels = torch.tensor(entities[b]["label"], device=device)
            head_index = entities_start_index[head_entities]
            tail_index = entities_start_index[tail_entities]
            head_repr = hidden_states[b][head_index]
            tail_repr = hidden_states[b][tail_index]
            # head_repr = head_repr.unsqueeze(0)
            # tail_repr = tail_repr.unsqueeze(0)
            # heads = self.pair_feat_extractor(head_repr)
            # tails = self.pair_feat_extractor(tail_repr)
            heads = head_repr
            tails = tail_repr
            logits4linking = self.pair_geometric_head(heads, tails)
            # print(logits4linking.shape)
            # 设置平滑系数
            smooth = 0.1
            smooth_label = logits4linking * (1 - smooth) + smooth / 2
            loss += self.loss_r0(smooth_label, relation_labels.float())*0.5 # *0.5
            # loss += self.loss_r0(logits4linking, relation_labels.float())*0.5 # *0.5

            logits = self.multi_pairs_geometric_head(heads.unsqueeze(0), tails.unsqueeze(0), logits4linking, relation_labels)
            loss += self.loss_fct(logits, relation_labels)
            # cascade_loss, logits = self.multi_pairs_geometric_head(heads.unsqueeze(0), tails.unsqueeze(0), logits4linking, relation_labels)
            # loss += cascade_loss

            # loss += self.loss_r1(logits, relation_labels.float())

            if 0:
                n_seg = int(np.sqrt(logits4linking.shape[0]))
                # prob_lk = torch.sigmoid(logits.view(1, n_seg, n_seg))
                prob_lk = torch.softmax(logits.view(1, n_seg, n_seg, 2), -1)[:,:,:,1]
                # prob_lk = logits.view(1, n_seg, n_seg)
                positive_label_mask = relation_labels.view(1, n_seg, n_seg)
                # import pdb;pdb.set_trace()
                mu_p = torch.mul(prob_lk, positive_label_mask).sum(1, keepdim=True) / (positive_label_mask.sum(1, keepdim=True) + 1e-7)
                var_p = torch.pow(((prob_lk - mu_p) * positive_label_mask), 2).sum(1) / (positive_label_mask.sum(1) + 1e-7) # [b, T]
                var_mask = (positive_label_mask.sum(1) > 1).float()
                var_p = (var_p * var_mask).sum(1) / (var_mask.sum(1) + 1e-7)
                var_p = var_p.mean()
                # if var_p > 0:
                #     print(var_p)
                loss += var_p*0.5
            
            # pred_relations = self.get_predicted_relations(logits, relations[b], entities[b], logits4linking)
            pred_relations = self.get_predicted_relations(logits, relations[b], entities[b])
            all_pred_relations.append(pred_relations)
        return loss, all_pred_relations


class ErnieLayoutForRelationExtraction(ErnieLayoutPretrainedModel):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = ErnieLayoutConfig

    def __init__(self, config):
        super().__init__(config)
        self.ernie_layout = ErnieLayoutModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.extractor = RegionExtractionDecoder(config)

        self.init_weights()

    def _calc_visual_bbox(self, image_feature_pool_shape, bbox, device, final_shape):
        visual_bbox_x = torch.div(
            torch.arange(
                0,
                1000 * (image_feature_pool_shape[1] + 1),
                1000,
                device=device,
                dtype=bbox.dtype,
            ),
            self.config.image_feature_pool_shape[1],
            rounding_mode="floor",
        )
        visual_bbox_y = torch.div(
            torch.arange(
                0,
                1000 * (self.config.image_feature_pool_shape[0] + 1),
                1000,
                device=device,
                dtype=bbox.dtype,
            ),
            self.config.image_feature_pool_shape[0],
            rounding_mode="floor",
        )
        visual_bbox = torch.stack(
            [
                visual_bbox_x[:-1].repeat(image_feature_pool_shape[0], 1),
                visual_bbox_y[:-1].repeat(image_feature_pool_shape[1], 1).transpose(0, 1),
                visual_bbox_x[1:].repeat(image_feature_pool_shape[0], 1),
                visual_bbox_y[1:].repeat(image_feature_pool_shape[1], 1).transpose(0, 1),
            ],
            dim=-1,
        ).view(-1, bbox.size(-1))

        visual_bbox = visual_bbox.repeat(final_shape[0], 1, 1)

        return visual_bbox

    def get_input_embeddings(self):
        return self.ernie_layout.embeddings.word_embeddings

    def resize_position_embeddings(self, new_num_position_embeddings):
        """
        Resizes position embeddings of the model if `new_num_position_embeddings != config.max_position_embeddings`.

        Arguments:
            new_num_position_embeddings (`int`):
                The number of new position embedding matrix. If position embeddings are learned, increasing the size
                will add newly initialized vectors at the end, whereas reducing the size will remove vectors from the
                end.
        """
        self.ernie_layout.resize_position_embeddings(
            new_num_position_embeddings)

    def forward(
            self,
            input_ids=None,
            bbox=None,
            pixel_values=None,
            attention_mask=None,
            token_type_ids=None,
            position_ids=None,
            head_mask=None,
            labels=None,
            entities=None,
            relations=None,
            **kwargs
    ):
        r"""
        entities (list of dicts of shape `(batch_size,)` where each dict contains:
            {
                'start': `torch.IntTensor` of shape `(num_entites)`,
                    Each value in the list represents the id of the token (element of range(0, len(tokens)) where the
                    entity starts
                'end': `torch.IntTensor` of shape `(num_entites)`,
                    Each value in the list represents the id of the token (element of range(0, len(tokens)) where the
                    entity ends
                'label': `torch.IntTensor` of shape `(num_entites)`
                    Each value in the list represents the label (as an int) of the entity
            }
        relations (list of dicts of shape `(batch_size,)` where each dict contains:
            {
                'head': `torch.IntTensor` of shape `(num_entites)`,
                    Each value in the list represents the key of a different relation. A value can be used to map to
                    the entity list as it tells you what index to inspect in any of the lists inside the entities dict
                    (reps the id of the entity `(element of range(0, len(entities)`)
                'tail': `torch.IntTensor` of shape `(num_entites)`,
                    Each value in the list represents the value of a different relation. A value can be used to map to
                    the entity list as it tells you what index to inspect in any of the lists inside the entities dict
                    (reps the id of the entity `(element of range(0, len(entities)`)
                'start_index': `torch.IntTensor` of shape `(num_entites)`,
                    Each value in this list represents the start index (element of range(0, len(tokens)) for the
                    combined head and tail entities e.g. `min(entities['start']['head'], entities['start']['tail'])`
                'end_index': `torch.IntTensor` of shape `(num_entites)`,
                    Each value in this list represents the end index (element of range(0, len(tokens)) for the
                    combined head and tail entities e.g. `min(entities['end']['head'], entities['end']['tail'])`
            }
        """

        input_shape = input_ids.size()
        device = input_ids.device

        visual_shape = list(input_shape)
        visual_shape[1] = self.ernie_layout.config.image_feature_pool_shape[0] * \
            self.ernie_layout.config.image_feature_pool_shape[1]
        visual_shape = torch.Size(visual_shape)
        final_shape = list(input_shape)
        final_shape[1] = final_shape[1] + visual_shape[1]
        final_shape = torch.Size(final_shape)
        visual_bbox = self._calc_visual_bbox(self.config.image_feature_pool_shape, bbox, device, final_shape)

        visual_position_ids = torch.arange(0, visual_shape[1], dtype=torch.long, device=device).repeat(
            input_shape[0], 1
        )

        initial_image_embeddings = self.ernie_layout._calc_img_embeddings(
            image=pixel_values,
            bbox=visual_bbox,
            position_ids=visual_position_ids,
        )

        outputs = self.ernie_layout(
            input_ids=input_ids,
            bbox=bbox,
            image=pixel_values,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )
        seq_length = input_ids.shape[1]
        
        sequence_output, final_image_embeddings = outputs[0][:, :seq_length], outputs[0][:, seq_length:]
        # cls_final_output = sequence_output[:, 0, :]
        # # average-pool the visual embeddings
        # pooled_initial_image_embeddings = initial_image_embeddings.mean(dim=1)
        # pooled_final_image_embeddings = final_image_embeddings.mean(dim=1)
        # # concatenate with cls_final_output
        # sequence_output = torch.cat([
        #     cls_final_output, pooled_initial_image_embeddings,
        #     pooled_final_image_embeddings
        # ], dim=1)

        sequence_output = self.dropout(sequence_output)
        loss, pred_relations = self.extractor(sequence_output, entities, relations)

        return ModelOutput(
            loss=loss,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )


class LayoutLMv3ForRelationExtraction(LayoutLMv3PreTrainedModel):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = LayoutLMv3Config

    def __init__(self, config):
        super().__init__(config)

        self.layoutlmv3 = LayoutLMv3Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        # self.extractor = RegionExtractionDecoder(config)
        self.extractor = RegionExtractionDecoderForAllEntities(config)
        
        self.init_weights()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        bbox: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.LongTensor] = None,
        entities=None,
        relations=None,
    ) -> Union[Tuple, TokenClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the token classification loss. Indices should be in `[0, ..., config.num_labels - 1]`.
        Returns:
        Examples:
        ```python
        >>> from transformers import AutoProcessor, AutoModelForTokenClassification
        >>> from datasets import load_dataset
        >>> processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        >>> model = AutoModelForTokenClassification.from_pretrained("microsoft/layoutlmv3-base", num_labels=7)
        >>> dataset = load_dataset("nielsr/funsd-layoutlmv3", split="train")
        >>> example = dataset[0]
        >>> image = example["image"]
        >>> words = example["tokens"]
        >>> boxes = example["bboxes"]
        >>> word_labels = example["ner_tags"]
        >>> encoding = processor(image, words, boxes=boxes, word_labels=word_labels, return_tensors="pt")
        >>> outputs = model(**encoding)
        >>> loss = outputs.loss
        >>> logits = outputs.logits
        ```"""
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
            # use_custom_position=True,
        )

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]

        # only take the text part of the output representations
        # output[0].shape[1] = seq_length + [CLS] + image_token(224*224/(16*16))
        sequence_output = outputs[0][:, :seq_length]
        sequence_output = self.dropout(sequence_output)
        loss, pred_relations = self.extractor(sequence_output, entities, relations)
        
        return ModelOutput(
            loss=loss,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )


class LayoutLMv3ForREAndSER(LayoutLMv3PreTrainedModel):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = LayoutLMv3Config

    def __init__(self, config):
        super().__init__(config)
        # ser config
        self.num_labels = config.num_labels
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        
        self.layoutlmv3 = LayoutLMv3Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        # self.extractor = RegionExtractionDecoder(config)
        self.extractor = RegionExtractionDecoderForAllEntities(config)
        
        self.init_weights()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        bbox: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.LongTensor] = None,
        entities=None,
        relations=None,
    ) -> Union[Tuple, TokenClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the token classification loss. Indices should be in `[0, ..., config.num_labels - 1]`.
        Returns:
        Examples:
        ```python
        >>> from transformers import AutoProcessor, AutoModelForTokenClassification
        >>> from datasets import load_dataset
        >>> processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        >>> model = AutoModelForTokenClassification.from_pretrained("microsoft/layoutlmv3-base", num_labels=7)
        >>> dataset = load_dataset("nielsr/funsd-layoutlmv3", split="train")
        >>> example = dataset[0]
        >>> image = example["image"]
        >>> words = example["tokens"]
        >>> boxes = example["bboxes"]
        >>> word_labels = example["ner_tags"]
        >>> encoding = processor(image, words, boxes=boxes, word_labels=word_labels, return_tensors="pt")
        >>> outputs = model(**encoding)
        >>> loss = outputs.loss
        >>> logits = outputs.logits
        ```"""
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
        )

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]

        # only take the text part of the output representations
        # output[0].shape[1] = seq_length + [CLS] + image_token(224*224/(16*16))
        sequence_output = outputs[0][:, :seq_length]
        sequence_output = self.dropout(sequence_output)
        # re loss
        loss, pred_relations = self.extractor(sequence_output, entities, relations)
        
        # ser loss
        logits = self.classifier(sequence_output)
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss += loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return ModelOutput(
            loss=loss,
            logits=logits,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )



class LayoutLMv3EXPForRelationExtraction(LayoutLMv3PreTrainedModel):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = LayoutLMv3Config

    def __init__(self, config):
        super().__init__(config)

        # self.layoutlmv3 = LayoutLMv3ModelEXP(config)
        self.layoutlmv3 = LayoutLMv3Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        # self.extractor = RegionExtractionDecoder(config)
        # self.extractor = RegionExtractionDecoderEXP(config)
        # self.extractor = RegionExtractionDecoderEXPv2(config)
        self.extractor = RegionExtractionDecoderEXPv3(config)
        self.init_weights()

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            bbox: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            token_type_ids: Optional[torch.LongTensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            head_mask: Optional[torch.FloatTensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            pixel_values: Optional[torch.LongTensor] = None,
            entities=None,
            relations=None,
    ) -> Union[Tuple, TokenClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the token classification loss. Indices should be in `[0, ..., config.num_labels - 1]`.
        Returns:
        Examples:
        ```python
        >>> from transformers import AutoProcessor, AutoModelForTokenClassification
        >>> from datasets import load_dataset
        >>> processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        >>> model = AutoModelForTokenClassification.from_pretrained("microsoft/layoutlmv3-base", num_labels=7)
        >>> dataset = load_dataset("nielsr/funsd-layoutlmv3", split="train")
        >>> example = dataset[0]
        >>> image = example["image"]
        >>> words = example["tokens"]
        >>> boxes = example["bboxes"]
        >>> word_labels = example["ner_tags"]
        >>> encoding = processor(image, words, boxes=boxes, word_labels=word_labels, return_tensors="pt")
        >>> outputs = model(**encoding)
        >>> loss = outputs.loss
        >>> logits = outputs.logits
        ```"""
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
        )

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]

        # only take the text part of the output representations
        # output[0].shape[1] = seq_length + [CLS] + image_token(224*224/(16*16))
        sequence_output = outputs[0][:, :seq_length]
        sequence_output = self.dropout(sequence_output)
        loss, pred_relations = self.extractor(sequence_output, entities, relations)

        return ModelOutput(
            loss=loss,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )


class LayoutLMv3ForREAndSEREXP(LayoutLMv3PreTrainedModel):
    # _keys_to_ignore_on_load_unexpected = [r"pooler"]
    # _keys_to_ignore_on_load_missing = [r"position_ids"]
    config_class = LayoutLMv3Config

    def __init__(self, config):
        super().__init__(config)
        # ser config
        self.num_labels = config.num_labels
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        
        self.layoutlmv3 = LayoutLMv3Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        # self.extractor = RegionExtractionDecoder(config)
        self.extractor = RegionExtractionDecoderEXPv2(config)
        
        self.init_weights()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        bbox: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.LongTensor] = None,
        entities=None,
        relations=None,
    ) -> Union[Tuple, TokenClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the token classification loss. Indices should be in `[0, ..., config.num_labels - 1]`.
        Returns:
        Examples:
        ```python
        >>> from transformers import AutoProcessor, AutoModelForTokenClassification
        >>> from datasets import load_dataset
        >>> processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        >>> model = AutoModelForTokenClassification.from_pretrained("microsoft/layoutlmv3-base", num_labels=7)
        >>> dataset = load_dataset("nielsr/funsd-layoutlmv3", split="train")
        >>> example = dataset[0]
        >>> image = example["image"]
        >>> words = example["tokens"]
        >>> boxes = example["bboxes"]
        >>> word_labels = example["ner_tags"]
        >>> encoding = processor(image, words, boxes=boxes, word_labels=word_labels, return_tensors="pt")
        >>> outputs = model(**encoding)
        >>> loss = outputs.loss
        >>> logits = outputs.logits
        ```"""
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
        )

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]

        # only take the text part of the output representations
        # output[0].shape[1] = seq_length + [CLS] + image_token(224*224/(16*16))
        sequence_output = outputs[0][:, :seq_length]
        sequence_output = self.dropout(sequence_output)
        # re loss
        loss, pred_relations = self.extractor(sequence_output, entities, relations)
        
        # ser loss
        logits = self.classifier(sequence_output)
        if labels is not None:
            loss_fct = CrossEntropyLoss()
            loss += loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return ModelOutput(
            loss=loss,
            logits=logits,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )


from transformers import LayoutLMv2Model, LayoutLMv2PreTrainedModel
class LayoutXLMForRelationExtraction(LayoutLMv2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.layoutlmv2 = LayoutLMv2Model(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.extractor = RegionExtractionDecoder(config)
        self.init_weights()

    def forward(
        self,
        input_ids,
        bbox,
        labels=None,
        pixel_values=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        entities=None,
        relations=None,
    ):
        outputs = self.layoutlmv2(
            input_ids=input_ids,
            bbox=bbox,
            image=pixel_values,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )

        seq_length = input_ids.size(1)
        sequence_output, image_output = outputs[0][:, :seq_length], outputs[0][:, seq_length:]
        sequence_output = self.dropout(sequence_output)
        loss, pred_relations = self.extractor(sequence_output, entities, relations)

        return ModelOutput(
            loss=loss,
            entities=entities,
            relations=relations,
            pred_relations=pred_relations,
            hidden_states=outputs[0],
        )


