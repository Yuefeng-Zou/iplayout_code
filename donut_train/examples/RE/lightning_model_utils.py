import torch.nn as nn
import torch
from transformers.models.layoutlmv3.modeling_layoutlmv3 import (
    LayoutLMv3PreTrainedModel,
    LayoutLMv3TextEmbeddings,
    LayoutLMv3Encoder,
    LayoutLMv3Layer,
    LayoutLMv3Model,
    LayoutLMv3PatchEmbeddings,
    LayoutLMv3Config)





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