import torch
from torch import nn

# Source: https://github.com/mlee47/LLMVS/blob/main/networks/model.py
# This substitutes the max pooling operation with just the transformer, since the max pooling is always applied at the input.
# Therefore 
class LLMVS(nn.Module):
    def __init__(self,input_dim, transformer_dim,heads,num_layers):
        super().__init__()
        encoder_layer_agg = nn.TransformerEncoderLayer(d_model = transformer_dim, nhead = heads, batch_first = True)
        self.init_proj = nn.Linear(input_dim,transformer_dim)
        self.init_norm = nn.LayerNorm(transformer_dim)
        self.transformer_encoder_agg = nn.TransformerEncoder(encoder_layer_agg, num_layers=num_layers)
        self.mlp_head = torch.nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim//2),
            nn.LayerNorm(transformer_dim// 2), 
            nn.ReLU(),
            nn.Linear(transformer_dim//2, transformer_dim//4),
            nn.ReLU(),
            nn.Linear(transformer_dim//4, transformer_dim//8),
            nn.LayerNorm(transformer_dim // 8),
            nn.ReLU(),
            nn.Linear(transformer_dim//8, transformer_dim//16),
            nn.ReLU(),
            nn.Linear(transformer_dim//16, 1),
            nn.Sigmoid()
        )
    def forward(self,x,mask = None):
        x = self.init_proj(x)
        x = self.init_norm(x)
        src_key_padding_mask= None
        if mask is not None:
            src_key_padding_mask = ~mask 
        x = self.transformer_encoder_agg(x,src_key_padding_mask =src_key_padding_mask )
        x = self.mlp_head(x)
        return {'model_predictions':x.squeeze()}