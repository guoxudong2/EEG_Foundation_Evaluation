import torch
import torch.nn as nn
from downstream.Modules.NeuroGPT.src.embedder.make import make_embedder
from downstream.Modules.NeuroGPT.src.decoder.make_decoder import make_decoder
from downstream.Modules.NeuroGPT.src.decoder.unembedder import make_unembedder
from downstream.Modules.NeuroGPT.src.model import Model        # 从原仓提取

class NeuroGPTBackbone(nn.Module):
    """
    把 EEG 张量 [B, C, T] 映射为序列:
        S = C  (23 tokens)
        in_dim = T (500 features)
    再走 CSM-GPT → 分类
    """
    def __init__(
        self,
        n_channels: int = 23,   # C
        win_len:    int = 500,  # T
        embed_dim:  int = 1024,
        n_layer:    int = 6,
        n_head:     int = 16,
        dropout:    float = 0.1,
    ):
        super().__init__()

        in_dim = win_len                   # =500
        self.n_channels = n_channels       # =23

        # Embedder / Decoder / Unembedder
        embedder = make_embedder(
            architecture     = "GPT",
            training_style   = "decoding",
            in_dim           = in_dim,         # 500
            embed_dim        = embed_dim,
            num_hidden_layers= 1,
            dropout          = dropout,
            n_positions      = 512,
        )

        decoder = make_decoder(
            architecture          = "GPT",
            num_hidden_layers     = n_layer,
            embed_dim             = embed_dim,
            num_attention_heads   = n_head,
            n_positions           = 512,
            intermediate_dim_factor = 4,
            hidden_activation     = "gelu_new",
            dropout               = dropout,
        )
        #decoder.switch_decoding_mode(is_decoding_mode=True, num_decoding_classes=2)

        unembedder = make_unembedder(
            embed_dim        = embed_dim,
            out_dim          = 1,
            num_hidden_layers= 1,
            dropout          = dropout,
        )

        self.core = Model(None, embedder, decoder, unembedder)

    # --------------------------------------------------------
    # Forward:  [B, C, T] → [B, S=C, in_dim=T] → Model
    # --------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : Tensor of shape [B, C, T]   (23×500)
        """
        B, C, T = x.shape
        assert C == self.n_channels,  f"Expect {self.n_channels} channels, got {C}"
        assert T == 500,              f"Expect win_len=500, got {T}"

        seq = x.contiguous()           # memory-continuous
        # 现在 S = 23，in_dim = 500
        batch = {
            "inputs":          seq,                           # [B, 23, 500]
            "attention_mask":  torch.ones(B, C,               # 同步到 S=23
                                          dtype=torch.long,
                                          device=x.device),
        }

        feat_dict = self.core(batch)
        logits = feat_dict["decoding_logits"]
        return logits
