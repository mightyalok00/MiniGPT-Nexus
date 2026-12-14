import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(384)
        self.qkv = nn.Linear(384, 1152, bias=False)
        self.out = nn.Linear(384, 384, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 1536), nn.GELU(), nn.Linear(1536, 384)
        )

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .reshape(b, t, 3, 6, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, 384))
        return x + self.ff(x)


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(8192, 384)
        self.pos = nn.Embedding(512, 384)
        self.layers = nn.Sequential(*[Block() for _ in range(8)], nn.LayerNorm(384))
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, y=None):
        h = self.layers(
            self.tokens(x) + self.pos(torch.arange(x.size(1), device=x.device))
        )
        if y is None:
            return F.linear(h[:, -1], self.tokens.weight).float()
        return F.cross_entropy(
            F.linear(h, self.tokens.weight).flatten(0, 1), y.flatten()
        )

    @torch.inference_mode()
    def generate(self, ids, limit=48, temp=0):
        x = torch.tensor([ids[-512:]], device=self.pos.weight.device)
        result = []
        with torch.autocast("cuda", dtype=torch.float16):
            for _ in range(limit):
                scores = self(x[:, -512:])
                scores[:, [0, 2, 3]] = -torch.inf
                if temp:
                    vals, idx = scores.topk(32)
                    tok = idx.gather(1, torch.multinomial((vals / temp).softmax(-1), 1))
                else:
                    tok = scores.argmax(-1, keepdim=True)
                n = tok.item()
                if n == 1:
                    break
                result.append(n)
                x = torch.cat([x, tok], 1)
        return result
