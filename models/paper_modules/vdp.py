"""Visual-conditioned dynamic prompting, extracted without changing checkpoint keys."""
import torch
import random
import torch.nn as nn
import torch.nn.functional as F

class VDP(nn.Module):
    def __init__(self, length=5, embed_dim=768, embedding_key='mean', prompt_init='uniform', prompt_pool=False,
                 prompt_key=False, pool_size=None, top_k=None, batchwise_prompt=False, prompt_key_init='uniform', output_dim=None, prompt_key_path=None):
        super().__init__()

        self.prompt_dict = torch.zeros(pool_size)
        self.length = length
        self.embed_dim = embed_dim
        self.prompt_pool = prompt_pool
        self.embedding_key = embedding_key
        self.prompt_init = prompt_init
        self.prompt_key = prompt_key
        self.pool_size = pool_size
        self.top_k = top_k
        self.batchwise_prompt = batchwise_prompt
        self.prompt_key_path = prompt_key_path
        self.prompt_key_init = prompt_key_init

        if self.prompt_pool:

            prompt_pool_shape = (pool_size, length, embed_dim//2)
            if prompt_init == 'zero':
                self.prompt = nn.Parameter(torch.zeros(prompt_pool_shape))
            elif prompt_init == 'uniform':

                self.prompt = nn.Parameter(torch.randn(prompt_pool_shape) / output_dim ** 0.5)

        if prompt_key:
            key_shape = (pool_size, embed_dim)
            if prompt_key_path:
                self.prompt_key_init = None
                centers = torch.load(
                    prompt_key_path,
                    map_location="cpu",
                ).float()

                if centers.shape != key_shape:
                    raise ValueError(
                        f"Loaded key shape {tuple(centers.shape)} "
                        f"does not match expected {key_shape}"
                    )

                centers = F.normalize(
                    centers,
                    dim=1,
                    eps=1e-12,
                )

                self.prompt_key = nn.Parameter(
                    centers.clone(), requires_grad=False
                )
            elif prompt_key_init in (
                "centered_repeat", "noisy_repeat", "partial_repeat"
            ):
                with torch.no_grad():
                    prompt = self.prompt.detach()  # [K, L, 1024]
                    prompt_mean = prompt.mean(dim=1)

                    if prompt_key_init == "centered_repeat":
                        key = prompt_mean - prompt_mean.mean(dim=0, keepdim=True)

                    elif prompt_key_init == "noisy_repeat":
                        noise = torch.randn_like(prompt_mean)
                        key = prompt_mean + noise * prompt_mean.std(unbiased=False) * 0.01

                    else:
                        n = max(1, prompt.shape[1] // 2)
                        key = prompt[:, :n, :].mean(dim=1)

                    key_init = key.repeat(1, 2)  # [K, 2048]

                self.prompt_key = nn.Parameter(key_init.clone())
            elif prompt_key_init == "prompt_proj":
                # 将 prompt 均值映射为 routing keys
                self.prompt_key = None
                self.prompt_to_key = nn.Sequential(
                    nn.Linear(embed_dim//2, 128, bias=False),
                    nn.Linear(128, embed_dim, bias=False),
                )
            elif prompt_key_init == 'zero':
                self.prompt_key = nn.Parameter(torch.zeros(key_shape), requires_grad=False)
            elif prompt_key_init == 'uniform':
                self.prompt_key = nn.Parameter(torch.randn(key_shape), requires_grad=False)
                nn.init.uniform_(self.prompt_key, -1, 1)

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        """Normalizes a given vector or matrix."""
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, x_embed, prompt_mask=None, cls_features=None):

        out = dict()
        if self.prompt_key_init == "prompt_proj":
            prompt_mean = self.prompt.mean(dim=1)  
            self.prompt_key = self.prompt_to_key(prompt_mean)
            
        if self.prompt_pool:
            if self.embedding_key == 'mean':
                x_embed_ = x_embed.flatten(start_dim=2)
                x_embed_mean = torch.mean(x_embed_, dim=2)
            elif self.embedding_key == 'max':
                x_embed_mean = torch.max(x_embed, dim=1)[0]
            elif self.embedding_key == 'mean_max':
                x_embed_mean = torch.max(x_embed, dim=1)[0] + 2 * torch.mean(x_embed, dim=1)
            elif self.embedding_key == 'cls':
                if cls_features is None:
                    x_embed_ = x_embed.flatten(start_dim=2)
                    x_embed_mean = torch.max(x_embed_, dim=2)[0]
                else:
                    x_embed_mean = cls_features
            else:
                raise NotImplementedError("Not supported way of calculating embedding keys!")

            prompt_norm = self.l2_normalize(self.prompt_key, dim=1)
            x_embed_norm = self.l2_normalize(x_embed_mean, dim=1)

            similarity = torch.matmul(x_embed_norm, prompt_norm.t())

            if prompt_mask is None:
                _, idx = torch.topk(similarity, k=self.top_k, dim=1)
            else:
                idx = prompt_mask

            batched_prompt_raw = self.prompt[idx]
            batched_prompt = batched_prompt_raw

            out['prompt_idx'] = idx
            out['x_embed_norm'] = x_embed_norm

            batched_key_norm = prompt_norm[idx]
            out['selected_key'] = batched_key_norm
            x_embed_norm = x_embed_norm.unsqueeze(1)
            sim = batched_key_norm * x_embed_norm

            reduce_sim = torch.sum(sim) / x_embed.shape[0]

            out['reduce_sim'] = reduce_sim
        else:
            if self.prompt_init == 'zero':
                self.prompt = nn.Parameter(torch.zeros(self.length, self.embed_dim))
            elif self.prompt_init == 'uniform':
                self.prompt = nn.Parameter(torch.randn(self.length, self.embed_dim))
                nn.init.uniform_(self.prompt)
            batched_prompt = self.prompt.unsqueeze(0).expand(x_embed.shape[0], -1, -1)

        out['total_prompt_len'] = batched_prompt.shape[1]
        out['batched_prompt'] = batched_prompt


        return out

VisualPrompt = VDP

VisualConditionedDynamicPrompting = VDP
