from typing import Tuple
"""Pseudo-label guided intra-region modeling; legacy parameter names are retained."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def topk_patch_aggregate(
    feats: torch.Tensor,
    scores: torch.Tensor,
    top_k: int,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    对每个 ROI、每个类别，从所有 patch 中选择 Top-K patch，
    再根据对应分数加权聚合，生成类别条件视觉嵌入。

    Args:
        feats:
            Patch features，形状 [N, P, D]。
            N: ROI 数量
            P: 每个 ROI 的 patch 数量，例如 50
            D: patch feature 维度，例如 1024

        scores:
            每个 patch 对每个类别的分数，形状 [N, P, C]。
            C: 类别数量，例如 48

        top_k:
            每个类别选择的 patch 数量。
            最大值为 P，即 feats.shape[1]。

        temperature:
            Top-K patch 权重的 softmax 温度。
            必须大于 0。

    Returns:
        aggregated_feats:
            每个 ROI、每个类别对应的聚合视觉嵌入，
            形状 [N, C, D]。

        topk_indices:
            每个类别选择的 Top-K patch 索引，
            形状 [N, C, K]。

        topk_weights:
            每个类别 Top-K patches 的归一化权重，
            形状 [N, C, K]。
    """

    if feats.ndim != 3:
        raise ValueError(
            f"`feats` must have shape [N, P, D], "
            f"but got {tuple(feats.shape)}."
        )

    if scores.ndim != 3:
        raise ValueError(
            f"`scores` must have shape [N, P, C], "
            f"but got {tuple(scores.shape)}."
        )

    if feats.shape[:2] != scores.shape[:2]:
        raise ValueError(
            "The ROI and patch dimensions of feats and scores must match: "
            f"feats={tuple(feats.shape)}, scores={tuple(scores.shape)}."
        )

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(
            f"`top_k` must be a positive integer, but got {top_k}."
        )

    if temperature <= 0:
        raise ValueError(
            f"`temperature` must be greater than 0, "
            f"but got {temperature}."
        )

    _, num_patches, _ = feats.shape

    k = min(top_k, num_patches)

    topk_scores, topk_indices = torch.topk(
        scores,
        k=k,
        dim=1,
        largest=True,
        sorted=True,
    )

    topk_weights = F.softmax(
        topk_scores / temperature,
        dim=1,
    )

    full_weights = torch.zeros_like(scores).scatter(
        dim=1,
        index=topk_indices,
        src=topk_weights,
    )

    aggregated_feats = torch.einsum(
        "npc,npd->ncd",
        full_weights,
        feats,
    )

    topk_indices = topk_indices.permute(0, 2, 1).contiguous()
    topk_weights = topk_weights.permute(0, 2, 1).contiguous()

    return aggregated_feats, topk_indices, topk_weights

class CGIM(nn.Module):
    def __init__(
        self,
        input_size,
        dropout_v=0.0,
        nonlinear=True,
        passing_v=False,
        topk=50,
        attention_mode="unmasked",
    ):

        super().__init__()
        if attention_mode not in {"masked", "unmasked", 'cca_only', 'pooling'}:
            raise ValueError(
                "attention_mode must be 'masked' or 'unmasked'"
            )

        self.hidden = 512

        if nonlinear:
            self.q = nn.Sequential(nn.Linear(input_size, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.hidden), nn.Tanh())
        else:
            self.q = nn.Linear(input_size, 512)
        if passing_v:
            self.v = nn.Sequential(
                nn.Dropout(dropout_v),
                nn.Linear(input_size, input_size),
                nn.ReLU()
            )
        else:
            self.v = nn.Identity()

        self.top_k = topk
        self.attention_mode = attention_mode

    def forward(
        self,
        feats,
        c,
        gt_labels=None,
        use_gt_oracle=False,
        gt_token_weights=None,
        oracle_mode="aggregation",
        guidance_class="correct",
        wrong_labels=None,
    ):
        """
        feats: [N, P, D]
        c:     [N, P, C]

        gt_labels: [N]
            Matched category-channel indices.
            -1 denotes unmatched/background regions.

        gt_token_weights: [N, P]
            Nonnegative foreground occupancy weights derived from
            matched GT masks, aligned with the RoI token ordering.
            Set the global token's weight to zero.

        use_gt_oracle:
            Replace aggregation weights for the matched GT category.
            Attention computation remains unchanged.
        """
        N, P, D = feats.shape

        if c.ndim != 3 or c.shape[:2] != (N, P):
            raise ValueError("c must have shape [N, P, C]")

        k = P if self.top_k is None else min(self.top_k, P)
        if k < 1:
            raise ValueError("topk must be positive or None")

        C = c.shape[-1]
        V = self.v(feats)

        if self.attention_mode == "pooling":
            if use_gt_oracle:
                raise ValueError(
                    "Use the complete CCA model for GT-guidance experiments."
                )

            pooled = feats.mean(dim=1, keepdim=True)
            Q = self.q(feats)
            pooled_query = self.q(pooled)

            A_logits = torch.matmul(
                Q, pooled_query.transpose(1, 2)
            ) / (Q.shape[-1] ** 0.5)

            shared_A = F.softmax(A_logits, dim=1)
            shared_B = torch.matmul(shared_A.transpose(1, 2), V)

            return (
                shared_A.expand(-1, -1, C),
                shared_B.expand(-1, C, -1),
            )

        m_feats, topk_indices, topk_weights = topk_patch_aggregate(
            feats=feats,
            scores=c,
            top_k=k,
        )

        cca_weights = feats.new_zeros(N, P, C)
        cca_weights.scatter_(
            dim=1,
            index=topk_indices.permute(0, 2, 1),
            src=topk_weights.permute(0, 2, 1).to(
                device=feats.device,
                dtype=feats.dtype,
            ),
        )

        if oracle_mode not in {"aggregation", "attention"}:
            raise ValueError(
                "oracle_mode must be 'aggregation' or 'attention'"
            )

        if (
            oracle_mode == "attention"
            and self.attention_mode not in {"masked", "unmasked"}
        ):
            raise ValueError(
                "Attention oracle requires an attention-based mode."
            )

        if use_gt_oracle:

            if k != P:
                raise ValueError(
                    "GT guidance experiments require all tokens: topk=None."
                )

            if gt_labels is None or gt_token_weights is None:
                raise ValueError(
                    "Provide gt_labels and gt_token_weights."
                )

            if gt_labels.shape != (N,):
                raise ValueError("gt_labels must have shape [N]")
            if gt_token_weights.shape != (N, P):
                raise ValueError("gt_token_weights must have shape [N, P]")

            if gt_labels.is_floating_point():
                raise TypeError("gt_labels must contain integer indices")

            labels = gt_labels.to(
                device=feats.device,
                dtype=torch.long,
            )

            weights = gt_token_weights.detach().to(
                device=feats.device,
                dtype=torch.float32,
            )

            if ((labels < -1) | (labels >= C)).any():
                raise ValueError(
                    f"gt_labels must be -1 or in [0, {C - 1}]"
                )

            if (
                not torch.isfinite(weights).all()
                or (weights < 0).any()
            ):
                raise ValueError(
                    "GT token weights must be finite and nonnegative"
                )

            mass = weights.sum(dim=1)
            valid = (labels >= 0) & (mass > 0)
            rows = torch.where(valid)[0]

            normalized_weights = (
                    weights[rows] / mass[rows, None]
                ).to(feats.dtype)

            if guidance_class == "correct":
                channel_labels = labels

            elif guidance_class == "incorrect":
                if wrong_labels is None:
                    raise ValueError("Provide wrong_labels")

                if wrong_labels.shape != (N,):
                    raise ValueError("wrong_labels must have shape [N]")

                if wrong_labels.is_floating_point():
                    raise TypeError("wrong_labels must contain integer indices")

                channel_labels = wrong_labels.to(
                    device=feats.device,
                    dtype=torch.long,
                )

                selected = channel_labels[rows]

                if ((selected < 0) | (selected >= C)).any():
                    raise ValueError("Wrong category index is out of range")

                if (selected == labels[rows]).any():
                    raise ValueError(
                        "Incorrect guidance must use a different category"
                    )

            else:
                raise ValueError(
                    "guidance_class must be 'correct' or 'incorrect'"
                )

            if oracle_mode == "aggregation" and rows.numel() > 0:
                gt_prototypes = torch.einsum(
                    "np,npd->nd",
                    normalized_weights,
                    feats[rows],
                )

                m_feats = m_feats.clone()

                m_feats[rows, channel_labels[rows], :] = gt_prototypes

                cca_weights = cca_weights.clone()
                cca_weights[rows, :, channel_labels[rows]] = normalized_weights

        if self.attention_mode == "cca_only":
            A = cca_weights

        elif self.attention_mode in {"masked", "unmasked"}:
            Q = self.q(feats)
            q_max = self.q(m_feats)

            A_logits = torch.matmul(
                Q, q_max.transpose(1, 2)
            ) / (Q.shape[-1] ** 0.5)

            if self.attention_mode == "masked":
                topk_mask = torch.zeros_like(c, dtype=torch.bool)
                topk_mask.scatter_(
                    dim=1,
                    index=topk_indices.permute(0, 2, 1),
                    value=True,
                )
                A_logits = A_logits.masked_fill(
                    ~topk_mask, float("-inf")
                )

            A = F.softmax(A_logits, dim=1)

        else:
            raise ValueError(
                f"Unknown attention_mode: {self.attention_mode}"
            )

        if (
            use_gt_oracle
            and oracle_mode == "attention"
            and rows.numel() > 0
        ):
            A = A.clone()
            A[rows, :, channel_labels[rows]] = (
                normalized_weights.to(A.dtype)
            )
        B = torch.matmul(A.transpose(1, 2).to(V.dtype), V)
        return A, B

BClassifier = CGIM

PseudoLabelGuidedIntraRegionModeling = CGIM
