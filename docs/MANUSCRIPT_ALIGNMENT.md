# Manuscript alignment

The manuscript supplied by the author names the method PM-OVD and the modules Visual-Conditioned Dynamic Prompting (VDP), Category-Guided Intra-Region Modeling (CGIM).

This change extracts and names the existing implementations. It preserves existing checkpoint keys and computation; it does not claim to repair all method/implementation differences.

| Item | Manuscript | Current supplied implementation |
| --- | --- | --- |
| Integration | VDP/CGIM refine regions before RoQI selection | Applied in the ResNet region-rescoring branch after decoder predictions; the existing text-query-selection branch remains unchanged |
| Tokens | All RoI tokens by default | Existing CGIM topk=50; RN50 has 50 tokens and RN50x4 has 82 tokens |
| RoI grid | Default 7 x 7 | RN50 7 x 7; RN50x4 9 x 9, matching supplied prompt tensor sizes |
| Anchors | Fixed clustered anchors during module pretraining | Detector freezes the complete backbone/modules. The VDP class retains the legacy prompt_key parameter key and now explicitly freezes it, including when used outside the detector. Existing detector outputs are unaffected because its backbone was already frozen |
| ViT | CLIPSelf backbone | Existing CLIPSelf detector branch; no ResNet VDP/CGIM insertion |
| Detector training | Frozen CLIP/VDP/CGIM | Existing frozen-backbone policy retained |

CGIM implements softmax-weighted Top-K category prototypes, a shared query mapping, and token-prototype attention. Ordinary inference uses continuous token/category scores and no GT oracle. Optional legacy ablation/oracle branches are retained for backwards compatibility.

Reported manuscript metrics are not recomputed by renaming modules or by single-image smoke tests. Moving modules ahead of query selection or changing token/grid defaults requires separate evaluation and is deliberately not represented as already validated.
