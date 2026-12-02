# Paper module map

| Figure label | Class | Implementation | Legacy checkpoint keys |
| --- | --- | --- | --- |
| VDP | VDP | models/paper_modules/vdp.py | visual_prompt.prompt, visual_prompt.prompt_key; attention-pool projections stay proj_1/proj_2/proj_3 |
| CGIM | CGIM | models/paper_modules/cgim.py | bclassifier.q.* |

VDP is called by AttentionPool2d in models/clip/model.py. CGIM is called by the ResNet inference branch in models/ov_dquo/ov_dquo.py. RN50 uses 1024-dimensional patch/text embeddings; RN50x4 projects 1280-dimensional patch embeddings to 640 dimensions with proj_3.

Existing descriptive imports, VisualPrompt and BClassifier remain compatible. Classes/files were renamed without changing registered parameter names or mathematical operations. ViT keeps its existing CLIPSelf detector branch; ResNet prompt modules are not silently inserted into ViT.

The mapping follows the user-provided framework figure. The supplied manuscript names the method PM-OVD: Visual-Conditioned Dynamic Prompting and Category-Guided Intra-Region Modeling for Open-Vocabulary Detection. See docs/MANUSCRIPT_ALIGNMENT.md for implementation differences.
