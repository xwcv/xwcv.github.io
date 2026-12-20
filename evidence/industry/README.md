# Industry Impact Evidence Archive

This is the source register for [Industry Impact](https://xwcv.github.io/industry.html). It is versioned in Git, rather than using a separate database. It records the provenance of evidence, not an assertion of commercial deployment. Full third-party HTML and source files are retained in the private offline bundle; this public directory contains only the register, brief evidence excerpts and the citation digest.

## 2026-12-07 snapshot

- [Source manifest (JSON)](manifest-2026-12-07.json): 30/31 original links captured; 3 supplemental sources; 21 pinned GitHub source files.
- [Evidence digest (PDF)](evidence-digest-2026-12-07.pdf): one citation card per case.
- Private bundle: `industry-evidence-2026-12-07.zip` · SHA-256: `1ee96e008e9b265a939c2867ed9c81bd11c33310c05cdba779fc4e8c54428c73`.
- AWS blog capture returned HTTP 403; its two official GitHub sample repositories are archived as alternative evidence. The optional PubMed capture was also unavailable; the publisher page was captured.

## Evidence by case

### 01. Moebius — CNAPS Studio

CNAPS Studio offers Moebius as a dedicated image-editing model for mask-based object removal in its creative workflow platform.

CNAPS Studio 将 Moebius 集成为创意工作流平台中的独立图像编辑模型，用于基于掩码的物体移除。

- [Product documentation](https://docs.cnaps.ai/moebius) · 2026-12-07T09:15:03+00:00 UTC · Saved
  - Brief source excerpt: “Moebius is a lightweight image inpainting model from HUST Vision Lab and VIVO AI Lab (ECCV 2026).”
- [Release notes](https://docs.cnaps.ai/release-note/v1-2-0) · 2026-12-07T09:15:03+00:00 UTC · Saved
- [Original project](https://hustvl.github.io/Moebius/) · 2026-12-07T09:15:03+00:00 UTC · Saved

### 02. EVA-02 — Jina AI

The released jina-clip-v2 multimodal embedding model uses EVA02-L14 as its visual encoder and is available through Jina AI’s embedding API.

Jina AI 发布的 jina-clip-v2 多模态嵌入模型采用 EVA02-L14 作为视觉编码器，并通过其 embedding API 提供服务。

- [Model card & API](https://huggingface.co/jinaai/jina-clip-v2) · 2026-12-07T09:15:03+00:00 UTC · Saved
  - Brief source excerpt: “the vision encoder EVA02-L14 (an efficient vision Transformer developed by BAAI).”
- [Original project](https://github.com/baaivision/EVA) · 2026-12-07T09:15:03+00:00 UTC · Saved · [Pinned source](https://github.com/baaivision/EVA/blob/5623d08bb08a8268c7bc18e1d9b8b4bd651fe4d9/README.md)

### 03. EVA — Salesforce Research

Salesforce’s released BLIP-2 implementation in LAVIS employs an EVA vision encoder, providing visual representations for its vision–language models.

Salesforce Research 发布的 LAVIS 中 BLIP-2 实现使用 EVA 视觉编码器，为视觉语言模型提供图像表征。

- [LAVIS BLIP-2 implementation](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2.py) · 2026-12-07T09:15:03+00:00 UTC · Saved · [Pinned source](https://github.com/salesforce/LAVIS/blob/05cb670f47296522e24e7727e366b4a997d28582/lavis/models/blip2_models/blip2.py)
  - Brief source excerpt: “create_eva_vit_g”
- [EVA encoder implementation](https://github.com/salesforce/LAVIS/blob/main/lavis/models/eva_vit.py) · 2026-12-07T09:15:06+00:00 UTC · Saved · [Pinned source](https://github.com/salesforce/LAVIS/blob/05cb670f47296522e24e7727e366b4a997d28582/lavis/models/eva_vit.py)

### 04. ByteTrack — Ultralytics · Roboflow

ByteTrack is supported as a tracking option in Ultralytics YOLO. Roboflow’s Supervision documentation also provides a workflow using ByteTrackTracker from the trackers package.

Ultralytics YOLO 将 ByteTrack 纳入内置跟踪算法；Roboflow 的 Supervision 文档也提供基于 trackers 软件包中 ByteTrackTracker 的工作流。

- [Ultralytics tracking docs](https://docs.ultralytics.com/modes/track) · 2026-12-07T09:15:06+00:00 UTC · Saved
- [Roboflow Supervision](https://supervision.roboflow.com/latest/how_to/track_objects/) · 2026-12-07T09:15:06+00:00 UTC · Saved
  - Brief source excerpt: “which provides ByteTrackTracker”
- [Original project](https://github.com/FoundationVision/ByteTrack) · 2026-12-07T09:15:06+00:00 UTC · Saved · [Pinned source](https://github.com/FoundationVision/ByteTrack/blob/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99/README.md)

### 05. ByteTrack · FairMOT — Amazon Web Services

AWS published a SageMaker reference workflow for training and deploying ByteTrack on custom data, building on its earlier FairMOT example. This is a developer reference solution, not a claim about AWS’s internal products.

AWS 发布了利用 SageMaker 训练和部署 ByteTrack 的参考工作流，并在此前发布过 FairMOT 的部署案例。这是面向开发者的参考方案，不代表 AWS 内部产品采用。

- [AWS technical article](https://aws.amazon.com/blogs/machine-learning/implement-a-multi-object-tracking-solution-on-a-custom-dataset-with-amazon-sagemaker/) · 2026-12-07T09:15:08+00:00 UTC · Not captured
- [AWS official ByteTrack sample repository (alternative evidence)](https://github.com/aws-samples/amazon-sagemaker-bytetrack-custom-dataset) · 2026-12-07T09:16:46+00:00 UTC · Saved · [Pinned source](https://github.com/aws-samples/amazon-sagemaker-bytetrack-custom-dataset/blob/5ff344cdcb53ee00d1d588a32a8caf7813efb6a4/README.md)
  - Brief source excerpt: “Train and Deploy ByteTrack model on custom dataset with Amazon SageMaker”
- [AWS official FairMOT sample repository (alternative evidence)](https://github.com/aws-samples/amazon-sagemaker-multiple-object-tracking) · 2026-12-07T09:16:46+00:00 UTC · Saved · [Pinned source](https://github.com/aws-samples/amazon-sagemaker-multiple-object-tracking/blob/307468e789d8ac404059c9d759767edc2a65faad/README.md)
  - Brief source excerpt: “FairMOT”

### 06. FairMOT · ByteTrack — Baidu PaddlePaddle

PaddleDetection includes FairMOT and ByteTrack in its PP-Tracking toolkit, with model configurations and deployment documentation for multi-object tracking.

百度飞桨 PaddleDetection 的 PP-Tracking 工具链纳入 FairMOT 和 ByteTrack，并提供多目标跟踪模型配置与部署文档。

- [PP-Tracking documentation](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/configs/mot/README.md) · 2026-12-07T09:15:09+00:00 UTC · Saved · [Pinned source](https://github.com/PaddlePaddle/PaddleDetection/blob/b25522a0f4bde8c80603f3ba5e3472059972e3b5/configs/mot/README.md)
  - Brief source excerpt: “FairMOT”
- [Deployment documentation](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/deploy/python/README.md) · 2026-12-07T09:15:10+00:00 UTC · Saved · [Pinned source](https://github.com/PaddlePaddle/PaddleDetection/blob/b25522a0f4bde8c80603f3ba5e3472059972e3b5/deploy/python/README.md)

### 07. YOLO-World — Ultralytics · Replicate

YOLO-World is officially integrated into Ultralytics YOLO, with pretrained weights migrated directly from the original project and full software support for open-vocabulary object detection. Community-hosted YOLO-World models are also available through Replicate’s inference API.

YOLO-World 已正式集成到 Ultralytics YOLO 软件中，其预训练权重直接移植自原项目，并提供开放词汇目标检测的完整软件支持。Replicate 亦托管社区发布的 YOLO-World 模型，提供推理 API。

- [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world) · 2026-12-07T09:15:13+00:00 UTC · Saved
  - Brief source excerpt: “YOLO-World Model”
- [Community API model](https://replicate.com/zsxkib/yolo-world) · 2026-12-07T09:15:13+00:00 UTC · Saved
- [Original project](https://github.com/AILab-CVC/YOLO-World) · 2026-12-07T09:15:13+00:00 UTC · Saved · [Pinned source](https://github.com/AILab-CVC/YOLO-World/blob/4f70adbaacf5685bd9ec5bea85f1f91057f6fc0b/README.md)

### 08. 4D Gaussian Splatting — Backblaze Labs

Backblaze’s open-source volumetric-capture reference pipeline uses HUSTVL’s 4DGaussians implementation as its CUDA reconstruction engine, connecting capture, training, and artifacts with B2 object storage. It is a reference sample rather than a verified production deployment.

Backblaze Labs 的开源体积视频采集参考流程采用 HUSTVL 的 4DGaussians 实现作为 CUDA 动态重建引擎，并将采集、训练和产物与 B2 对象存储集成。目前属于参考实现，而非已证实的生产部署。

- [Official Backblaze project](https://www.backblaze.com/labs/projects/4d-gaussian-splatting-volumetric-capture/) · 2026-12-07T09:15:16+00:00 UTC · Saved
  - Brief source excerpt: “Local, keyless CUDA engine for the 4D training tail”
- [Reference code](https://github.com/backblaze-b2-samples/4d-gaussian-splatting-volumetric-capture) · 2026-12-07T09:15:17+00:00 UTC · Saved · [Pinned source](https://github.com/backblaze-b2-samples/4d-gaussian-splatting-volumetric-capture/blob/91ec9ad444ffb9322f424509f1e0c56e61f62c5d/README.md)
- [Original project](https://github.com/hustvl/4DGaussians) · 2026-12-07T09:15:18+00:00 UTC · Saved · [Pinned source](https://github.com/hustvl/4DGaussians/blob/843d5ac636c37e4b611242287754f3d4ed150144/README.md)

### 09. EVA · EVA-02 — Hugging Face timm · OpenCLIP

EVA-family image encoders and pretrained model configurations are supported in timm and OpenCLIP, making the architectures accessible across the open-source model ecosystem.

timm 与 OpenCLIP 支持 EVA 系列视觉编码器及预训练模型配置，使该系列架构能够在开源模型生态中被复用。

- [timm EVA models](https://huggingface.co/docs/timm/en/models/eva) · 2026-12-07T09:15:19+00:00 UTC · Saved
  - Brief source excerpt: “EVA and EVA-02 Vision Transformers”
- [OpenCLIP model configuration](https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/model_configs/EVA02-E-14-plus.json) · 2026-12-07T09:15:19+00:00 UTC · Saved · [Pinned source](https://github.com/mlfoundations/open_clip/blob/43dd80c461b73130df4dedad7f53724e7a0baff5/src/open_clip/model_configs/EVA02-E-14-plus.json)

### 10. CCNet · Mask Scoring R-CNN — OpenMMLab

OpenMMLab’s MMSegmentation and MMDetection libraries include implementations of CCNet and Mask Scoring R-CNN, respectively, as reusable vision components.

OpenMMLab 的 MMSegmentation 和 MMDetection 工具库分别集成 CCNet 和 Mask Scoring R-CNN，提供可复用的视觉算法组件。

- [MMSegmentation CCNet](https://github.com/open-mmlab/mmsegmentation/tree/main/configs/ccnet) · 2026-12-07T09:15:19+00:00 UTC · Saved · [Pinned source](https://github.com/open-mmlab/mmsegmentation/blob/b040e147adfa027bbc071b624bedf0ae84dfc922/configs/ccnet/README.md)
- [MMDetection Mask Scoring R-CNN](https://github.com/open-mmlab/mmdetection/tree/main/configs/ms_rcnn) · 2026-12-07T09:15:19+00:00 UTC · Saved · [Pinned source](https://github.com/open-mmlab/mmdetection/blob/cfd5d3a985b0249de009b67d04f37263e11cdf3d/configs/ms_rcnn/README.md)
  - Brief source excerpt: “Mask Scoring R-CNN”

### 11. GenDSA-V2 — Clinical research partners · Neusoft Medical Systems

GenDSA-V2 was evaluated in a randomized controlled trial involving 1,068 patients for intraoperative radiation-dose reduction in digital subtraction angiography. The publication includes clinical and medical-device industry collaborators; clinical validation is distinguished from regulatory approval or routine commercial deployment.

GenDSA-V2 在一项纳入 1,068 名患者的随机对照试验中得到验证，研究目标是降低数字减影血管造影术中的辐射剂量。论文包含临床与医疗设备企业合作者；临床验证不等同于监管审批或常规商业部署。

- [Clinical trial publication](https://doi.org/10.1038/s41591-025-04042-6) · 2026-12-07T09:15:23+00:00 UTC · Saved
  - Brief source excerpt: “A total of 1,068 patients (533 in intervention arm and 535 in control arm)”
- [Original project](https://github.com/ZrH42/GenDSA-V2) · 2026-12-07T09:15:24+00:00 UTC · Saved · [Pinned source](https://github.com/ZrH42/GenDSA-V2/blob/63209ac6e5c296d9c268aed0685fa06d3be67ca1/README.md)
- [PubMed indexed clinical trial abstract (supplementary)](https://pubmed.ncbi.nlm.nih.gov/41482562/) · 2026-12-07T09:16:46+00:00 UTC · Not captured
- [Wuhan University clinical research report (supplementary)](https://en.whu.edu.cn/info/4661/56841.htm) · 2026-12-07T09:16:46+00:00 UTC · Saved

### 12. ReCogDrive · UniDriveVLA — Xiaomi EV

Joint research on vision–language–action models for autonomous driving, with publicly released code and research checkpoints in Xiaomi Research’s repositories. Public evidence establishes research collaboration, not deployment in a production vehicle.

与小米汽车开展自动驾驶视觉语言动作模型联合研究，小米研究 GitHub 仓库公开了相关代码和研究权重。公开证据证明联合研发，不代表已在量产车辆部署。

- [ReCogDrive](https://github.com/xiaomi-research/recogdrive) · 2026-12-07T09:15:26+00:00 UTC · Saved · [Pinned source](https://github.com/xiaomi-research/recogdrive/blob/cdf669afb02f0e04dd9c089f4ef5cf4c8d572842/README.md)
  - Brief source excerpt: “Xiaomi EV”
- [UniDriveVLA](https://github.com/xiaomi-research/UniDriveVLA) · 2026-12-07T09:15:26+00:00 UTC · Saved · [Pinned source](https://github.com/xiaomi-research/UniDriveVLA/blob/9ab5308c8146cd1124d11cbc315144852b56b5bb/README.md)

### 13. VAD · VADv2 · Senna — Horizon Robotics

Research with Horizon Robotics on vectorized end-to-end driving representations, probabilistic planning, and vision–language-model-assisted driving planning.

与地平线联合开展矢量化端到端驾驶表征、概率规划以及视觉语言模型辅助驾驶规划研究。

- [VAD & VADv2](https://github.com/hustvl/VAD) · 2026-12-07T09:15:26+00:00 UTC · Saved · [Pinned source](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/README.md)
  - Brief source excerpt: “Horizon Robotics”
- [Senna](https://github.com/hustvl/Senna) · 2026-12-07T09:15:26+00:00 UTC · Saved · [Pinned source](https://github.com/hustvl/Senna/blob/31a3a2336e9494c254b612665fe55e95f67e9cae/README.md)

### 14. VTP — MiniMax

Joint research on scalable visual tokenizer pretraining for generation, with code and pretrained weights released through MiniMax’s official GitHub repository.

与 MiniMax 联合研究面向生成的可扩展视觉 tokenizer 预训练，并通过 MiniMax 官方 GitHub 仓库公开代码和预训练权重。

- [MiniMax VTP repository](https://github.com/MiniMax-AI/VTP) · 2026-12-07T09:15:35+00:00 UTC · Saved · [Pinned source](https://github.com/MiniMax-AI/VTP/blob/5ce1eb67010fff3c1eed483352483be6a1838556/README.md)
  - Brief source excerpt: “MiniMax”

### 15. Moebius — vivo AI Lab

Joint research on compact, efficient image inpainting with vivo AI Lab. The research release targets reduced model size and computation; it does not establish that Moebius ships in a specific phone.

与 vivo AI Lab 联合研究轻量高效的图像修复模型，重点降低模型规模与计算开销；研究发布本身不能证明 Moebius 已搭载于某款手机。

- [Original project](https://hustvl.github.io/Moebius/) · 2026-12-07T09:15:03+00:00 UTC · Saved
  - Brief source excerpt: “VIVO AI Lab”
- [Code](https://github.com/hustvl/Moebius) · 2026-12-07T09:15:38+00:00 UTC · Saved · [Pinned source](https://github.com/hustvl/Moebius/blob/fc207b7a9b0c2836b7365b02a739aa91088f0f7f/README.md)


## 2026-12-07 — supplemental batch 02

- [Source manifest (JSON)](manifest-2026-12-07-update-02.json): 7/7 original links captured; 0 supplemental sources; 3 pinned GitHub source files.
- [Evidence digest (PDF)](evidence-digest-2026-12-07-update-02.pdf): one citation card per case.
- Private bundle: `industry-evidence-2026-12-07-update-02.zip` · SHA-256: `b40feee22ed6c61a76963b20fbe674fc37bcf4a9d0c5b1dd7d61c65098de9f38`.

### New cases

### 16. ByteTrack — SAS

SAS Event Stream Processing added ByteTrack as an Object Tracker method in its May 2025 LTS release. Its product manual documents the implementation and recommends it over the IoU method in most cases.

SAS Event Stream Processing 于 2025 年 5 月长期支持版本将 ByteTrack 纳入 Object Tracker 模块。官方产品手册明确说明其实现，并推荐在大多数情形下使用 ByteTrack 而非 IoU 方法。

- [Official product manual (pp. 122–125)](https://documentation.sas.com/api/collections/espcdc/v_077/docsets/espcreatewindows/content/espcreatewindows.pdf?locale=ol#page=128) · 2026-12-07T09:38:53+00:00 UTC · Saved
  - Brief source excerpt: “The Object Tracker window’s ByteTrack method is an implementation of the ByteTrack algorithm”
- [LTS release notes (May 2025)](https://documentation.sas.com/api/collections/espcdc/v_055/docsets/espwn/content/espwn.pdf?locale=da#page=19) · 2026-12-07T09:38:53+00:00 UTC · Saved

### 17. EVA-02 — Zhipu AI · Tsinghua University

The publicly released CogVLM-17B uses a pretrained EVA2-CLIP-E visual encoder, as documented in the original paper. This establishes adoption in the released research model, not in later commercial models.

智谱 AI 与清华大学公开发布的 CogVLM-17B 使用预训练 EVA2-CLIP-E 视觉编码器，原论文明确记载。证据支持该公开研究模型的采用，不代表后续商业模型同样使用。

- [CogVLM paper (Sec. 2.1)](https://keg.cs.tsinghua.edu.cn/persons/jietang/publications/NeurIPS24-Wang-et-al-CogVLM.pdf#page=4) · 2026-12-07T09:38:53+00:00 UTC · Saved
  - Brief source excerpt: “We utilize pretrained EVA2-CLIP-E”
- [Official model repository](https://github.com/zai-org/CogVLM/blob/main/README.md) · 2026-12-07T09:38:53+00:00 UTC · Saved · [Pinned source](https://github.com/zai-org/CogVLM/blob/f7283b2c8d26cd7f932d9a5f7f5f9307f568195d/README.md)

### 18. EVA-02 — NVIDIA Research

NVIDIA Research’s Eagle multimodal model includes an EVA-02 detection-pretrained vision tower. The official implementation provides instructions for obtaining its checkpoint; this is evidence of integration in the released Eagle research model.

NVIDIA Research 的 Eagle 多模态模型引入基于检测任务预训练的 EVA-02 视觉分支，官方实现提供对应权重获取说明。这是 Eagle 开放研究模型中的实际集成。

- [Eagle official implementation](https://github.com/NVlabs/EAGLE/blob/main/Eagle/README.md) · 2026-12-07T09:38:53+00:00 UTC · Saved · [Pinned source](https://github.com/NVlabs/EAGLE/blob/06edcff802dbdd167d196c7a1c5b44929e07d951/Eagle/README.md)
  - Brief source excerpt: “Please provide the pretrained model weights for EVA-02 vision tower pretrained on detection task.”

### 19. Vision Mamba — AMD ROCm

AMD published a Vision Mamba reference implementation guide running the HUSTVL Vim code with HIP on AMD Instinct MI210 GPUs, documenting training, inference and performance evaluation under ROCm. It is a hardware-porting and evaluation case, not a claim of production deployment.

AMD 发布了基于 ROCm 的 Vision Mamba 参考实施指南，将 HUSTVL Vim 代码通过 HIP 运行于 AMD Instinct MI210 GPU，并记录训练、推理和性能评估。这是硬件适配与评测案例，而非量产部署声明。

- [AMD official ROCm engineering article](https://rocm.blogs.amd.com/artificial-intelligence/vision-mamba/README.html) · 2026-12-07T09:38:53+00:00 UTC · Saved
  - Brief source excerpt: “Vision Mamba on AMD GPU with ROCm”
- [Original project](https://github.com/hustvl/Vim) · 2026-12-07T09:38:57+00:00 UTC · Saved · [Pinned source](https://github.com/hustvl/Vim/blob/dd0358ad1e42701f22afbefa0717cc8825cf9f45/README.md)

## 2026-12-07 — supplemental batch 03

- [Citation manifest (JSON)](manifest-2026-12-07-update-03.json)
- [Evidence digest (PDF)](evidence-digest-2026-12-07-update-03.pdf)
- Private bundle: `industry-evidence-2026-12-07-update-03.zip` · SHA-256: `a069e9ac443b1cf9f4fc027f086c63a3fddb6a85807d71e2658a0f83f7a77edf`.

### 20. CCNet — Google DeepMind · AlphaFold 2

AlphaFold 2 adopts axial attention and explicitly credits CCNet (ref. 31) for this attention mechanism in its 2021 Nature paper, demonstrating the cross-disciplinary impact of criss-cross attention.

AlphaFold 2 采用轴向注意力，并在 2021 年 Nature 原论文的方法描述中明确引用 CCNet（参考文献 31）作为该注意力机制的来源，体现了十字交叉注意力的跨领域影响。

- [Nature 2021 original paper, reference 31](https://doi.org/10.1038/s41586-021-03819-2)
- [CCNet original paper](https://arxiv.org/abs/1811.11721)


## 2026-12-07 — supplemental batch 04

- [Source manifest (JSON)](manifest-2026-12-07-update-04.json): 2/3 original links captured; 0 supplemental sources; 1 pinned GitHub source files.
- [Evidence digest (PDF)](evidence-digest-2026-12-07-update-04.pdf): one citation card per case.
- Private bundle: `industry-evidence-2026-12-07-update-04.zip` · SHA-256: `0737d9de6ae1cb9d7495ebf29a7b82c2728c8877839c326a51a8a6744f151185`.

### New case

### 21. ViTMatte — Foundry · Nuke

Foundry has integrated ViTMatte into its official Cattery model library for Nuke 16, releasing ViTMatte-B and ViTMatte-S in Nuke’s native .cat format. The models support high-quality alpha matting for professional visual-effects workflows, including hair, fur and motion blur.

Foundry 将 ViTMatte 纳入专业影视特效合成软件 Nuke 16 的官方 Cattery 模型库，发布原生 .cat 格式的 ViTMatte-B 和 ViTMatte-S，用于高质量 Alpha 抠图，支持头发、毛发和运动模糊等复杂细节的处理。

- [Foundry Cattery model page](https://community.foundry.com/cattery/38821/vitmatte) · 2026-12-07T10:32:56+00:00 UTC · Not captured
- [Foundry AI solutions](https://colorway.foundry.com/ai-solutions) · 2026-12-07T10:32:56+00:00 UTC · Saved
  - Brief source excerpt: “ViTMatte extracts high-quality alphas from camera images”
- [Original project](https://github.com/hustvl/ViTMatte) · 2026-12-07T10:32:56+00:00 UTC · Saved · [Pinned source](https://github.com/hustvl/ViTMatte/blob/8cd7ef068380977c3962c4cb733cb1fe7f2241a5/README.md)
  - Brief source excerpt: “Boosting Image Matting with Pretrained Plain Vision Transformers”

The Cattery page is client-rendered: the original response shell was retained but is not treated as the model-listing evidence. Foundry’s official AI Solutions page explicitly lists ViTMatte. The indexed Cattery entry names both Cat models, Nuke 16.0 compatibility, and the HUSTVL source.



## 2026-12-07 — supplemental batch 05

- [Source manifest (JSON)](manifest-2026-12-07-update-05.json): 3/4 original links captured; 0 supplemental sources; 2 pinned GitHub source files.
- [Evidence digest (PDF)](evidence-digest-2026-12-07-update-05.pdf): one citation card per case.
- Private bundle: `industry-evidence-2026-12-07-update-05.zip` · SHA-256: `50ade1a52760c78f0117edb66a05846e2a8e92c721640fcfc7b8fcf954fe8867`.

### New case

### 22. ByteTrack — Google Cloud · Vertex AI

Google Cloud officially lists ByteTrack Video Object Tracking in Vertex AI Model Garden, with a model card and a Colab entry for batch video predictions.

Google Cloud 将 ByteTrack Video Object Tracking 正式收录于 Vertex AI Model Garden 官方模型目录，并提供模型卡片和 Colab 入口，支持视频批量预测。

- [Google Cloud official model catalog](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-garden/available-models?hl=zh-cn) · 2026-12-07T11:27:34+00:00 UTC · Not captured
  - Brief source excerpt: “ByteTrack Video Object Tracking”

### 23. MapTR · MapTRv2 · DiffusionDrive · VAD · Senna — Huawei Ascend · Driving SDK

Huawei Ascend’s official Driving SDK supports five of our driving models. MapTR, MapTRv2 and DiffusionDrive are release-tested and actively maintained; VAD and Senna remain available as development-validated reference models.

华为昇腾 Driving SDK 官方支持团队五项驾驶模型：MapTR、MapTRv2 和 DiffusionDrive 已通过版本测试发布且持续维护；VAD 和 Senna 已通过开发自验，作为参考模型保留。

- [Official supported models](https://github.com/Ascend/DrivingSDK/blob/master/docs/zh/models/support_list.md) · 2026-12-07T11:27:34+00:00 UTC · Saved · [Pinned source](https://github.com/Ascend/DrivingSDK/blob/27375a9c561578d6aee7270edfac6ae7955942f5/docs/zh/models/support_list.md)
  - Brief source excerpt: “MapTRv2”
- [SDK model examples](https://github.com/Ascend/DrivingSDK/tree/master/model_examples) · 2026-12-07T11:27:34+00:00 UTC · Saved · [Pinned source](https://github.com/Ascend/DrivingSDK/blob/27375a9c561578d6aee7270edfac6ae7955942f5/model_examples/README.md)
- [MapTRv2 official training example](https://github.com/Ascend/DrivingSDK/blob/master/model_examples/MapTRv2/README.md) · 2026-12-07T11:27:34+00:00 UTC · Saved · [Pinned source](https://github.com/Ascend/DrivingSDK/blob/27375a9c561578d6aee7270edfac6ae7955942f5/model_examples/MapTRv2/README.md)
  - Brief source excerpt: “MapTRv2 for PyTorch”

Google Cloud catalog was verified using indexed official documentation, but the direct HTTP capture failed (403). The original HTML and commit-pinned sources are archived for Huawei Ascend; the MapTRv2 example explicitly credits the HUSTVL implementation.



## 2026-12-07 — supplemental batch 06

- [Source manifest (JSON)](manifest-2026-12-07-update-06.json): 8/8 original links captured; 0 supplemental sources; 5 pinned GitHub source files.
- [Evidence digest (PDF)](evidence-digest-2026-12-07-update-06.pdf): one citation card per case.
- Private bundle: `industry-evidence-2026-12-07-update-06.zip` · SHA-256: `c553fdcb212156e8dff146817218089f25ca9a50c04395cd57834c7376d2db12`.

### New case

### 24. EVA-02 — Microsoft Research · Tongji University

Microsoft Research and Tongji University build LLM2CLIP on EVA-02 visual encoders and release EVA02 model weights. LLM2CLIP received an Outstanding Paper Award at AAAI 2026.

微软研究院与同济大学基于 EVA-02 视觉编码器构建 LLM2CLIP，并公开发布相应模型权重。LLM2CLIP 获 AAAI 2026 杰出论文奖。

- [Microsoft model card](https://huggingface.co/microsoft/LLM2CLIP-EVA02-L-14-336) · 2026-12-07T11:32:58+00:00 UTC · Saved
  - Brief source excerpt: “LLM2CLIP-EVA02-L-14-336”
- [Microsoft Research project](https://www.microsoft.com/en-us/research/project/llm2clip/) · 2026-12-07T11:32:58+00:00 UTC · Saved
  - Brief source excerpt: “EVA02”
- [AAAI 2026 award list](https://aaai.org/about-aaai/aaai-awards/aaai-conference-paper-awards-and-recognition/) · 2026-12-07T11:32:58+00:00 UTC · Saved
  - Brief source excerpt: “AAAI-26 Outstanding Paper Awards”

### 25. VAD — Autoware Foundation

Autoware Universe includes a released VAD package as a trajectory generator in its end-to-end planning architecture. Its official documentation lists the VAD integration in version 0.53.1, with a CARLA-trained model; it is not enabled by default.

Autoware Universe 已公开发布 VAD 模型软件包，将其纳入端到端规划架构作为轨迹生成器。官方文档确认 0.53.1 版集成基于 CARLA 训练的 VAD 模型，默认启动配置尚未启用。

- [Autoware architecture](https://github.com/autowarefoundation/autoware-documentation/blob/main/docs/design/autoware-architecture-v2/roadmap/detailed-architectural-interface.md) · 2026-12-07T11:32:58+00:00 UTC · Saved · [Pinned source](https://github.com/autowarefoundation/autoware-documentation/blob/5004c6fb5b98ade8681aeb79970224775277b89a/docs/design/autoware-architecture-v2/roadmap/detailed-architectural-interface.md)
  - Brief source excerpt: “autoware_tensorrt_vad”
- [Official simulator support](https://github.com/autowarefoundation/autoware-documentation/blob/main/docs/home/roadmap/timelines/carla-simulator-support.md) · 2026-12-07T11:32:58+00:00 UTC · Saved · [Pinned source](https://github.com/autowarefoundation/autoware-documentation/blob/5004c6fb5b98ade8681aeb79970224775277b89a/docs/home/roadmap/timelines/carla-simulator-support.md)
  - Brief source excerpt: “autoware_tensorrt_vad”
- [Development roadmap](https://github.com/autowarefoundation/autoware-documentation/blob/main/docs/design/autoware-architecture-v2/roadmap/development-roadmap.md) · 2026-12-07T11:32:58+00:00 UTC · Saved · [Pinned source](https://github.com/autowarefoundation/autoware-documentation/blob/5004c6fb5b98ade8681aeb79970224775277b89a/docs/design/autoware-architecture-v2/roadmap/development-roadmap.md)

### 26. ByteTrack — OpenMMLab · MMTracking / MMDetection

OpenMMLab incorporates ByteTrack in MMTracking and MMDetection, with official algorithm implementations, model-zoo entries and pretrained checkpoints.

OpenMMLab 的 MMTracking 与 MMDetection 集成 ByteTrack，提供官方算法实现、模型库条目和预训练权重。

- [MMTracking model documentation](https://github.com/open-mmlab/mmtracking/blob/master/configs/mot/bytetrack/README.md) · 2026-12-07T11:33:03+00:00 UTC · Saved · [Pinned source](https://github.com/open-mmlab/mmtracking/blob/e79491ec8f0b8c86fda947fbaaa824c66ab2a991/configs/mot/bytetrack/README.md)
  - Brief source excerpt: “ByteTrack”
- [MMDetection model documentation](https://github.com/open-mmlab/mmdetection/blob/main/configs/bytetrack/README.md) · 2026-12-07T11:33:04+00:00 UTC · Saved · [Pinned source](https://github.com/open-mmlab/mmdetection/blob/cfd5d3a985b0249de009b67d04f37263e11cdf3d/configs/bytetrack/README.md)
  - Brief source excerpt: “ByteTrack”

Microsoft and Autoware claims are based on first-party model and architecture documentation; OpenMMLab is an open-source engineering ecosystem, not a claim of production deployment.



## 2026-12-07 — supplemental batch 07

- [Source manifest (JSON)](manifest-2026-12-07-update-07.json): 2/3 original links captured; 0 supplemental sources; 0 pinned GitHub source files.
- [Evidence digest (PDF)](evidence-digest-2026-12-07-update-07.pdf): one citation card per case.
- Private bundle: `industry-evidence-2026-12-07-update-07.zip` · SHA-256: `8ca6db6138f99fb0d8ea1d7dfdb6dca63193c2846970dd1332562bc6827d6b47`.

### New case

### 23. (supplement) MapTR · MapTRv2 · DiffusionDrive · VAD · Senna — Huawei Ascend · Driving SDK

Huawei Ascend’s official Driving SDK supports five of our driving models. MapTR, MapTRv2 and DiffusionDrive are release-tested and actively maintained; VAD and Senna remain available as development-validated reference models. Huawei’s official model documentation records Ascend 950 support for MapTRv2 and DiffusionDrive, including an eight-card MapTRv2 training benchmark on Atlas 950 SuperPoD.

华为昇腾 Driving SDK 官方支持团队五项驾驶模型：MapTR、MapTRv2 和 DiffusionDrive 已通过版本测试发布且持续维护；VAD 和 Senna 已通过开发自验，作为参考模型保留。 华为官方适配文档进一步确认 MapTRv2 和 DiffusionDrive 已支持 Ascend 950 系列产品，并公布 MapTRv2 在 Atlas 950 SuperPoD 上的八卡训练测试结果。

- [MapTRv2 — Ascend 950 support](https://gitcode.com/Ascend/DrivingSDK/blob/master/model_examples/MapTRv2/README.md) · 2026-12-07T11:36:52+00:00 UTC · Saved
  - Brief source excerpt: “2026.5.29: 模型支持Ascend950系列产品”
- [DiffusionDrive — Ascend 950 support](https://gitcode.com/Ascend/DrivingSDK/blob/branch_v26.1.0/model_examples/DiffusionDrive/README.md) · 2026-12-07T11:36:52+00:00 UTC · Saved
  - Brief source excerpt: “2026.06.10: 模型支持torch2.7.1和Ascend950系列产品”
- [Official GitHub activity](https://github.com/Ascend/DrivingSDK/activity) · 2026-12-07T11:36:52+00:00 UTC · Not captured

The two first-party Ascend AtomGit documents explicitly record Ascend 950 model support. The GitHub activity page is client-rendered and excluded from the verified capture count. This supplements the existing Huawei case, not a new case.



## 2026-12-07 — supplemental batch 08

- [Source manifest (JSON)](manifest-2026-12-07-update-08.json): 5/6 original links captured; 0 supplemental sources; 5 pinned GitHub source files.
- [Evidence digest (PDF)](evidence-digest-2026-12-07-update-08.pdf): one citation card per case.
- Private bundle: `industry-evidence-2026-12-07-update-08.zip` · SHA-256: `19c3d30aa99382e02ea91a74b47d4f58174616067c9e3b2c39e365b576c949f5`.

### New case

### 27. Turbo-VAED — Sand.ai · SII-GAIR

The open-source daVinci-MagiHuman audio-video generation model integrates Turbo-VAED as a video decoder. Its released inference pipeline calls the Turbo-VAED decoder, and the 1080p example enables it by default. The project explicitly acknowledges Turbo-VAED.

Sand.ai 与 SII-GAIR 联合发布的开源音视频生成模型 daVinci-MagiHuman 集成 Turbo-VAED 作为视频解码器。公开推理代码直接调用该解码器，1080p 示例配置默认启用，并在项目中明确致谢 Turbo-VAED。

- [Official project and acknowledgements](https://github.com/GAIR-NLP/daVinci-MagiHuman) · 2026-12-07T14:33:48+00:00 UTC · Saved · [Pinned source](https://github.com/GAIR-NLP/daVinci-MagiHuman/blob/209209b7086eba2020c5439265221495a8357322/README.md)
  - Brief source excerpt: “Turbo-VAED”
- [Released inference pipeline](https://github.com/SandAI-org/daVinci-MagiHuman/blob/main/inference/pipeline/video_generate.py) · 2026-12-07T14:33:48+00:00 UTC · Saved · [Pinned source](https://github.com/SandAI-org/daVinci-MagiHuman/blob/9eb51e31838c04dc4a5beb6ee17d7c00888ecacc/inference/pipeline/video_generate.py)
  - Brief source excerpt: “self.turbo_vae.decode”
- [1080p example configuration](https://github.com/GAIR-NLP/daVinci-MagiHuman/blob/main/example/sr_1080p/config.json) · 2026-12-07T14:33:48+00:00 UTC · Saved · [Pinned source](https://github.com/GAIR-NLP/daVinci-MagiHuman/blob/209209b7086eba2020c5439265221495a8357322/example/sr_1080p/config.json)
  - Brief source excerpt: “"use_turbo_vae": true”
- [ModelScope model page](https://www.modelscope.cn/models/GAIR/daVinci-MagiHuman) · 2026-12-07T14:33:48+00:00 UTC · Not captured

### 28. MapTRv2 — HYGON · HCU

HYGON's training cookbook lists MapTRv2 as validated on BW1000 and BW1100 HCU platforms. The BW1100 guide documents stable BF16 operation and a recommended eight-card training configuration.

海光 HCU 训练适配文档将 MapTRv2 列为 BW1000 与 BW1100 平台均已验证的模型，BW1100 指南记录了 BF16 稳定运行及推荐的八卡训练配置。

- [HYGON official validated model list](https://github.com/HYGON-AI/train-cookbook-das/blob/main/README.md) · 2026-12-07T14:33:48+00:00 UTC · Saved · [Pinned source](https://github.com/HYGON-AI/train-cookbook-das/blob/a32c884e070a5855821a9528743d8771ab7eda25/README.md)
  - Brief source excerpt: “Maptrv2”
- [BW1100 MapTRv2 adaptation guide](https://github.com/HYGON-AI/train-cookbook-das/blob/main/docs/model-framework/mmcv/BW1100/Maptrv2.md) · 2026-12-07T14:33:48+00:00 UTC · Saved · [Pinned source](https://github.com/HYGON-AI/train-cookbook-das/blob/a32c884e070a5855821a9528743d8771ab7eda25/docs/model-framework/mmcv/BW1100/Maptrv2.md)
  - Brief source excerpt: “MapTRv2 原生支持 BF16，在 HCU 上运行稳定”

Turbo-VAED integration is grounded in the released code and configuration; HYGON documents hardware validation. Neither establishes commercial production deployment.



## 2026-12-08 — supplemental batch 09

- [Source manifest (JSON)](manifest-2026-12-08-update-09.json): 3/5 original links captured; 2 supplemental sources; 3 pinned GitHub source files.
- [Evidence digest (PDF)](evidence-digest-2026-12-08-update-09.pdf): one citation card per case.
- Private bundle: `industry-evidence-2026-12-08-update-09.zip` · SHA-256: `09a5453bdcc99e04d76d97b8709f4f5c51353beea5b3faea4c67f19742a8f701`.

### New case

### Existing case (supplement). ByteTrack — Ultralytics · Roboflow

ByteTrack is supported as a tracking option in Ultralytics YOLO. Roboflow’s Supervision documentation also provides a workflow using ByteTrackTracker from the trackers package.

Ultralytics YOLO 将 ByteTrack 纳入内置跟踪算法；Roboflow 的 Supervision 文档也提供基于 trackers 软件包中 ByteTrackTracker 的工作流。

- [Official ByteTrack configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/bytetrack.yaml) · 2026-12-08T01:06:42+00:00 UTC · Saved · [Pinned source](https://github.com/ultralytics/ultralytics/blob/0947604bbdcb00f3fa58fa37db8d78de94059d4d/ultralytics/cfg/trackers/bytetrack.yaml)
  - Brief source excerpt: “tracker_type: bytetrack”
- [Official tracking documentation source](https://github.com/ultralytics/ultralytics/blob/main/docs/en/modes/track.md) · 2026-12-08T01:06:42+00:00 UTC · Saved · [Pinned source](https://github.com/ultralytics/ultralytics/blob/0947604bbdcb00f3fa58fa37db8d78de94059d4d/docs/en/modes/track.md)
  - Brief source excerpt: “TrackTrack”
- [Negative evidence: DeepStream discussion](https://github.com/orgs/ultralytics/discussions/17651) · 2026-12-08T01:06:42+00:00 UTC · Saved
  - Brief source excerpt: “currently, there is no implementation of ByteTrack with DeepStream in our repository”

### 29. 4D Gaussian Splatting — Alibaba DAMO Academy · ModelScope

The DAMO Academy XR Lab publishes the original HUSTVL 4D Gaussian Splatting model on ModelScope, with training, rendering and evaluation documentation and an integrated GPU inference pipeline for the pretrained model.

阿里达摩院 XR 实验室在魔搭 ModelScope 发布 HUSTVL 原始 4D Gaussian Splatting 模型，提供训练、渲染与评估文档，并为预训练模型提供集成的 GPU 推理接口。

- [ModelScope model card](https://modelscope.cn/models/Damo_XR_Lab/4DGaussian_Splatting_for_Real-Time_Dynamic_Scene_Rendering) · 2026-12-08T01:06:42+00:00 UTC · Not captured
- [ModelScope international model card](https://www.modelscope.ai/models/Damo_XR_Lab/4DGaussian_Splatting_for_Real-Time_Dynamic_Scene_Rendering) · 2026-12-08T01:06:42+00:00 UTC · Not captured
- [Original research project](https://github.com/hustvl/4DGaussians) · 2026-12-08T01:06:42+00:00 UTC · Saved · [Pinned source](https://github.com/hustvl/4DGaussians/blob/843d5ac636c37e4b611242287754f3d4ed150144/README.md)
  - Brief source excerpt: “4D Gaussian Splatting for Real-Time Dynamic Scene Rendering”
- [Official ModelScope model repository README](https://www.modelscope.ai/api/v1/models/Damo_XR_Lab/4DGaussian_Splatting_for_Real-Time_Dynamic_Scene_Rendering/repo?Revision=master&FilePath=README.md) · 2026-12-08T01:07:28+00:00 UTC · Saved
  - Brief source excerpt: “Damo_XR_Lab”

The Ultralytics links supplement the existing case, not a new case. The DeepStream discussion is historical negative evidence, not adoption. DAMO XR ModelScope model hosting and pipeline integration do not establish commercial production deployment.


## 2026-12-10 — supplemental batch 10

- [Source manifest](manifest-2026-12-10-update-10-public.json) · [Evidence digest](evidence-digest-2026-12-10-update-10-public.pdf).
- Private bundle: `industry-evidence-2026-12-10-update-10-public.zip` · SHA-256: `2e93849e2004b2068bee5539863217ee6e6a51b960a6d542442e8d5ccc644ccd`.

### Qualcomm · AI Hub — YOLO-World

Qualcomm AI Hub provides an official optimized YOLO-Worldv2-S model configuration, device-specific performance profiling, and export workflows for mobile and edge platforms. Licensing restrictions prevent direct distribution of pre-exported assets; this is official engineering support, not evidence of commercial product deployment.

高通 AI Hub 提供官方优化的 YOLO-Worldv2-S 模型配置、面向移动与边缘设备的性能分析和导出流程。受许可证限制，不直接分发预编译模型；这属于官方工程适配，并非商业产品部署证明。

- [Qualcomm AI Hub model](https://aihub.qualcomm.com/models/yolo_world)
- [Qualcomm model card and benchmarks](https://huggingface.co/qualcomm/YOLO-WORLD/blob/main/README.md)
- [AI Hub export implementation](https://github.com/qualcomm/ai-hub-models/blob/main/src/qai_hub_models/models/yolo_world/README.md)

### Clinical research partners · Neusoft Medical Systems — GenDSA-V2

GenDSA-V2 was evaluated in a randomized controlled trial involving 1,068 patients for radiation-dose reduction in digital subtraction angiography. Neusoft Medical’s official August 5, 2026 article confirms integration into its DSA platform. Platform integration and clinical validation do not establish regulatory approval or routine commercial deployment.

GenDSA-V2 在一项纳入 1,068 名患者的随机对照试验中得到验证，用于降低数字减影血管造影术辐射剂量。东软医疗于 2026 年 8 月 5 日发布的官方文章明确确认该技术已集成到其 DSA 平台。平台集成与临床验证不等同于监管审批或常规商业部署。

- [Neusoft Medical official platform integration statement](https://www.linkedin.com/pulse/generative-ai-enables-substantial-radiation-8mhvc)

## Maintenance

1. Update `data/industry.json` for the public site. Verify each new claim against an authoritative source, and distinguish product adoption from collaboration.
2. Make a dated offline capture of the original response or PDF. Retain original and resolved URL, retrieval time, status, bytes, SHA-256, and Git commit if applicable. Do not overwrite an older snapshot.
3. Keep full third-party snapshots private; commit a new dated manifest and concise citation digest here, and append the new date to this index. Keep the archive bundle name and hash so it can be matched later.
4. Run `python3 tools/build_site.py --check` and `python3 tools/check_site.py` for website changes.


## 2026-12-17 — OpenVINO and Transformers

### ByteTrack — Intel · OpenVINO Model Server

OpenVINO Model Server includes an official preview demo that pairs YOLOX-Tiny with ByteTrack for multi-object tracking on video and RTSP streams. The MediaPipe graph, tracking code, and Python client are part of the merged reference implementation.

Intel OpenVINO Model Server 的官方预览示例将 YOLOX-Tiny 与 ByteTrack 结合，用于视频及 RTSP 流的多目标跟踪。已合入主分支的参考实现包含 MediaPipe 图、跟踪代码及 Python 客户端。

- [OpenVINO official demo index](https://docs.openvino.ai/2026/model-server/ovms_docs_demos.html#mediapipe) · Verified 2026-12-17
- [Merged implementation (PR #4420)](https://github.com/openvinotoolkit/model_server/pull/4420) · Verified 2026-12-17

### ViTMatte — Hugging Face · Transformers

Hugging Face Transformers ships a native ViTMatte model and image processor. Its versioned example loads the original HUSTVL ViTMatte-S weights and uses an image and trimap to predict an alpha matte.

Hugging Face Transformers 在正式版本中内置 ViTMatte 模型及图像处理器。官方示例直接加载 HUSTVL 的 ViTMatte-S 权重，输入图像与三分图（trimap）并输出 Alpha 蒙版。

- [Transformers v5.22.1 documentation](https://huggingface.co/docs/transformers/v5.22.1/en/model_doc/vitmatte) · Verified 2026-12-17
- [Implementation at v5.22.1](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/models/vitmatte/modeling_vitmatte.py) · Verified 2026-12-17

### 33. MapTR — Mercedes-Benz Group AG

German granted patent DE102023003834B3 (published 2024-10-10) explicitly identifies MapTR as an alternative or additional approach for training the base model in its online road-modeling method. This is a proposed embodiment, not evidence of use in a released vehicle.

奔驰集团德国授权专利 DE102023003834B3（2024 年 10 月 10 日公布授权）在在线道路建模的实施方案中明确将 MapTR 列为道路基础模型的备选或补充训练方法。此为专利方案证据，不代表车型量产采用。

- [German grant PDF, page 7](https://patentimages.storage.googleapis.com/4e/76/1e/96334d379a82a9/DE102023003834B3.pdf#page=7): paragraph [0050] specifies the training option. Paragraph [0005] (page 2) describes MapTR as prior art; paragraph [0018] (page 4) also discusses the MapTR training example.
- [MapTR paper, arXiv v2](https://arxiv.org/abs/2208.14437v2), the version cited in the patent.

### 34. MapTRv2 — Samsung Advanced Institute of Technology

Samsung SAIT’s NeurIPS 2024 MapUnveiler adopts MapTRv2’s visual backbone, perspective-to-BEV module and map decoder as its frame-level mapping model. A Samsung European patent application by the same team also cites the architecture and training losses. This is documented research use, not a production claim.

三星先进技术研究院（SAIT）在 NeurIPS 2024 发表的 MapUnveiler 中，采用 MapTRv2 的视觉骨干、透视到鸟瞰视角转换和地图解码器，构建单帧建图模块。同一团队的欧洲专利公开申请也明确提及 MapTRv2 架构及 MapTR 系列训练损失。这是公开研究采用，不代表产品部署。

- [MapUnveiler paper (Fig. 2, p. 3)](https://papers.nips.cc/paper_files/paper/2024/file/c9850f81fb8b3a198ffb13b80da64e3f-Paper-Conference.pdf#page=3)
- [European patent application EP4651095A1](https://data.epo.org/publication-server/rest/v1.2/publication-dates/2025-11-19/patents/EP4651095NWA1/document.pdf#page=8)

### 35. MapTR — Black Sesame Technologies · NTU

The NeurIPS 2023 MapVR paper from Black Sesame Technologies and Nanyang Technological University uses MapTR as its base model and compares MapTR with and without MapVR. Black Sesame’s US grant US12725273B2 also names MapTR as an example base map-vectorization model. The evidence concerns research use and a patent example, not vehicle deployment.

黑芝麻智能与南洋理工大学在 NeurIPS 2023 的 MapVR 研究中，以 MapTR 为基础模型，对比了加入 MapVR 前后的结果。黑芝麻智能美国授权专利 US12725273B2 也将 MapTR 列为基础地图矢量化模型的例子。两项证据均不代表量产部署。

- [MapVR paper (Table 1 and implementation details)](https://papers.nips.cc/paper_files/paper/2023/file/654f61ecd998c9095d30d42c03b832aa-Paper-Conference.pdf#page=7)
- [US patent grant (p. 10, operation 302)](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12725273#page=10)

### 36. MapTR · MapTRv2 — SERES · Chengdu SERES Technology

Chengdu SERES Technology’s Chinese granted patent CN118067114B names MapTR and MapTRv2 as implementation references for detecting lane lines and extracting map elements from sensor data (paragraph [0044], step S12). The patent does not establish use in a production vehicle.

成都赛力斯科技有限公司的中国授权专利 CN118067114B 在第 [0044] 段（步骤 S12）明确提出，部分实施例可参考 MapTR / MapTRv2，从传感器数据检测车道线并提取地图要素。该授权文本不证明具体量产车型采用。

- [Chinese patent grant (p. 9, para. [0044])](https://patentimages.storage.googleapis.com/50/15/60/46b8da496abbfa/CN118067114B.pdf#page=9)

### 37. ByteTrack — Toyota Motor Corporation

Toyota’s Japanese patent JP7697441B2 describes ByteTrack as tracker 230 in an automated training-data generation example (paragraph [0047]). In a separate US patent, US12694644B2, Toyota describes ByteTrack as tracker 210 in an object re-identification system.

丰田汽车的日本授权专利 JP7697441B2 在第 [0047] 段将 ByteTrack 列为自动生成训练数据的实施例中的跟踪器 230。另一件独立的美国授权专利 US12694644B2 将 ByteTrack 列为目标重识别系统中的跟踪器 210。

- [Japanese patent grant (p. 9, para. [0047])](https://patentimages.storage.googleapis.com/71/45/81/c59ec47cc128ca/JP7697441B2.pdf#page=9) · Verified 2026-12-19
- [US patent grant (tracker 210)](https://patents.google.com/patent/US12694644B2/en#:~:text=ByteTrack%20is%20used%20as%20the%20tracker%20210) · Verified 2026-12-19
- [ByteTrack paper](https://arxiv.org/abs/2110.06864) · Verified 2026-12-19

### 38. FairMOT — Microsoft Technology Licensing

Microsoft’s US patent US12190588B2 names FairMOT as a framework into which its occlusion estimation and re-identification subsystems can be integrated.

微软的美国授权专利 US12190588B2 将 FairMOT 列为可接入其遮挡估计和目标重识别模块的多目标跟踪框架。

- [US patent grant (FairMOT in the description)](https://patents.google.com/patent/US12190588B2/en#:~:text=may%20be%20integrated%20into%20FairMOT) · Verified 2026-12-19
- [FairMOT paper](https://arxiv.org/abs/2004.01888) · Verified 2026-12-19

### 39. EVA — Salesforce

Salesforce’s US patent US12462592B2 names EVA-CLIP ViT-G/14 as an implementation option for image encoder 119 in a vision–language pretraining framework and cites the original EVA paper.

Salesforce 的美国授权专利 US12462592B2 将 EVA-CLIP ViT-G/14 列为视觉语言预训练框架中图像编码器 119 的实现选项，并引用 EVA 原论文。

- [US patent grant (image encoder 119)](https://patents.google.com/patent/US12462592B2/en#:~:text=from%20EVA-CLIP) · Verified 2026-12-19
- [EVA paper cited by the patent](https://arxiv.org/abs/2211.07636) · Verified 2026-12-19

### 40. YOLOP — BYD

BYD’s Chinese patent CN117392635B describes using YOLOP on surround-view bird’s-eye images to detect parking-space entrances and segment parking lines. A separate grant, CN117893978B, gives a rain-specific YOLOP training example for detecting pedestrians and vehicles, segmenting drivable areas, and identifying lane lines.

比亚迪的中国授权专利 CN117392635B 在车位检测实施例中，以环视俯视图为输入，用 YOLOP 检测车位入口并分割车位线。另一件授权专利 CN117893978B 以雨天为例，说明如何用雨天图像训练 YOLOP，识别行人、车辆、可行驶区域和车道线。

- [Parking-space detection grant (p. 7, [0077])](https://patentimages.storage.googleapis.com/c4/e5/aa/58ad2148a34528/CN117392635B.pdf#page=7) · Verified 2026-12-20
- [Rainy-scene perception grant (Fig. 4, step 203)](https://patents.google.com/patent/CN117893978B/zh) · Verified 2026-12-20
- [YOLOP original paper](https://doi.org/10.1007/s11633-022-1339-y) · Verified 2026-12-20

### 41. OICR — NAVER LABS · Seoul National University

Figure 6 and step 320 of Korean granted patent KR102160224B1 describe using OICR (module 611) to score object proposals, then using those scores to generate supervision masks for training a weakly supervised object segmentation network.

NAVER LABS 与首尔大学的韩国授权专利 KR102160224B1 在图 6 与步骤 320 中，以 OICR（模块 611）为例，为候选区域打分，再根据得分生成监督掩码，用于训练弱监督目标分割网络。

- [Korean patent grant (Fig. 6, step 320)](https://patents.google.com/patent/KR102160224B1/en) · Verified 2026-12-20
- [Original Korean grant (PDF, p. 10, [0041])](https://patentimages.storage.googleapis.com/1d/63/10/0241dcc98feadb/KR102160224B1.pdf#page=10) · Verified 2026-12-20
- [OICR original paper](https://openaccess.thecvf.com/content_cvpr_2017/papers/Tang_Multiple_Instance_Detection_CVPR_2017_paper.pdf) · Verified 2026-12-20

### 42. ByteTrack — Ma et al. · Cell

In a Cell study on ErbB receptor dynamics, Ma et al. use Piscis to detect and localize fluorescent particles, then ByteTrack to link the detections across frames into single-particle trajectories (STAR Methods, ref. 126).

Ma 等在 Cell 正刊的 ErbB 受体动力学研究中，用 Piscis 检测和定位荧光颗粒，再用 ByteTrack 跨帧关联检测结果，生成单粒子轨迹（STAR Methods，参考文献 126）。

- [Cell paper](https://doi.org/10.1016/j.cell.2026.04.010) · Verified 2026-12-20
- [STAR Methods: single-particle tracking](https://pmc.ncbi.nlm.nih.gov/articles/PMC13195542/#S30) · Verified 2026-12-20

### 43. ByteTrack — Science Advances · Research studies

Two Science Advances studies use ByteTrack in multi-camera research. A 2025 markerless motion-capture study uses it to generate single-view tracklets of freely moving monkeys before multi-view fusion. A separate 2026 outdoor 3D trajectory study uses it to link detections across frames in the multi-object tracking pipeline.

两篇 Science Advances 论文在多相机研究中采用 ByteTrack。2025 年猴群无标记三维动作捕捉研究用它生成单视角轨迹片段，再做多视角融合；另一篇 2026 年外场三维轨迹测量论文用它关联多目标跟踪流程中的跨帧检测结果。

- [2025 primate motion capture (Methods, ref. 59)](https://doi.org/10.1126/sciadv.adn1355) · Verified 2026-12-20
- [2026 outdoor trajectory measurement (Methods, ref. 43)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13488927/#R43) · Verified 2026-12-20
