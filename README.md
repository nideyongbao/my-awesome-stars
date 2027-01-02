# 🌟 My Awesome AI Stars

> 🤖 由 GitHub Actions 自动更新；主分类与本地 Vault 6+3 体系一致。

当前收录 **252** 个仓库。

🌐 [网页导航](https://nideyongbao.github.io/my-awesome-stars/) · [网站部署与本地预览](docs/github-pages.md)

分类设计与旧 39 类迁移记录见 [分类体系审计](docs/category_audit.md)。

## 目录

- [Domain-计算加速 (36)](#vault-compute-acceleration)
- [Domain-训练框架 (56)](#vault-training-frameworks)
- [Domain-推理框架 (16)](#vault-inference-frameworks)
- [Domain-数据系统 (8)](#vault-data-systems)
- [Domain-模型行为与控制 (23)](#vault-model-behavior-control)
- [Domain-应用系统 (44)](#vault-application-systems)
- [Pillar-工程与实践 (11)](#vault-engineering-practice)
- [Pillar-工作流与工具链 (33)](#vault-workflow-toolchain)
- [Pillar-理论与复现 (21)](#vault-theory-reproduction)
- [其他 (4)](#vault-other)

---

## <span id="vault-compute-acceleration">Domain-计算加速 (36)</span>

GPU、CUDA、Triton、算子、编译、通信、HPC 与性能原语

### <span id="topic-compute-system-framework">Compute-System-Framework (11)</span>

GPU 与 AI 芯片、互联通信、PyTorch/JAX 框架底座及其执行机制

| Project | Description | Stars | Language |
|---|---|---:|---|
| [huggingface/transformers](https://github.com/huggingface/transformers) | 🤗 Transformers: the model-definition framework for state-of-the-art machine learning models in text, vision, audio, and multimodal models, for both inference an | 170628 | Python |
| [pytorch/pytorch](https://github.com/pytorch/pytorch) | Tensors and Dynamic neural networks in Python with strong GPU acceleration | 106637 | Python |
| [sachinhosmani/torchvista](https://github.com/sachinhosmani/torchvista) | Interactive Pytorch forward pass visualization in notebooks | 773 | Python |
| [jinbooooom/OriginDL](https://github.com/jinbooooom/OriginDL) | Implement a Pytorch-like DL library in C++ from scratch, step by step | 417 | C++ |
| [keith2018/TinyTorch](https://github.com/keith2018/TinyTorch) | A lightweight deep learning training framework implemented from scratch in C++, featuring a PyTorch-style API. | 241 | C++ |
| [RightNow-AI/RightNow-GPU-Database](https://github.com/RightNow-AI/RightNow-GPU-Database) | Comprehensive GPU specifications database with 2,824 GPUs across NVIDIA, AMD, and Intel | 131 | N/A |
| [ViperEkura/AstrAI](https://github.com/ViperEkura/AstrAI) | A lightweight Transformer training & inference framework | 112 | Python |
| [abcdabcd987/libfabric-efa-demo](https://github.com/abcdabcd987/libfabric-efa-demo) |  | 83 | C++ |
| [tigert1998/mytorch](https://github.com/tigert1998/mytorch) | A toy Python DL training library with PyTorch like API | 37 | Python |
| [zuhuans-commits/pytorch_spu](https://github.com/zuhuans-commits/pytorch_spu) | spu is a learning project for understanding how PyTorch's PrivateUse1 (custom device) mechanism works end to end. It registers a brand-new torch device type cal | 6 | Python |
| [Eclipse-Arrebol/CUDA_MATMUAL](https://github.com/Eclipse-Arrebol/CUDA_MATMUAL) |  | 1 | Cuda |

### <span id="topic-compute-kernel-operator">Compute-Kernel-Operator (25)</span>

CUDA、Triton、CUTLASS、GEMM、FlashAttention、MoE 与算子融合优化

| Project | Description | Stars | Language |
|---|---|---:|---|
| [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) | Fast and memory-efficient exact attention | 25501 | Python |
| [triton-lang/triton](https://github.com/triton-lang/triton) | Development repository for the Triton language and compiler | 20855 | MLIR |
| [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) | FlashMLA: Efficient Multi-head Latent Attention Kernels | 13398 | C++ |
| [xlite-dev/LeetCUDA](https://github.com/xlite-dev/LeetCUDA) | An Open-source book with Modern CUDA learning Notes for Beginners - BF16/FP8/FP4, HGEMM, CuTe, Flash-Attention, etc. | 12349 | TeX |
| [facebookresearch/xformers](https://github.com/facebookresearch/xformers) | Hackable and optimized Transformers building blocks, supporting a composable construction. | 10593 | Python |
| [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) | Efficient Triton Kernels for LLM Training | 6756 | Python |
| [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | 🚀 Efficient implementations for emerging model architectures | 6196 | Python |
| [stepfun-ai/Step-3.5-Flash](https://github.com/stepfun-ai/Step-3.5-Flash) | Fast, Sharp & Reliable Agentic Intelligence | 2085 | C++ |
| [RightNow-AI/autokernel](https://github.com/RightNow-AI/autokernel) | Autoresearch for GPU kernels. Give it any PyTorch model, go to sleep, wake up to optimized Triton kernels. | 1649 | Python |
| [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) | FP16xINT4 LLM inference kernel that can achieve near-ideal ~4x speedups up to medium batchsizes of 16-32 tokens. | 1195 | Python |
| [zhuzilin/ring-flash-attention](https://github.com/zhuzilin/ring-flash-attention) | Ring attention implementation with flash attention | 1074 | Python |
| [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA) | high-performance linear attention kernel library built on TileLang | 808 | Python |
| [inclusionAI/cuLA](https://github.com/inclusionAI/cuLA) | CUDA kernels for linear attention variants, written in CuTe DSL and CUTLASS C++. | 567 | Python |
| [vllm-project/humming](https://github.com/vllm-project/humming) | Humming is a high-performance, lightweight, and highly flexible JIT (Just-In-Time) compiled GEMM kernel library specifically designed for quantized inference. | 410 | Python |
| [mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill) |  | 299 | Python |
| [hustvl/MoDA](https://github.com/hustvl/MoDA) | An hardware-aware Efficient Implementation for "Mixture-of-Depths Attention". | 281 | Python |
| [open-lm-engine/coda-kernels](https://github.com/open-lm-engine/coda-kernels) | CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs | 262 | Python |
| [RightNow-AI/qwen3.5-triton](https://github.com/RightNow-AI/qwen3.5-triton) | Pure Triton kernels for Qwen3.5-27B inference on NVIDIA B200 | 124 | Python |
| [DefTruth/CUDA-Learn-Notes](https://github.com/DefTruth/CUDA-Learn-Notes) | 📚200+ Tensor/CUDA Cores Kernels, ⚡️flash-attn-mma, ⚡️hgemm with WMMA, MMA and CuTe (98%~100% TFLOPS of cuBLAS/FA2 🎉🎉). | 104 | Cuda |
| [TongmingLAIC/AKO4X](https://github.com/TongmingLAIC/AKO4X) | Agentic Kernel Optimization — advanced & eXtensible: a closed-loop, campaign-based multi-agent system for optimizing GPU kernels (benchmark-swappable; default f | 89 | Python |
| [jt-zhang/Sparse_Attention_API](https://github.com/jt-zhang/Sparse_Attention_API) |  | 68 | Python |
| [deciding/cutez](https://github.com/deciding/cutez) | CuTeDSL tutorials, tools, autotuner, profiler, etc. | 47 | Python |
| [keith2018/TinyFA](https://github.com/keith2018/TinyFA) | A lightweight, from-scratch Flash Attention CUDA implementation | 5 | Cuda |
| [Pearblossom-M/flash-swiglu-mlp](https://github.com/Pearblossom-M/flash-swiglu-mlp) | High-performance fused SwiGLU MLP kernel in Triton, outperforming Liger kernel and torch.compile. | 2 | Python |
| [liangyuwang/MetaProfiler](https://github.com/liangyuwang/MetaProfiler) | MetaProfiler is a lightweight, structure-agnostic operator-level profiler for PyTorch models that leverages MetaTensor execution to simulate and benchmark indiv | 2 | Python |

## <span id="vault-training-frameworks">Domain-训练框架 (56)</span>

预训练、SFT、RLHF/RLVR、优化器与分布式训练

### <span id="topic-training-distributed-pretrain">Training-Distributed-Pretrain (28)</span>

预训练、中训练、训练循环以及 ZeRO、FSDP、Megatron、Ray 和并行策略

| Project | Description | Stars | Language |
|---|---|---:|---|
| [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | 🧠 两小时从 0 训出你的 64M 大模型。Train your own 64M LLM from scratch in 2 hours. | 78181 | Python |
| [ray-project/ray](https://github.com/ray-project/ray) | Ray is an AI compute engine. Ray consists of a core distributed runtime and a set of AI Libraries for accelerating ML workloads. | 44674 | Python |
| [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | Framework for distributed pre-training and post-training of generative AI models. | 18959 | Python |
| [deepspeedai/DeepSpeedExamples](https://github.com/deepspeedai/DeepSpeedExamples) | Example models using DeepSpeed | 6838 | Python |
| [pytorch/torchtitan](https://github.com/pytorch/torchtitan) | A PyTorch native platform for training generative AI models | 6150 | Python |
| [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) | NanoGPT (124M) in 90 seconds | 6140 | Python |
| [PKU-Alignment/align-anything](https://github.com/PKU-Alignment/align-anything) | Align Anything: Training All-modality Model with Feedback | 4667 | Python |
| [OpenDCAI/DataFlex](https://github.com/OpenDCAI/DataFlex) | [NeurIPS 2026] DataFlex: A Unified Benchmark and Evaluation Platform for Data-Centric Training of Large Language Models | 4267 | Python |
| [huggingface/nanotron](https://github.com/huggingface/nanotron) | Minimalistic large language model 3D-parallelism training | 2904 | Python |
| [qibin0506/Cortex](https://github.com/qibin0506/Cortex) | 从零构建大模型：从预训练到RLHF的完整实践 | 2714 | Python |
| [huggingface/picotron](https://github.com/huggingface/picotron) | Minimalistic 4D-parallelism distributed training framework for education purpose | 2379 | Python |
| [Open-Reasoner-Zero/Open-Reasoner-Zero](https://github.com/Open-Reasoner-Zero/Open-Reasoner-Zero) | Official Repo for Open-Reasoner-Zero | 2102 | Python |
| [NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel) | 🚀 Pytorch Distributed native training library for LLMs/VLMs with OOTB Hugging Face support | 1202 | Python |
| [baidu-baige/LoongForge](https://github.com/baidu-baige/LoongForge) | A high-performance framework for training LLMs, VLMs, diffusion, and embodied models on NVIDIA GPUs and Kunlun XPUs.  Supports  Pi0.5, GR00T-N1.7, FastWAM, Cosm | 1167 | Python |
| [DLYuanGod/MegaTrain](https://github.com/DLYuanGod/MegaTrain) |  | 717 | Python |
| [stepfun-ai/SteptronOss](https://github.com/stepfun-ai/SteptronOss) | A lightweight, AI-native training framework for large language models. Designed for fast iteration, reproducible experiments, and modular configuration across S | 590 | Python |
| [mlc-ai/pith-train](https://github.com/mlc-ai/pith-train) | Compact and Agent-Native MoE Training System | 365 | Python |
| [Victorwz/Open-Qwen2VL](https://github.com/Victorwz/Open-Qwen2VL) | [COLM 2025] Open-Qwen2VL: Compute-Efficient Pre-Training of Fully-Open Multimodal LLMs on Academic Resources | 319 | Python |
| [liangyuwang/zo2](https://github.com/liangyuwang/zo2) | ZO2 (Zeroth-Order Offloading): Full Parameter Fine-Tuning 175B LLMs with 18GB GPU Memory [COLM2025] | 208 | Python |
| [ifm-ai/xllm](https://github.com/ifm-ai/xllm) | Light-weight infrastructure for express LLM pre-training | 158 | Python |
| [MiroMindAI/MiroTrain](https://github.com/MiroMindAI/MiroTrain) | MiroTrain is an efficient and algorithm-first framework research agent. | 143 | Python |
| [liangyuwang/Tiny-FSDP](https://github.com/liangyuwang/Tiny-FSDP) | Tiny-FSDP, a minimalistic re-implementation of the PyTorch FSDP | 111 | Python |
| [CoinCheung/gdGPT](https://github.com/CoinCheung/gdGPT) | Train llm (bloom, llama, baichuan2-7b, chatglm3-6b) with deepspeed pipeline mode. Faster than zero/zero++/fsdp. | 98 | Python |
| [wxhcore/bumblecore](https://github.com/wxhcore/bumblecore) | An LLM training framework built from the ground up, featuring a custom BumbleBee architecture and end-to-end support for multiple open-source models across Pret | 72 | Python |
| [liangyuwang/Tiny-DeepSpeed](https://github.com/liangyuwang/Tiny-DeepSpeed) | Tiny-DeepSpeed, a minimalistic re-implementation of the DeepSpeed library | 53 | Python |
| [liangyuwang/Tiny-Megatron](https://github.com/liangyuwang/Tiny-Megatron) | Tiny-Megatron, a minimalistic re-implementation of the Megatron library | 31 | Python |
| [XU-YIJIE/hobo-llm-from-scratch](https://github.com/XU-YIJIE/hobo-llm-from-scratch) | From Llama to Deepseek, grpo/mtp implemented. With pt/sft/lora/qlora included | 30 | Python |
| [liangyuwang/Streaming-Dataloader](https://github.com/liangyuwang/Streaming-Dataloader) |  A memory-efficient streaming data loader designed for LLM pretraining under limited CPU and GPU memory constraints | 3 | Python |

### <span id="topic-training-sft-peft">Training-SFT-PEFT (11)</span>

SFT、LoRA、QLoRA、PEFT、Adapter、数据 Packing 与微调框架

| Project | Description | Stars | Language |
|---|---|---:|---|
| [unslothai/unsloth](https://github.com/unslothai/unsloth) | Run and train LLMs and diffusion models locally. Supports GGUF, MLX, Qwen4, DeepSeek-V4.1, Gemma 4, FLUX and more. | 86660 | Python |
| [hiyouga/LlamaFactory](https://github.com/hiyouga/LlamaFactory) | Unified Efficient Fine-Tuning of 100+ LLMs & VLMs (ACL 2024) | 76772 | Python |
| [modelscope/ms-swift](https://github.com/modelscope/ms-swift) | ModelScope's open-source LLM training framework: fine-tune and post-train 1000+ LLMs, multimodal and MoE models with SFT, LoRA, RLHF, GRPO and agentic RL on Meg | 16399 | Python |
| [imoneoi/openchat](https://github.com/imoneoi/openchat) | OpenChat: Advancing Open-source Language Models with Imperfect Data | 5474 | Python |
| [adonis-dym/memory_reduced_optimizer](https://github.com/adonis-dym/memory_reduced_optimizer) |  | 529 | Python |
| [modelscope/easydistill](https://github.com/modelscope/easydistill) | a toolkit on knowledge distillation for large language models | 496 | Python |
| [nwind/llm-finetune](https://github.com/nwind/llm-finetune) | 大模型微调与部署指南 | 143 | HTML |
| [AI-Study-Han/Zero-Qwen-VL](https://github.com/AI-Study-Han/Zero-Qwen-VL) | 训练一个对中文支持更好的LLaVA模型，并开源训练代码和数据。 | 82 | Python |
| [qibin0506/llm_trainer](https://github.com/qibin0506/llm_trainer) |  | 67 | Python |
| [yafo-ai/y-trainer](https://github.com/yafo-ai/y-trainer) | y-trainerY-Trainer 是一个LLM模型微调训练框架。  📊 核心优势： 📉 精准对抗过拟合： 专门优化，有效解决SFT中的过拟合难题。  🧩 突破遗忘瓶颈： 无需依赖通用语料，即可卓越地保留模型的泛化能力，守住核心竞争力的同时实现专项提升！🏆 | 48 | Python |
| [liangyuwang/Tiny-transformers](https://github.com/liangyuwang/Tiny-transformers) |  | 3 | Python |

### <span id="topic-training-rl-posttraining">Training-RL-PostTraining (17)</span>

RLHF、RLVR、PPO、DPO、GRPO、奖励系统与后训练框架

| Project | Description | Stars | Language |
|---|---|---:|---|
| [verl-project/verl](https://github.com/verl-project/verl) | verl/HybridFlow: A Flexible and Efficient RL Post-Training Framework  | 24735 | Python |
| [huggingface/trl](https://github.com/huggingface/trl) | Train transformer language models with reinforcement learning. | 20148 | Python |
| [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | High-quality single file implementation of Deep Reinforcement Learning algorithms with research-friendly features (PPO, DQN, C51, DDPG, TD3, SAC, PPG) | 10841 | Python |
| [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | An Easy-to-use, Scalable and High-performance Agentic RL Framework based on Ray (PPO & DAPO & REINFORCE++ &  VLM & TIS & vLLM & Ray & Async  RL) | 10254 | Python |
| [THUDM/slime](https://github.com/THUDM/slime) | slime is an LLM training framework for RL Scaling. | 8997 | Python |
| [om-ai-lab/VLM-R1](https://github.com/om-ai-lab/VLM-R1) | Solve Visual Understanding with Reinforced VLMs | 6042 | Python |
| [areal-project/AReaL](https://github.com/areal-project/AReaL) | The RL Bridge for LLM-based Agent Applications. Made Simple & Flexible. | 6004 | Python |
| [hiyouga/EasyR1](https://github.com/hiyouga/EasyR1) | EasyR1: An Efficient, Scalable, Multi-Modality RL Training Framework based on veRL | 5236 | Python |
| [radixark/miles](https://github.com/radixark/miles) | Miles is an enterprise-facing reinforcement learning framework for LLM and VLM post-training, forked from and co-evolving with slime. | 3582 | Python |
| [NVIDIA-NeMo/labs-molt](https://github.com/NVIDIA-NeMo/labs-molt) | A scalable, agentic-first, and HuggingFace-native RL framework for research (9k lines). | 1461 | Python |
| [ChenmienTan/RL2](https://github.com/ChenmienTan/RL2) |  | 1323 | Python |
| [Accio-Lab/Dressage](https://github.com/Accio-Lab/Dressage) | Scalable RL for Any Agent and Sandbox. | 833 | Python |
| [MiroMindAI/MiroRL](https://github.com/MiroMindAI/MiroRL) | MiroRL is  an MCP-first reinforcement learning framework for deep research agent. | 246 | Python |
| [psrl-project/psrl](https://github.com/psrl-project/psrl) | An Efficient Asynchronous RL Framework for LLM Post-training | 168 | Python |
| [dualverse-ai/pocketrl](https://github.com/dualverse-ai/pocketrl) | Train LLMs with RLVR cheaply: 7B RL on one RTX 5090, 27B on four. | 151 | Python |
| [Tencent/Wechat-YATT](https://github.com/Tencent/Wechat-YATT) |  | 124 | Python |
| [DeepLink-org/LightRFT](https://github.com/DeepLink-org/LightRFT) | LightRFT (Light Reinforcement Fine-Tuning) is an advanced reinforcement learning fine-tuning framework designed for Large Language Models (LLMs) and Vision-Lang | 19 | Python |

## <span id="vault-inference-frameworks">Domain-推理框架 (16)</span>

推理引擎、服务、调度、批处理、KV Cache 与推理优化

### <span id="topic-inference-engines-serving">Inference-Engines-Serving (15)</span>

vLLM、SGLang、TGI、TensorRT-LLM、llama.cpp 与推理服务架构

| Project | Description | Stars | Language |
|---|---|---:|---|
| [ollama/ollama](https://github.com/ollama/ollama) | Get up and running with Inkling, Kimi, GLM, MiniMax, DeepSeek, gpt-oss, Qwen, Gemma and other models. | 192176 | Go |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | LLM inference in C/C++ | 141599 | C++ |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | A high-throughput and memory-efficient inference and serving engine for LLMs | 100049 | Python |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | SGLang is a high-performance serving framework for large language models and multimodal models. | 40383 | Python |
| [liguodongiot/llm-action](https://github.com/liguodongiot/llm-action) | 本项目旨在分享大模型相关技术原理以及实战经验（大模型工程化、大模型应用落地） | 25355 | HTML |
| [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) | Nano vLLM | 17057 | Python |
| [sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang) | A compact implementation of SGLang, designed to demystify the complexities of modern LLM serving systems. | 5847 | Python |
| [CalvinXKY/InfraTech](https://github.com/CalvinXKY/InfraTech) | 分享AI Infra知识&代码练习：PyTorch、vLLM/SGLang、slime/vime框架入门⚡️、性能加速🚀、大模型基础🧠、AI软硬件🔧等 | 4546 | Jupyter Notebook |
| [xLLM-AI/xllm](https://github.com/xLLM-AI/xllm) | A high-performance inference engine for LLM, VLM and DiT models, optimized for diverse AI accelerators. It is hosted in OpenAtom Foundation. | 1657 | C++ |
| [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) |  | 1166 | Rust |
| [naklecha/simple-llm](https://github.com/naklecha/simple-llm) | ~1300 line, minimal, extensible LLM inference engine built from scratch. | 494 | Python |
| [slwang-ustc/nano-vllm-v1](https://github.com/slwang-ustc/nano-vllm-v1) | A lightweight LLM inference engine for learning and experimenting with vLLM V1-style scheduling, featuring CPU simulation, GPU inference, adaptive batching, dyn | 110 | Python |
| [difey/nano-vllm-v1](https://github.com/difey/nano-vllm-v1) | Nano vLLM v1 engine | 15 | N/A |
| [cosmoliu2002/nano-vllm-triton](https://github.com/cosmoliu2002/nano-vllm-triton) | Nano vLLM Triton | 14 | Python |
| [RealJosephus/radix-turn-aware-nano-vllm](https://github.com/RealJosephus/radix-turn-aware-nano-vllm) | Radix Tree KV Cache with Turn-Aware Growth | 12 | Python |

### <span id="topic-inference-optimization">Inference-Optimization (1)</span>

推测解码、分布式推理、PD 分离、量化、性能诊断、压测与回归

| Project | Description | Stars | Language |
|---|---|---:|---|
| [NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer) | A unified library of SOTA model optimization techniques like quantization, distillation, pruning, neural architecture search, speculative decoding, etc. It comp | 5903 | Python |

## <span id="vault-data-systems">Domain-数据系统 (8)</span>

数据清洗、标注、合成、数据集、评测数据与数据管道

### <span id="topic-data-systems">Data-Systems (8)</span>

数据获取、清洗、去重、合成、标注、数据集、评测集、向量检索与索引

| Project | Description | Stars | Language |
|---|---|---:|---|
| [opendatalab/MinerU](https://github.com/opendatalab/MinerU) | Transforms complex documents like PDFs and Office docs into LLM-ready markdown/JSON for your Agentic workflows. | 91057 | Python |
| [awesomedata/awesome-public-datasets](https://github.com/awesomedata/awesome-public-datasets) | A topic-centric list of HQ open datasets. | 81305 | N/A |
| [NanmiCoder/MediaCrawler](https://github.com/NanmiCoder/MediaCrawler) | 该项目已永久停止维护，所有历史代码已彻底删除。This project is permanently discontinued and all source code has been deleted. | 71628 | N/A |
| [wechat-article/wechat-article-exporter](https://github.com/wechat-article/wechat-article-exporter) | 一款在线的 微信公众号文章批量下载 工具，支持导出阅读量与评论数据，无需搭建任何环境，可通过 在线网站 使用，支持 docker 私有化部署和 Cloudflare 部署。  支持下载各种文件格式，其中 HTML 格式可100%还原文章排版与样式。 | 13277 | TypeScript |
| [cv-cat/Spider_XHS](https://github.com/cv-cat/Spider_XHS) | 小红书爬虫数据采集，小红书逆向，私信，直播，小红书全域运营解决方案 | 8929 | Python |
| [cwjcw/xhs_douyin_content](https://github.com/cwjcw/xhs_douyin_content) | 自动抓取抖音和小红书创作者中心里的每条笔记/视频的播放，完播，点击，播放时长，点赞，分享，评论，收藏，主页访问，粉丝增量等互动数据 | 322 | Python |
| [yhslgg-arch/url-reader](https://github.com/yhslgg-arch/url-reader) | 智能网页内容读取器 - Claude Code Skill，支持微信公众号、小红书、今日头条等中国主流平台 | 187 | Python |
| [OpenDCAI/Flash-MinerU](https://github.com/OpenDCAI/Flash-MinerU) | Ray-powered accelerator for MinerU, turning PDF → Markdown into a scalable, cluster-ready data infrastructure. 基于 Ray 的 MinerU 加速层，将 PDF → Markdown 构建为可扩展、面向集群的 | 72 | Python |

## <span id="vault-model-behavior-control">Domain-模型行为与控制 (23)</span>

模型架构、Attention、MoE、VLM、能力、对齐与可控性

### <span id="topic-model-architecture-components">Model-Architecture-Components (7)</span>

LLM 模型家族、Dense/MoE 架构、Attention、RoPE、Norm 与核心组件

| Project | Description | Stars | Language |
|---|---|---:|---|
| [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) | Kronos: A Foundation Model for the Language of Financial Markets | 50855 | Python |
| [wgwang/awesome-LLMs-In-China](https://github.com/wgwang/awesome-LLMs-In-China) | 中国大模型 | 6477 | N/A |
| [allenai/Olmo-core](https://github.com/allenai/Olmo-core) | PyTorch building blocks for the OLMo ecosystem | 1922 | Python |
| [Duxiaoman-DI/XuanYuan](https://github.com/Duxiaoman-DI/XuanYuan) | 轩辕：度小满中文金融对话大模型 | 1326 | Python |
| [wdndev/tiny-llm-zh](https://github.com/wdndev/tiny-llm-zh) | 从零实现一个小参数量中文大语言模型。 | 1109 | Python |
| [wdndev/llama3-from-scratch-zh](https://github.com/wdndev/llama3-from-scratch-zh) | 从零实现一个 llama3 中文版 | 1070 | Jupyter Notebook |
| [Emericen/tiny-qwen](https://github.com/Emericen/tiny-qwen) | A minimal PyTorch re-implementation of Qwen 3.8 | 455 | Python |

### <span id="topic-model-multimodal-vlm">Model-Multimodal-VLM (15)</span>

VLM、VLA、视觉、音频、视频、多模态生成与理解，不再拆分音频或游戏门类

| Project | Description | Stars | Language |
|---|---|---:|---|
| [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) | The most powerful and modular diffusion model GUI, api and backend with a graph/nodes interface. The fastest local inference engine in the world. | 154326 | Python |
| [ATH-MaaS/Pixelle-Video](https://github.com/ATH-MaaS/Pixelle-Video) | 🚀 AI 全自动短视频引擎 \| AI Fully Automated Short Video Engine | 31228 | Python |
| [QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) | Qwen3-VL is the multimodal large language model series developed by Qwen team, Alibaba Group. | 20388 | Jupyter Notebook |
| [QuentinFuxa/WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) | Real-time, local speech-to-text with streaming ASR, speaker diarization, translation, and OpenAI/Deepgram-compatible APIs. | 11516 | Python |
| [NVlabs/Sana](https://github.com/NVlabs/Sana) | SANA & Sol: Efficient Generative Models and Full-Stack Training & Inference Engines for Image, Video, World Modeling and Robotics  | 10122 | Python |
| [RanFeng/clipsketch-ai](https://github.com/RanFeng/clipsketch-ai) | 将视频瞬间转化为手绘故事 Turn Video Moments into Hand-Drawn Stories | 1900 | TypeScript |
| [MoonshotAI/Kimi-VL](https://github.com/MoonshotAI/Kimi-VL) | Kimi-VL: Mixture-of-Experts Vision-Language Model for Multimodal Reasoning, Long-Context Understanding, and Strong Agent Capabilities | 1231 | N/A |
| [TinyLLaVA/TinyLLaVA_Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory) | A Framework of Small-scale Large Multimodal Models | 1014 | Python |
| [hkproj/pytorch-paligemma](https://github.com/hkproj/pytorch-paligemma) | Coding a Multimodal (Vision) Language Model from scratch in PyTorch with full explanation: https://www.youtube.com/watch?v=vAmKB7iPkWw | 639 | Python |
| [bytedance/tarsier](https://github.com/bytedance/tarsier) | Tarsier -- a family of large-scale video-language models, which is designed to generate high-quality video descriptions , together with good capability of gener | 558 | Python |
| [Renaissance-Mind/DrawAI](https://github.com/Renaissance-Mind/DrawAI) | Make raster image ediatble. 将生成图像（如GPT-Image-2或Nano Banana）或截图变为可编辑的格式，实现高质量PPT、论文图直出。 | 215 | Python |
| [FFY0/VisionWeave](https://github.com/FFY0/VisionWeave) | Repo of VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs | 111 | Python |
| [TinyLoopX/RLLaVA](https://github.com/TinyLoopX/RLLaVA) | RLLaVA is a user-friendly framework for multi-modal RL research and optimized for resource-constrained teams. | 58 | Python |
| [forXuyx/Cinego](https://github.com/forXuyx/Cinego) | 🚀 轻量视频🎥 大模型🤖 | 23 | Python |
| [Layjins/Spider](https://github.com/Layjins/Spider) | Code for paper "Spider: Any-to-Many Multimodal LLM" | 16 | Python |

### <span id="topic-model-reasoning-alignment">Model-Reasoning-Alignment (1)</span>

推理行为、Test-Time Compute、对齐、可控性、模型能力评测与安全

| Project | Description | Stars | Language |
|---|---|---:|---|
| [12kimih/metacognitive-behavioral-tuning](https://github.com/12kimih/metacognitive-behavioral-tuning) | Distilling Metacognitive Behaviors through Agentic Editing | 9 | Python |

## <span id="vault-application-systems">Domain-应用系统 (44)</span>

RAG、MCP、工具调用、产品级 Agent 与模型应用工作流

### <span id="topic-app-agent-rag">App-Agent-RAG (35)</span>

Agentic Loop、规划、记忆、多 Agent、RAG、Research Agent 与工作流编排

| Project | Description | Stars | Language |
|---|---|---:|---|
| [open-webui/open-webui](https://github.com/open-webui/open-webui) | User-friendly AI Interface (Supports Ollama, OpenAI API, ...) | 162701 | Svelte |
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | The agent engineering platform. | 151442 | Python |
| [Shubhamsaboo/awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) | 100+ AI Agents, Agent Skills and RAG Apps - Free and Open Source. | 150277 | Python |
| [x1xhlol/system-prompts-and-models-of-ai-tools](https://github.com/x1xhlol/system-prompts-and-models-of-ai-tools) | FULL Augment Code, Claude Code, Cluely, CodeBuddy, Comet, Cursor, Devin AI, Junie, Kiro, Leap.new, Lovable, Manus, NotionAI, Orchids.app, Perplexity, Poke, Qode | 145330 | N/A |
| [karpathy/autoresearch](https://github.com/karpathy/autoresearch) | AI agents running research on single-GPU nanochat training automatically | 103831 | Python |
| [datawhalechina/hello-agents](https://github.com/datawhalechina/hello-agents) | 📚 《从零开始构建智能体》——从零开始的智能体原理与实践教程 | 91569 | Python |
| [lobehub/lobehub](https://github.com/lobehub/lobehub) | 🤯 LobeHub - Super-Agents on Your Team. Add super-agents to the chats your team already uses.They take on work by themselves and get better every week. | 87050 | TypeScript |
| [shareAI-lab/learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) | Bash is all you need -  A nano claude code–like 「agent harness」, built from 0 to 1 | 82248 | Python |
| [ai-job-search-dev/ai-job-search](https://github.com/ai-job-search-dev/ai-job-search) | The job search that runs on your machine. AI job application framework built on Claude Code: evaluate postings, tailor CVs, write cover letters, prep interviews | 77593 | Python |
| [FoundationAgents/MetaGPT](https://github.com/FoundationAgents/MetaGPT) | 🌟 The Multi-Agent Framework: First AI Software Company, Towards Natural Language Programming | 71909 | Python |
| [karpathy/nanochat](https://github.com/karpathy/nanochat) | The best ChatGPT that $100 can buy. | 61745 | Python |
| [microsoft/qlib](https://github.com/microsoft/qlib) | Qlib is an AI-oriented Quant investment platform that aims to use AI tech to empower Quant Research, from exploring ideas to implementing productions. Qlib supp | 51834 | Python |
| [danielmiessler/Fabric](https://github.com/danielmiessler/Fabric) | Fabric is an open-source framework for augmenting humans using AI. It provides a modular system for solving specific problems using a crowdsourced set of AI pro | 45056 | Go |
| [lfnovo/open-notebook](https://github.com/lfnovo/open-notebook) | An Open Source implementation of Notebook LM with more flexibility and features | 43513 | TypeScript |
| [666ghj/BettaFish](https://github.com/666ghj/BettaFish) | 微舆：人人可用的多Agent舆情分析助手，打破信息茧房，还原舆情原貌，预测未来走向，辅助决策！从0实现，不依赖任何框架。 | 42920 | Python |
| [JCodesMore/ai-website-cloner-template](https://github.com/JCodesMore/ai-website-cloner-template) | Clone any website with one command using AI coding agents | 41767 | TypeScript |
| [chatchat-space/Langchain-Chatchat](https://github.com/chatchat-space/Langchain-Chatchat) | Langchain-Chatchat（原Langchain-ChatGLM）基于 Langchain 与 ChatGLM, Qwen 与 Llama 等语言模型的 RAG 与 Agent 应用 \| Langchain-Chatchat (formerly langchain-ChatGLM), local knowl | 38711 | Python |
| [continuedev/continue](https://github.com/continuedev/continue) | open-source coding agent | 36767 | TypeScript |
| [Alibaba-NLP/DeepResearch](https://github.com/Alibaba-NLP/DeepResearch) | Tongyi Deep Research, the Leading Open-source Deep Research Agent | 20246 | Python |
| [dataelement/bisheng](https://github.com/dataelement/bisheng) | BISHENG is an open-source enterprise Agent platform for building, deploying, and managing AI applications. It combines AI agents, workflows, RAG and knowledge m | 12770 | Python |
| [uditgoenka/autoresearch](https://github.com/uditgoenka/autoresearch) | Claude Autoresearch Skill — Autonomous goal-directed iteration for Claude Code. Inspired by Karpathy's autoresearch. Modify → Verify → Keep/Discard → Repeat for | 7031 | Shell |
| [shareAI-lab/Kode-CLI](https://github.com/shareAI-lab/Kode-CLI) | Kode CLI — Design for post-human workflows. One unit agent for every human & computer task. | 5243 | TypeScript |
| [mangiucugna/json_repair](https://github.com/mangiucugna/json_repair) | Repair malformed JSON from LLMs, APIs, logs, and user input in Python. | 5154 | Python |
| [leo-lilinxiao/codex-autoresearch](https://github.com/leo-lilinxiao/codex-autoresearch) | Codex Autoresearch Skill — A self-directed iterative system for Codex that continuously cycles through: modify, verify, retain or discard, and repeat indefinite | 3446 | Python |
| [Anning01/AIMedia](https://github.com/Anning01/AIMedia) | AIMedia 是一款自动抓取热点，AI创作文章，自动发布的集成软件。支持头条，小红书，公众号等 | 2746 | TypeScript |
| [datawhalechina/how-agentic](https://github.com/datawhalechina/how-agentic) | 📚 《从零开始设计智能体》 | 2694 | Python |
| [RAIT-09/obsidian-agent-client](https://github.com/RAIT-09/obsidian-agent-client) | Bring AI agents into Obsidian via Agent Client Protocol (ACP), such as Claude Code, Codex and Gemini CLI. | 2526 | TypeScript |
| [MeetKai/functionary](https://github.com/MeetKai/functionary) | Chat language model that can use tools and interpret the results | 1593 | Python |
| [study8677/repobrain](https://github.com/study8677/repobrain) | Local code context for AI coding agents. Trace HTTP, gRPC and event dependencies across Git repos in one query. Works with Codex, Claude Code and MCP. | 1395 | Python |
| [china-qijizhifeng/agentic-harness-engineering](https://github.com/china-qijizhifeng/agentic-harness-engineering) | Official AHE code — Agentic Harness Engineering: observability-driven automatic evolution of coding-agent harnesses (concurrent w/ meta-harness). NexAU-AHE reac | 1026 | Python |
| [PolarSeeker/OpenSeeker](https://github.com/PolarSeeker/OpenSeeker) | OpenSeeker: A search agent with open-source data and models | 779 | Python |
| [microsoft/Orchard-Agentic](https://github.com/microsoft/Orchard-Agentic) | Orchard-Agentic is a collection of open-source work on agentic modeling | 569 | Python |
| [vibesurf-ai/VibeSurf](https://github.com/vibesurf-ai/VibeSurf) | A powerful browser assistant for vibe surfing 一个开源的AI浏览器智能助手 | 486 | Python |
| [NLPJCL/SearchAgent-Zero](https://github.com/NLPJCL/SearchAgent-Zero) | SearchAgent-Zero: A Scalable Multi-Turn Search Agent RL Framework | 177 | Python |
| [chmod777john/github-hunter](https://github.com/chmod777john/github-hunter) | AI 发掘潜在的爆火项目 | 80 | Jupyter Notebook |

### <span id="topic-app-tools-mcp">App-Tools-MCP (9)</span>

工具调用、Function Calling、MCP Server、Schema、权限与安全边界

| Project | Description | Stars | Language |
|---|---|---:|---|
| [Panniantong/Agent-Reach](https://github.com/Panniantong/Agent-Reach) | Give your AI agent eyes to see the entire internet. Read & search Twitter, Reddit, YouTube, GitHub, Bilibili, XiaoHongShu — one CLI, zero API fees. | 132290 | Python |
| [PDFMathTranslate/PDFMathTranslate](https://github.com/PDFMathTranslate/PDFMathTranslate) | [EMNLP 2025 Demo] PDF scientific paper translation with preserved formats - 基于 AI 完整保留排版的 PDF 文档全文双语翻译，支持 Google/DeepL/Ollama/OpenAI 等服务，提供 CLI/GUI/MCP/Docker/Z | 39377 | Python |
| [xpzouying/xiaohongshu-mcp](https://github.com/xpzouying/xiaohongshu-mcp) | MCP for xiaohongshu.com | 18170 | Go |
| [idosal/git-mcp](https://github.com/idosal/git-mcp) | Put an end to code hallucinations! GitMCP is a free, open-source, remote MCP server for any GitHub project | 8599 | TypeScript |
| [agent-infra/sandbox](https://github.com/agent-infra/sandbox) | All-in-One Sandbox for AI Agents that combines Browser, Shell, File, MCP and VSCode Server in a single Docker container. | 6531 | Python |
| [iFurySt/RedNote-MCP](https://github.com/iFurySt/RedNote-MCP) | 🚀MCP server for accessing RedNote(XiaoHongShu, xhs). | 1139 | TypeScript |
| [instavm/open-skills](https://github.com/instavm/open-skills) | OpenSkills: Run Claude Skills Locally using any LLM | 456 | Python |
| [AI-QL/chat-ui](https://github.com/AI-QL/chat-ui) | Single-File AI Chatbot UI with Multimodal & MCP Support: An All-in-One HTML File for a Streamlined Chatbot Conversational Interface | 102 | HTML |
| [jswortz/antigravity-claude-skills](https://github.com/jswortz/antigravity-claude-skills) |  | 8 | Python |

## <span id="vault-engineering-practice">Pillar-工程与实践 (11)</span>

部署、Profiling、MLOps、成本、稳定性、治理与工程案例

### <span id="topic-engineering-practice">Engineering-Practice (11)</span>

容器、云原生、数据库、部署、Profiling、MLOps、稳定性、安全与工程交付

| Project | Description | Stars | Language |
|---|---|---:|---|
| [DigitalPlatDev/FreeDomain](https://github.com/DigitalPlatDev/FreeDomain) | Free domain registration and practical DNS learning resources for everyone. | 213062 | Markdown |
| [slidevjs/slidev](https://github.com/slidevjs/slidev) | Presentation Slides for Developers | 50043 | TypeScript |
| [vnpy/vnpy](https://github.com/vnpy/vnpy) | 基于Python的开源量化交易平台开发框架 | 46949 | Python |
| [DayuanJiang/next-ai-draw-io](https://github.com/DayuanJiang/next-ai-draw-io) | Draw and edit draw.io diagrams by chatting with an AI. Web app, desktop app, and an MCP server for Claude Code, Cursor, Codex and VS Code. | 37806 | TypeScript |
| [komi-store/komi-store](https://github.com/komi-store/komi-store) | 🩵 A free, open-source app store for developers' releases on GitHub, Codeberg & Forgejo — browse, discover, and install apps with one click. Formerly GitHub Stor | 29178 | Kotlin |
| [alshedivat/al-folio](https://github.com/alshedivat/al-folio) | A beautiful, simple, clean, and responsive Jekyll theme for academics | 16468 | HTML |
| [jnsahaj/tweakcn](https://github.com/jnsahaj/tweakcn) | A visual no-code theme editor for shadcn/ui components | 10689 | TypeScript |
| [gamosoft/NoteDiscovery](https://github.com/gamosoft/NoteDiscovery) | Your Self-Hosted Knowledge Base | 2924 | JavaScript |
| [dqbd/tiktokenizer](https://github.com/dqbd/tiktokenizer) | Online playground for OpenAPI tokenizers | 1745 | TypeScript |
| [hezhizheng/go-wxpush](https://github.com/hezhizheng/go-wxpush) | 极简且免费的微信消息推送服务 (基于golang) | 1677 | Go |
| [YangWang92/remote-perfetto](https://github.com/YangWang92/remote-perfetto) |  | 15 | Python |

## <span id="vault-workflow-toolchain">Pillar-工作流与工具链 (33)</span>

AI Coding、IDE、Git、CLI、自动化与知识管理工具

### <span id="topic-workflow-ai-coding">Workflow-AI-Coding (8)</span>

Code Agent、AI Coding、Skills、Harness、IDE 与人机协作开发流程

| Project | Description | Stars | Language |
|---|---|---:|---|
| [rtk-ai/rtk](https://github.com/rtk-ai/rtk) | CLI proxy that reduces LLM token consumption by 60-90% on common dev commands. Single Rust binary, zero dependencies | 92183 | Rust |
| [google-labs-code/design.md](https://github.com/google-labs-code/design.md) | A format specification for describing a visual identity to coding agents. DESIGN.md gives agents a persistent, structured understanding of a design system. | 30471 | TypeScript |
| [chenhg5/cc-connect](https://github.com/chenhg5/cc-connect) | Bridge local AI coding agents (Claude Code, Cursor, Gemini CLI, Codex) to messaging platforms (Feishu/Lark, DingTalk, Slack, Telegram, Discord, LINE, WeChat Wor | 16814 | Go |
| [1rgs/nanocode](https://github.com/1rgs/nanocode) | Minimal Claude Code alternative. Single Python file, zero dependencies, ~250 lines. | 2870 | Python |
| [CloudAI-X/claude-workflow-v2](https://github.com/CloudAI-X/claude-workflow-v2) | Universal Claude Code workflow plugin with agents, skills, hooks, and commands | 1430 | Python |
| [jokemon/antiPM-Workflow](https://github.com/jokemon/antiPM-Workflow) | A collection of Antigravity workflows for Product Managers. (产品经理专属的 Antigravity 工作流合集) | 30 | N/A |
| [ChenZiHong-Gavin/weekly-vibe-coding](https://github.com/ChenZiHong-Gavin/weekly-vibe-coding) | 用提示词实现一百个idea | 28 | TypeScript |
| [crazyCrabs/opencode_goal](https://github.com/crazyCrabs/opencode_goal) | goal command of opencode | 2 | TypeScript |

### <span id="topic-workflow-knowledge-tools">Workflow-Knowledge-Tools (18)</span>

Obsidian、研究工作流、自动化、Git、CLI、编程语言与内容处理工具

| Project | Description | Stars | Language |
|---|---|---:|---|
| [tw93/Mole](https://github.com/tw93/Mole) | 🐹 Open-source Mac and PC cleaner. Keep your machine clean, light, and running like new. Fast CLI, plus native Mac and Windows apps. | 79625 | Shell |
| [psf/black](https://github.com/psf/black) | The uncompromising Python code formatter | 42387 | Python |
| [lbjlaq/Antigravity-Manager](https://github.com/lbjlaq/Antigravity-Manager) | Professional Antigravity Account Manager & Switcher. One-click seamless account switching for Antigravity Tools. Built with Tauri v2 + React (Rust).专业的 Antigrav | 35979 | Rust |
| [newsnext/newsnow](https://github.com/newsnext/newsnow) | Elegant reading of real-time and hottest news | 22867 | TypeScript |
| [githubnext/monaspace](https://github.com/githubnext/monaspace) | An innovative superfamily of fonts for code | 20016 | Shell |
| [rendercv/rendercv](https://github.com/rendercv/rendercv) | Resume builder for academics and engineers | 18205 | Python |
| [dreammis/social-auto-upload](https://github.com/dreammis/social-auto-upload) | 自动化上传视频到社交媒体：抖音、小红书、视频号、tiktok、youtube、bilibili | 17971 | Python |
| [iamgio/quarkdown](https://github.com/iamgio/quarkdown) | 🪐 Markdown with superpowers: from ideas to papers, presentations, websites, books, and knowledge bases. | 16871 | Kotlin |
| [VERT-sh/VERT](https://github.com/VERT-sh/VERT) | The next-generation file converter. Open source, fully local* and free forever. | 16506 | TypeScript |
| [funstory-ai/BabelDOC](https://github.com/funstory-ai/BabelDOC) | Yet Another Document Translator | 10040 | Rust |
| [Diorser/LiteMonitor](https://github.com/Diorser/LiteMonitor) | 一款轻量级、高度可定制的 Windows桌面和任务栏硬件性能监控工具，支持监测 CPU、GPU、内存、磁盘、网速、FPS 计数、插件扩展及内存清理。A lightweight, customizable hardware monitor for the Windows desktop & taskbar. Featur | 7219 | C# |
| [axtonliu/axton-obsidian-visual-skills](https://github.com/axtonliu/axton-obsidian-visual-skills) | Visual Skills Pack for Obsidian: generate Canvas, Excalidraw, and Mermaid diagrams from text with Claude Code — by Axton Liu (@axtonliu) | 3711 | N/A |
| [op7418/Youtube-clipper-skill](https://github.com/op7418/Youtube-clipper-skill) |  | 2473 | Python |
| [Lulzx/tinypdf](https://github.com/Lulzx/tinypdf) | Minimal PDF creation library. <400 LOC, zero dependencies, makes real PDFs. | 1930 | TypeScript |
| [OpenGithubs/github-daily-rank](https://github.com/OpenGithubs/github-daily-rank) | Github开源项目:每天📈飙升榜 top10,每天早上8:30更新 | 1397 | N/A |
| [PKM-er/awesome-obsidian-zh](https://github.com/PKM-er/awesome-obsidian-zh) | Obsidian 优秀中文插件、主题与资源 | 815 | Python |
| [zimya/zhihu_obsidian](https://github.com/zimya/zhihu_obsidian) | Zhihu on Obsidian \| 知乎 Obsidian 插件 | 291 | TypeScript |
| [simwy/Side-Markdown](https://github.com/simwy/Side-Markdown) | A sleek edge-mounted Markdown editor—accessible yet non-intrusive. Full support for headings, lists & code blocks, real-time rendering, and seamless full-screen | 4 | TypeScript |

### <span id="topic-personal-repositories">Personal-Repositories (7)</span>

nideyongbao 名下的个人代码、实验、训练、部署、环境与数据资产

| Project | Description | Stars | Language |
|---|---|---:|---|
| [nideyongbao/my-depoly](https://github.com/nideyongbao/my-depoly) |  | 1 | Python |
| [nideyongbao/my-train](https://github.com/nideyongbao/my-train) |  | 1 | Python |
| [nideyongbao/nvidia-gpu-baseline](https://github.com/nideyongbao/nvidia-gpu-baseline) |  | 1 | Python |
| [nideyongbao/llm-lab-v3-code](https://github.com/nideyongbao/llm-lab-v3-code) |  | 1 | Python |
| [nideyongbao/llm-lab-v3-datasets](https://github.com/nideyongbao/llm-lab-v3-datasets) |  | 1 | Python |
| [nideyongbao/llm-lab-v3-env](https://github.com/nideyongbao/llm-lab-v3-env) |  | 1 | Shell |
| [nideyongbao/LightRFT](https://github.com/nideyongbao/LightRFT) | LightRFT (Light Reinforcement Fine-Tuning) is an advanced reinforcement learning fine-tuning framework designed for Large Language Models (LLMs) and Vision-Lang | 1 | N/A |

## <span id="vault-theory-reproduction">Pillar-理论与复现 (21)</span>

论文、理论、数学、复现实验与 Benchmark 解读

### <span id="topic-theory-reproduction">Theory-Reproduction (21)</span>

数学与优化理论、论文实现、复现实验、Benchmark、教程与系统化资料

| Project | Description | Stars | Language |
|---|---|---:|---|
| [harvard-edge/cs249r_book](https://github.com/harvard-edge/cs249r_book) | Machine Learning Systems: Foundations, Scaling, Agentic AI, and Physical AI (Vols I–IV) • Harvard CS249r \| https://mlsysbook.ai | 30865 | Python |
| [WangRongsheng/awesome-LLM-resources](https://github.com/WangRongsheng/awesome-LLM-resources) | 🧑‍🚀 全世界最好的LLM资料总结（多模态生成、Agent、辅助编程、AI审稿、数据处理、模型训练、模型推理、o1 模型、MCP、小语言模型、视觉语言模型） \| Summary of the world's best LLM resources.  | 9240 | N/A |
| [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book) | 《深入理解 AI Infra：量化分析与系统设计》（李博杰 著）开源书稿：从硬件约束和模型架构出发，量化推导 LLM 推理与训练系统设计。含全书正文、PDF、配套计算工具与实验 | 9164 | Python |
| [itcharge/AlgoNote](https://github.com/itcharge/AlgoNote) | ⛽️「算法通关手册」：从零开始的「算法与数据结构」学习教程，200 道「算法面试热门题目」，1600+ 道「LeetCode 题目解析」，持续更新中！ | 7858 | Python |
| [zhaochenyang20/Awesome-ML-SYS-Tutorial](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial) | My learning notes for ML SYS. | 7809 | HTML |
| [xlite-dev/Awesome-LLM-Inference](https://github.com/xlite-dev/Awesome-LLM-Inference) | 📚A curated list of Awesome LLM/VLM Inference Papers with Codes: Flash-Attention, Paged-Attention, WINT8/4, Parallelism, etc.🎉 | 5644 | Python |
| [walkinglabs/hands-on-modern-rl](https://github.com/walkinglabs/hands-on-modern-rl) | 🚀 An open-source, hands-on curriculum bridging the gap from basic RL concepts to LLM alignment, RLVR, and advanced Agentic systems.  | 5184 | Jupyter Notebook |
| [changyeyu/LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized) | 🌟100+ 原创 LLM / RL 原理图📚，《大模型算法》作者巨献！💥（100+  LLM/RL Algorithm Maps ） | 5096 | Python |
| [ginobefun/BestBlogs](https://github.com/ginobefun/BestBlogs) | bestblogs.dev - 汇集顶级编程、人工智能、产品、科技文章，大语言模型摘要评分辅助阅读，探索编程和技术未来 | 4157 | TypeScript |
| [caomaolufei/AIInfraGuide](https://github.com/caomaolufei/AIInfraGuide) | AI Infra 全栈从0入门学习资料：https://caomaolufei.github.io/AIInfraGuide/ | 3798 | Astro |
| [wyf3/llm_related](https://github.com/wyf3/llm_related) | 复现大模型相关算法及一些学习记录 | 3576 | Python |
| [CoinCheung/pytorch-loss](https://github.com/CoinCheung/pytorch-loss) | label-smooth, amsoftmax, partial-fc, focal-loss, triplet-loss, lovasz-softmax. Maybe useful  | 2249 | Python |
| [thinkwee/AgentsMeetRL](https://github.com/thinkwee/AgentsMeetRL) | Awesome List for Agentic RL | 1928 | HTML |
| [jinbooooom/ai-infra-hpc](https://github.com/jinbooooom/ai-infra-hpc) | hpc 教程，包含集合通信(mpi、nccl)、cuda 编程、向量化 SIMD、RDMA 通信等 | 828 | Cuda |
| [datawhalechina/deep-learning-notes](https://github.com/datawhalechina/deep-learning-notes) | Personal deep learning study notes and tutorial-style notebooks | 771 | Python |
| [firechecking/CleanTransformer](https://github.com/firechecking/CleanTransformer) | an implementation of transformer, bert, gpt, and diffusion models for learning purposes | 157 | Python |
| [ChinmayK0607/heiretsu](https://github.com/ChinmayK0607/heiretsu) | minimal pytorch 4D parallelism | 74 | Python |
| [KylinC/Awesome-Awesome-LLM](https://github.com/KylinC/Awesome-Awesome-LLM) | awesome LLM papers！ 🚀 🚀 🚀 | 52 | N/A |
| [APRIL-AIGC/awesome-optimizer](https://github.com/APRIL-AIGC/awesome-optimizer) | Evolution of Optimization Methods: Algorithms, Scenarios, and Evaluations | 41 | Python |
| [thinking-machines-lab/tinkerbench](https://github.com/thinking-machines-lab/tinkerbench) | A benchmark that measures how well AI agents can fine-tune a model for a task using Tinker. | 39 | Python |
| [hanfang/chatgpt-usage-taxonomies](https://github.com/hanfang/chatgpt-usage-taxonomies) | Taxonomies and classification prompts from the 'How People Use ChatGPT' research paper (NBER Working Paper No. 34255) | 4 | N/A |

## <span id="vault-other">其他 (4)</span>

读完仍无法归入现有 6+3 分类的仓库

### <span id="topic-other">Other (4)</span>

不符合当前 AI 系统研究主题且无法可靠归入现有子类

| Project | Description | Stars | Language |
|---|---|---:|---|
| [TapXWorld/ChinaTextbook](https://github.com/TapXWorld/ChinaTextbook) | 所有小初高、大学PDF教材。 | 86397 | N/A |
| [Wei-Shaw/sub2api](https://github.com/Wei-Shaw/sub2api) | Sub2API 一站式开源中转服务，让 Claude、Openai 、Gemini、Grok订阅统一接入，支持拼车共享，更高效分摊成本，原生工具无缝使用。 | 48470 | Go |
| [GuoCoder/awesome-html-games](https://github.com/GuoCoder/awesome-html-games) | 一批AI生成的 HTML5 小游戏收藏，含离线归档、在线演示与源码链接。 | 31 | HTML |
| [codfish-zz/cn-trader](https://github.com/codfish-zz/cn-trader) | Python back testing system for trading strategies, based on backtrader and AkShare, customized for China market. | 30 | Python |
