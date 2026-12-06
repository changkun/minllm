# 10. 导出与常用工具库

代码：[`minllm/export.py`](../../minllm/export.py) · 脚本：[`scripts/export.py`](../../scripts/export.py)、[`scripts/check_export.py`](../../scripts/check_export.py)、[`scripts/serve.py`](../../scripts/serve.py)

前面九个阶段把一切都亲手写了一遍，为的是看清它怎样运作。没有人这样做产品。这一阶段把这两个世界连接起来：它把本仓库的模型写成其他工具读取的格式，在这些工具里运行它们，并为每个阶段指出业内做这件事所用的库。

## 导出

第 5 阶段把一个公开发布的模型拆成了三个文件。导出是反过来走同一步。`scripts/export.py` 写出一个目录，其中有：

- **`model.safetensors`**，以参考实现的名字存放的权重。LoRA 适配器先合并进各自的矩阵，所以得到的是一个普通的模型。
- **`config.json`**，用参考实现的用语写出的模型形状。第 2 阶段的架构在那里有名字：不带偏置时，它是 `LlamaForCausalLM`；查询、键和值的投影上带偏置时，它是 `Qwen2ForCausalLM`。第 3 阶段从零训练的模型，在其他所有工具看来，是一个很小的 Llama。（用专家代替 MLP 时，它是 `MixtralForCausalLM`：见 [2a](02a-moe.md)。）
- **`tokenizer.json`**，第 1 阶段的分词器，写成 Hugging Face 的 `tokenizers` 库的格式：同样的合并规则，同样的切分模式，字节按 GPT-2 的字母表书写。还有 `tokenizer_config.json`，它把对话格式存成一个模板。

微调过的 Qwen，分词器和配置从下载的文件原样复制，只有权重是新的。

```sh
uv run scripts/export.py --model out/sft-words
uv run --with transformers scripts/check_export.py --model out/sft-words
```

```
tokenizer: identical ids on 3 texts
chat template: identical prompt
logits: largest difference 1.18e-05 over 102,400 values
generation: identical for 24 tokens: 'Once upon a time, there was a little kitten named Fluffy. […]'
```

这项检查用 Hugging Face transformers 载入导出的目录，并与本仓库自己的代码比较。和第 5 阶段一样，transformers 只为这一条命令安装，不是依赖。

微调过的 0.5B 模型以同样的方式导出。它的适配器合并进权重，于是 35 MB 的 LoRA 变成一个 2.0 GB 的完整模型，用 32 位浮点数存储：

```sh
uv run scripts/export.py --model out/sft-gsm8k-lora
uv run --with transformers scripts/check_export.py --model out/sft-gsm8k-lora
```

```
tokenizer: identical ids on 3 texts
chat template: identical prompt
logits: largest difference 1.81e-04 over 4,710,016 values
generation: identical for 24 tokens: 'The kitten curled up on the windowsill, its fur a soft, golden brown. […]'
```

## 在别处运行

**MLX** 是 Apple 的数组框架，它原样运行导出的目录：

```sh
uv run --with mlx-lm python -m mlx_lm generate --model out/export/sft-words \
    --prompt "Write a short story using these words: garden, kitten." --temp 0
```

```
Once upon a time, there was a little kitten named Fluffy. Fluffy was a very
happy kitten. She loved to play in the garden with her friends. […]
Generation: 100 tokens, 1853.896 tokens-per-sec
```

这与本仓库的采样器在温度为 0 时写出的故事，逐个 token 相同。它写得更快：mlx-lm 0.32 按默认写 100 个 token 时，单个序列每秒 1,854 个 token，第 4 阶段是 460 个。mlx_lm 在读回上一步的 token 之前，就把下一个解码步交给 GPU，所以 GPU 不必等 Python；这一点能解释多少差距，这里没有测量。这一节的检查输出和 MLX 的输出都保存在 `runs/export/` 中。

**vLLM** 在配有 NVIDIA GPU 的 Linux 机器上，用 `vllm serve out/export/sft-words` 为同一个目录提供服务。在 macOS 上，vLLM 本身只能在 CPU 上运行，而且要用一个从源码构建的实验性版本，所以这里没有试。针对 Apple 的 GPU，另有一个单独的插件 vllm-metal，它让 vLLM 运行在 MLX 之上；这个也没有试。**llama.cpp** 还需要再转换一次，用它仓库里的 `convert_hf_to_gguf.py` 脚本，把这种格式转成它自己的 GGUF 文件。这一步这里同样没有试。

在本地运行的模型，通常以每个权重 4 到 8 位存储。支线 [10a](10a-quantization.md) 写出这样的文件，并在 MLX 中运行它。

## 服务

模型要放在 HTTP 接口后面，才能为别的程序所用，而人人都用的那一种接口是 OpenAI 的 chat completions。`scripts/serve.py` 在标准库的 HTTP 服务器上用 130 行实现了它：

```sh
uv run scripts/serve.py --model out/sft-words
curl localhost:8000/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Write a short story using these words: garden, kitten."}],
  "stream": true}'
```

```
data: {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "Once"}}], …}
data: {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": " upon"}}], …}
data: [DONE]
```

任何 OpenAI 接口的客户端库，都可以把地址指向它。

同时到达的请求放在一起回答，因为第 4 阶段测到，往批里再加一个序列，几乎不增加代价。它们在两个解码步之间加入运行中的批，结束时离开：这就是连续批处理，支线 [4c](04c-continuous-batching.md) 构建并测量了它。vLLM 这样的生产环境服务器，在同一个循环周围还加了更多东西。它按内存块分配 KV 缓存，这样就不用为永远不会写出的文本预留内存（分页注意力），并且复用几个请求共有的提示词前缀的缓存。

## 对照表

| 阶段 | 本仓库 | 实践中 |
|---|---|---|
| 1 分词器 | `tokenizer.py` | `tokenizers`、`tiktoken`、SentencePiece |
| 2 模型 | `model.py` | `transformers` 的模型类 |
| 2a 混合专家 | `model.py` 中的 `MoE` | `transformers` 的 Mixtral、Qwen3-MoE 和 DeepSeek 模型类；训练框架中为专家准备的分组核函数 |
| 2b 延长上下文 | `model.py` 中的 `rope_table`、`context.py` | 在长文本上继续预训练，配更大的 theta 或 YaRN；FlashAttention 核函数；“大海捞针”测试 |
| 2c 多头潜在注意力 | `model.py` 中的 `LatentAttention` | `transformers` 的 DeepSeek 模型类；vLLM 和 SGLang 中 FlashMLA 的解码核函数 |
| 3 预训练 | `scripts/train.py` | 跨许多块 GPU 的自定义循环，用 `accelerate` 或纯 PyTorch；数据用 `datasets` |
| 3a 知识蒸馏 | `distill.py`、`train.py --teacher` | 自定义循环里的一项蒸馏损失；更常见的做法，是在更大的模型写出的文本上微调 |
| 3b 清洗网页数据 | `prepare.py`、`scripts/prepare_data.py` | 用 trafilatura 提取文本，用 fastText 识别语言，再加质量分类器；过滤规则用训练来检验，如 FineWeb 和 DataComp-LM |
| 3c 缩放定律 | `scaling.py`、`scripts/scaling.py` | 先在小规模运行上拟合定律，再做大规模运行；µP，使学习率在宽度改变后仍可沿用 |
| 4 推理 | `inference.py` | vLLM、SGLang、llama.cpp、MLX |
| 4a 结构化输出 | `constrain.py`、`automaton.py`、`schema.py` | Outlines、XGrammar、llama.cpp 的 GBNF 文法；vLLM 和 SGLang 中的约束解码 |
| 4b 投机解码 | `speculative.py` | vLLM、SGLang、TensorRT-LLM、llama.cpp；Medusa 和 EAGLE 建在模型内部的草稿 |
| 4c 连续批处理 | `batching.py`、`scripts/serve.py` | vLLM、SGLang、TensorRT-LLM 和 TGI 的调度器，缓存按页分配 |
| 5 载入预训练权重 | `pretrained.py` | `from_pretrained`、Hugging Face Hub、`safetensors` |
| 6 微调 | `scripts/finetune.py`、`lora.py` | `peft`、`trl` 的 `SFTTrainer`、Unsloth |
| 6a 工具调用 | `tools.py`、`scripts/evaluate_tools.py` | 每个模型系列自己的调用格式，由服务软件转换成开发者接口的 `tools` 和 `tool_calls` |
| 7 评估 | `evaluate.py`、`tasks.py` | `lm-evaluation-harness`、Inspect |
| 7a 多项选择题 | `choice.py`、`scripts/evaluate_choice.py` | `lm-evaluation-harness` 和它的 `loglikelihood` 请求 |
| 7b 让模型当裁判 | `judge.py`、`scripts/judge.py` | 由大模型当裁判，如 MT-Bench、AlpacaEval 和 Arena-Hard |
| 8 RLHF | `reward.py`、`scripts/ppo.py`、`scripts/dpo.py` | `trl`（`DPOTrainer`、奖励建模）、OpenRLHF |
| 8a 安全与拒答 | `safety.py`、`scripts/evaluate_safety.py`、`scripts/make_refusals.py` | 微调数据和偏好数据中的拒答；用 XSTest 检查是否拒答过多 |
| 8b 用 DPO 训练解题 | `dpo.py`、`scripts/make_preferences.py --task gsm8k` | 用 `trl` 的 `DPOTrainer`，在由程序检查过的模型自己的回答上训练，如 Qwen2.5 的离线训练，之后再做在线强化学习 |
| 9 RLVR | `rl.py`、`scripts/grpo.py` | verl、OpenRLHF、`trl` 的 `GRPOTrainer` |
| 9a 自训练 | `selftrain.py`、`scripts/self_train.py` | 没有专门的库：一个用来采样的推理引擎、一个过滤器，再加第 6 阶段的微调 |
| 9b 带工具的强化学习 | `tools.py` 中的 `rollout`、`scripts/grpo.py --task gsm8k-tools` | rollout 期间工具在沙箱中运行，它们的输出用掩码排除在损失之外（Search-R1、ReTool） |
| 9c 推理模型 | `reasoning.py`、`scripts/test_time.py`、`scripts/make_traces.py` | DeepSeek-R1 的配方：长思维链，在检查过的答案上做强化学习，再从它的思考蒸馏出小模型 |
| 10 服务 | `scripts/serve.py` | vLLM，一个与 OpenAI 兼容的接口 |
| 10a 量化 | `quantize.py` | llama.cpp 的 GGUF 文件、`mlx_lm.convert -q`、bitsandbytes；GPTQ 和 AWQ 用于更聪明的舍入 |

这些库增加的是规模、覆盖面，以及多年来修掉的错误。它们没有增加想法：每一行里，它们算的就是左边那一列算的东西。

在读一个强化学习框架之前，有一处规模带来的差别值得先知道。在本仓库里，采样和训练发生在同一个进程里，用的是同一份权重。规模大了，它们是两个分开的系统。vLLM 这样的推理引擎生成 rollout，训练器使用它们，而大部分工程都花在两者之间传送权重和样本上。

## 练习

1. 导出第 3 阶段的模型（`--model out/base`），用 `mlx_lm` 生成一个故事。它没有受过对话训练：你得给它什么样的提示词？
2. 把一个 OpenAI 客户端库指向 `scripts/serve.py`，通过它和 Qwen 对话。
3. 分别用 `--slots 16` 和 `--slots 1` 启动服务器，同时向它发送 32 个请求。两种情况下，最后一个请求各要等多久才得到第一个 token？
4. 改动 `config_json` 的一行，让导出出错，但仍然能载入：改 `rope_theta`，或者改 `rms_norm_eps`。`check_export.py` 的哪一行会发现它？

## 参考文献

- Wolf 等（2019），《[HuggingFace's Transformers: State-of-the-art Natural Language Processing](https://arxiv.org/abs/1910.03771)》。即 transformers 库：各种参考实现，以及模型目录的布局。
- Hugging Face，[safetensors](https://github.com/huggingface/safetensors)。存放权重的文件格式。
- Kwon 等（2023），《[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)》。即推理服务器 vLLM。
- Yu 等（2022），《[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)》，OSDI。讲的是连续批处理。
- Apple，[mlx-lm](https://github.com/ml-explore/mlx-lm)。MLX 上的语言模型，导出的目录就由它运行。
- Gerganov 等，[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)。llama.cpp 的文件格式。
- OpenAI，《[Chat completions API reference](https://platform.openai.com/docs/api-reference/chat)》。`scripts/serve.py` 所实现的 HTTP 接口。
- Hugging Face，[trl](https://github.com/huggingface/trl)。后训练各阶段所用的训练器。
