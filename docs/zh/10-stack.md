# 10. 导出与常用工具库

代码：[`minllm/export.py`](../../minllm/export.py) · 脚本：[`scripts/export.py`](../../scripts/export.py)、[`scripts/check_export.py`](../../scripts/check_export.py)、[`scripts/serve.py`](../../scripts/serve.py)

前面九个阶段把一切都亲手写了一遍，为的是看清它怎样运作。实际工作中，人们用的是共同的库。这一阶段把本仓库的模型写成这些库读取的文件格式。其中一个库随后载入我们的故事模型，写出与我们自己的代码相同的故事，速度是四倍。这一阶段还让别的程序能通过一个网络地址调用模型。最后有一张表，为每个阶段列出实际使用的工具。

## 导出

第 5 阶段读取了一个公开模型的文件。导出就是写出这样的文件。文件里的名字取自 Hugging Face 的 `transformers`，其他工具大多跟着这个库走。`scripts/export.py` 写出一个目录，其中有：

- **`model.safetensors`**，即权重，这种文件格式只存放带名字的数组。LoRA 适配器是第 6 阶段加上的小矩阵，先把它们加进各自的权重里，得到的就是一个普通的模型。
- **`config.json`**，即模型的形状：各项尺寸和架构的名字。第 2 阶段的架构在那里叫 `LlamaForCausalLM`。查询、键和值的投影上带偏置时，它叫 `Qwen2ForCausalLM`。所以在别的工具看来，第 3 阶段训练的模型是一个很小的 Llama。（用专家代替 MLP 时，它是 `MixtralForCausalLM`：见 [2a](02a-moe.md)。）
- **`tokenizer.json`**，第 1 阶段的分词器，写成 Hugging Face 的 `tokenizers` 库的格式，合并规则和切分模式都不变。旁边的 `tokenizer_config.json` 把对话格式存成一个模板。

微调过的 Qwen，分词器和配置从下载的文件原样复制，只有权重是新的。

下面的命令需要[第 6 阶段](06-finetuning.md)的 `out/sft-words` 和 `out/sft-gsm8k-lora`：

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

这项检查用 `transformers` 载入导出的目录，并与本仓库自己的代码比较。logits 是模型给下一个 token 的原始分数，两边只差一点舍入。和第 5 阶段一样，`transformers` 只为这一条命令安装，不是依赖。

微调过的 0.5B 模型以同样的方式导出。35 MB 的 LoRA 适配器加进权重，得到一个 2.0 GB 的完整模型，用 32 位浮点数存储：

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

**MLX** 是 Apple 为自家芯片写的计算库，它原样运行导出的目录：

```sh
uv run --with mlx-lm python -m mlx_lm generate --model out/export/sft-words \
    --prompt "Write a short story using these words: garden, kitten." --temp 0
```

```
Once upon a time, there was a little kitten named Fluffy. Fluffy was a very
happy kitten. She loved to play in the garden with her friends. […]
Generation: 100 tokens, 1853.896 tokens-per-sec
```

这与本仓库在温度为 0 时写出的故事，逐个 token 相同。它写得更快：单个序列每秒 1,854 个 token，第 4 阶段是 461 个。（用的是 mlx-lm 0.32，按默认写 100 个 token。）一个原因是，mlx-lm 在读回上一个 token 之前，就把下一步交给 GPU，所以 GPU 不必等 Python。这一点能解释多少差距，没有测量。各项检查的输出和 MLX 的输出都保存在 `runs/export/` 中。

还有两个程序可以使用导出的目录，这里都没有试：

- **vLLM** 是同时应付许多请求的服务器。在配有 NVIDIA GPU 的 Linux 机器上，`vllm serve out/export/sft-words` 就为这个目录提供服务。在 macOS 上，vLLM 本身只能在 CPU 上运行，而且要用从源码构建的实验性版本。另有一个单独的插件 vllm-metal，通过 MLX 使用 Apple 的 GPU。
- **llama.cpp** 在普通电脑上运行模型。它需要再转换一次，用它仓库里的 `convert_hf_to_gguf.py` 脚本，转成它自己的 GGUF 文件。

在笔记本电脑上运行的模型，常以每个权重 4 到 8 位存储。支线 [10a](10a-quantization.md) 写出这样的文件，并在 MLX 中运行它。

## 服务

别的程序可以通过 HTTP 接口使用模型：向一个网络地址发出请求，再收到回答。许多程序用的是同一种接口，即 OpenAI 的 chat completions。`scripts/serve.py` 用 130 行实现了它，HTTP 服务器用的是 Python 标准库里的：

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

每个 `data` 行带来回答的下一小段。OpenAI 接口的客户端库都可以用在这个服务器上。

同时到达的请求放在一批里回答，因为第 4 阶段测到，往批里再加一个序列，几乎不增加代价。请求在两步之间加入运行中的批，回答结束时离开。这就是连续批处理，支线 [4c](04c-continuous-batching.md) 构建并测量了它。

vLLM 这样的生产环境服务器，在同一个循环周围还加了更多东西。KV 缓存存的是前面各个 token 的键和值，它把 KV 缓存分成小块存放，所以不用为永远不会写出的文本预留内存。这叫做分页注意力。几个请求的提示词开头相同时，它们共用那一部分缓存。

## 对照表

每行是一个阶段或一条支线，列出这里用的文件和实践中用的工具。右边一列的核函数（kernel），是为 GPU 写的一段计算程序：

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

这些库更快，支持的模型更多，还有多年来修掉的错误。大多数行里，中心的那段计算就是这里写的那一段。

大模型的强化学习，组织方式不同。在本仓库里，采样和训练发生在同一个进程里，用的是同一份权重。在 verl 这样的框架里，它们是两个分开的系统。vLLM 这样的推理引擎采样回答，训练器更新模型。每一步都要在两者之间传送权重和样本。

## 练习

1. 导出第 3 阶段的模型（`--model out/base`），用 `mlx_lm` 生成一个故事。它没有受过对话训练：你得给它什么样的提示词？
2. 用一个 OpenAI 客户端库连接 `scripts/serve.py`，通过它和 Qwen 对话。
3. 用 `--slots 16` 启动服务器，这个数是它同时回答的请求数，再同时发去 32 个请求。然后换成 `--slots 1` 再做一次。两种情况下，最后一个请求各要等多久才得到第一个 token？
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
