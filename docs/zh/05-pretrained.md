# 5. 载入预训练权重

代码：[`minllm/pretrained.py`](../../minllm/pretrained.py)、[`minllm/chat.py`](../../minllm/chat.py) · 脚本：[`scripts/download_qwen.py`](../../scripts/download_qwen.py)、[`scripts/chat.py`](../../scripts/chat.py)、[`scripts/make_reference.py`](../../scripts/make_reference.py) · 测试：[`tests/test_pretrained.py`](../../tests/test_pretrained.py)

第 3 阶段的模型会写儿童故事，除此之外什么也不会。问它法国的首都是哪里，它会写起一位好奇的船长，说他发现了一个大红球。后面的阶段要让模型在具体任务上做得更好，为此需要一个已经懂些东西的模型。在笔记本电脑上训练这样的模型，远远做不到；下载一个，只要一分钟。

这一阶段把 Qwen2.5-0.5B-Instruct 载入第 2 阶段的模型代码，它是一个有 4.94 亿参数的公开模型。然后用测试把它的输出与参考实现的输出相比，参考实现就是 Hugging Face transformers 这个库。到最后，这个模型会在终端里回答问题。

## 公开发布的模型就是三个文件

![公开发布的模型的三个文件，以及每个文件在本仓库里变成什么](figures/pretrained-files.svg)

**配置**给出第 2 阶段称为 `Config` 的那些数。Qwen 的这些数列在那篇笔记的表里：24 层，宽度 896，14 个查询头共用 2 个 KV 头，词表有 151,936 个 token。

**权重**存成 safetensors 格式，这种格式非常简单：先是 8 个字节，给出文件头的长度；接着是 JSON 格式的文件头；然后是原始数值。文件头为每个张量写明它的类型、形状，以及哪些字节属于它。`read_safetensors` 共十几行。在它之前用的是 Python 的 pickle，而 pickle 文件在载入时可以运行任意代码，这种格式就是为此设计的。safetensors 文件里只有数据。

**分词器**是字节级 BPE，也就是第 1 阶段的算法。它存在两个小文件里，一个是词表，一个是合并规则列表，这里合起来算作一个。

## 装入权重

`load_model` 按配置构建一个 `Transformer`，再用文件里的张量把它填满。有两处需要协调。

一是名字不同。文件把一个张量叫作 `model.layers.0.self_attn.q_proj.weight`，本仓库则叫它 `layers.0.attn.q_proj.weight`。`to_minllm` 负责转换：去掉一个前缀，再做四处替换。

二是架构有一处细节不同。在 Qwen2.5 中，算出查询、键和值的那几层，还会给结果加上一个偏置，也就是一个学出来的向量。为此 `Config` 多了一个字段 `qkv_bias`，`Attention` 改了三行。其余的一切本来就一致，因为第 2 阶段就是照这个模型系列的样式写的：RMSNorm、旋转位置编码的约定、SwiGLU、分组查询注意力，以及与嵌入共享的输出层。

`load_state_dict` 是严格的：缺少张量、多出张量或者张量形状不对，都会报错。这是第一道检查。全部 290 个张量都找到了自己的位置。

按参数量算，这个模型的 64% 是 MLP，9% 是注意力，28% 是嵌入表（四舍五入）。151,936 个 token 的词表要花掉 136M 参数。词表这么大，训练时输出层的代价也很高，见下文讲内存的一节。

## 装入分词器

算法就是第 1 阶段的算法。不同之处只在一些具体的约定上：

- **token id。** 在这里训练的分词器，把字节编号为 0 到 255，合并规则从 256 往上编号。Qwen 的词表有自己的编号：字节 `!` 是 token 0，空格是 token 220。所以 `Tokenizer` 这个类现在以 256 个字节各自的 id 作为参数。它按合并规则在列表中的先后次序来使用它们，不再按 id 的大小。
- **文件格式。** 词表文件必须把每个 token 都写成文本，包括那些本身不是合法文本的 token，例如半个汉字。它沿用 GPT-2 的约定，把 256 个字节各写成一个可打印字符：空格写成 `Ġ`，换行写成 `Ċ`。`gpt2_alphabet` 重建这个映射。
- **切分。** 合并之前，先用一个模式把文本切成小段。Qwen 的模式把数字切成单个数位，而第 1 阶段的模式最多把三个数位放在一起。所以 `1234` 是四个 token。
- **规范化。** 文本先转成 Unicode 的 NFC 形式，这样，以单个字符输入的 `é`，和由 `e` 加上重音符号输入的同一个字母，会得到相同的 token。
- **特殊 token。** 一共 22 个，其中有第 1 阶段以同样的名字预留的 `<|endoftext|>`、`<|im_start|>` 和 `<|im_end|>`。

这个词表的大小有三个数，三个都对。字节加上合并规则，是 151,643 个 token。再加上 22 个特殊 token，分词器认识 151,665 个。模型的嵌入表有 151,936 行：最后 271 行是备用的，分词器从不产生它们。

## 对话格式

Qwen 和故事模型一样，是预测下一个 token 的模型。它之所以是对话模型，是因为它在用一种固定格式写成的对话上训练过，这种格式叫 ChatML：

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

在这段前缀之后，最可能的续写是一个回答。模型以 `<|im_end|>` 结束回答，生成就在那里停止。`minllm/chat.py` 中的 `render` 把一串消息写成这种格式。模型本身没有什么对话接口，它只是读入文本，再往下写。

`chat.encode` 把一段对话转成 token id，只有它自己写入的标记才变成控制 token。消息的内容要经过 `encode_ordinary`，也就是第 1 阶段为不可信的文本构建的那个函数。否则，用户可以打出 `<|im_end|>`，然后冒充系统接着写下去。`test_chat_encoding` 测试的正是这种情况。

## 是同一个模型吗

载入时不报错，并不能证明模型算得对。旋转位置编码用错了约定，或者某个很小的常数加错了地方，模型可能仍然写得出流畅的文本，只是写得更差。所以下表的每项测试都拿一种输出与参考实现 Hugging Face transformers 相比：

| 测试 | 必须一致的内容 |
|---|---|
| `test_chat_format_matches_reference` | 按格式写出的对话，逐个字符一致 |
| `test_chat_encoding` | 对话的 token id |
| `test_tokenizer_matches_reference` | 14 段文本的 token id：英语、代码、中文、日语、韩语、表情符号、带重音符号的字母、特殊 token |
| `test_logits_match_reference` | 最可能的十个下一个 token 及其 logit，相差在 0.001 以内；以及每个位置上的一个 logit |
| `test_generation_matches_reference` | 贪心解码（每次都取最可能的 token）生成的 32 个 token，逐个相同 |

参考输出由 `scripts/make_reference.py` 记录一次，保存在 `tests/fixtures/qwen.json` 中。transformers 不是本仓库的依赖：`uv run --with transformers` 只为这一条命令安装它。需要那 1 GB 权重的测试，在没有下载权重时会跳过。

## 运行

```sh
uv run scripts/download_qwen.py     # 1 GB
uv run pytest tests/test_pretrained.py
uv run scripts/chat.py
```

```
> My name is Ada. Remember it.
Hello Ada! How can I assist you today?

> What is my name?
Your name is Ada.
```

模型没有记忆。每一轮，脚本都把整段对话重新发送一遍。

这么大的模型，能力参差不齐。下表每行是一个问题，设 `--temperature 0`，所以每次的回答都一样：

| 提示词 | 回答 | |
|---|---|---|
| “What is the capital of France? Answer in one sentence.” | “The capital of France is Paris.” | 对 |
| “What is 17 * 23? Give only the number.” | 391 | 对 |
| “What is 48 + 76 - 19? Give only the number.” | 95 | 错，应为 105 |

后面各阶段需要的正是这样的任务：模型有时做对，有时做错。第 7 阶段测量它做对的频率，第 9 阶段则用它自己的回答是对是错来训练它。

## 笔记本电脑上的速度与内存

![0.5B 模型：缓存带来的加速随提示词长度的变化，以及吞吐量随批大小的变化](figures/pretrained-generation.svg)

第 4 阶段的缓存保留前面各个 token 的键和值，这样每个新 token 只需要一次很短的前向计算。在那里，对小模型的单个序列，缓存在 GPU 上毫无作用。这个模型的参数是小模型的 35 倍，提示词很短时，单个序列仍然没有收益。一次经过 24 层的前向计算，在做任何计算之前就有约 10 ms 的开销。提示词长了，缓存才见效。提示词有 512 个 token 时，它快 2.6 倍；有 2,048 个 token 时快 12 倍；对 16 个各有 512 个 token 的序列，快 22 倍。单个序列每秒生成约 95 个 token，128 个序列的批每秒生成 3,100 个。

![0.5B 模型训练步的每秒 token 数，以及占用的内存](figures/pretrained-speed.svg)

打开第 3 阶段的两个开关，也就是 bfloat16 autocast 和 `torch.compile`，一个训练步每秒处理 4,000 个 token。小模型是 100,000 个。这就是后面各阶段的预算：在一百个简短的回答上走一步，要几秒钟。

内存是更紧的限制。在 2,048 个 token 上走一步，要用 15 到 21 GB。其中权重连同它们的梯度和优化器状态占 8 GB。其余的很大一部分来自输出层，它为每个位置给出 151,936 个 logit。整个一步的 logit 用 32 位数存放就是 1.2 GB，而计算损失的过程中还会有好几份副本。后面的阶段只在需要的位置上计算损失。

Apple 的 GPU 与机器的其余部分共用内存，所以太大的一步不会失败。系统会把其他程序的内存搬到磁盘上，这叫换页，于是一切都慢下来。为了避免这种情况，`pick_device` 把进程能用的内存限制在系统为 GPU 推荐值的一半，在有 64 GB 内存的机器上是 26 GB。这样，太大的批会引发内存不足错误。环境变量 `MINLLM_MEMORY_FRACTION` 可以改变这个上限。

## 练习

1. 故意把模型弄坏：把 `norm_eps` 改成 `1e-5`，或者把 `rope_theta` 改成 10,000。和它对话，然后运行测试。没有测试的话，这两处错误中你会发现哪一处？
2. 用 bfloat16 而不是 32 位浮点数载入权重，比较 logit。差别有多大？贪心解码生成的 32 个 token 是否仍然一致？
3. Qwen3-0.6B 与 Qwen2.5 有三处不同。查询、键和值的投影上没有偏置。头的宽度单独设定，不由 `dim / n_heads` 决定。在做点积之前，先对查询和键做归一化。把后两处加为 `Config` 的字段，在 `load_model` 中从它的配置里读出全部三处，然后载入它。
4. 嵌入表占参数的 28%。在第 3 阶段的模型中，这个比例是 11%。如果这个模型用 4,096 个 token 的词表，比例会是多少？
5. 在 `scripts/chat.py` 中把 `chat.encode` 换成 `tok.encode(chat.render(...))`，再写一条以系统口吻说话的用户消息。模型会服从它吗？

## 实践中

transformers 中的 `AutoModelForCausalLM.from_pretrained` 和 `AutoTokenizer.from_pretrained`，做的就是这里 `load_model` 和 `load_tokenizer` 做的事。它们支持的架构多得多，文件从 Hugging Face Hub 获取。公开发布的权重，现在大多用 safetensors 而不是 pickle 存放。要在小机器上做推理，权重会转换成 llama.cpp 的格式 GGUF，其中的数通常经过量化，也就是每个只用几位来存。

平时很少需要自己动手载入模型。但做过一次就知道：模型是一组矩阵，加上一条把它们相乘的规则。

## 参考文献

- Qwen Team（2024），《[Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)》。这里载入的模型所属系列的技术报告。
- Qwen Team（2024），《[Qwen2.5-LLM: Extending the boundary of LLMs](https://qwenlm.github.io/blog/qwen2.5-llm/)》。发布这个系列的博客文章，列出了每种规模的模型公布的基准结果。
- Qwen Team（2024），[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)。这一阶段下载并拆开的那些文件。
- Hugging Face，[safetensors](https://github.com/huggingface/safetensors)。这一阶段手工读取的权重文件格式：一个 JSON 文件头，加上原始的张量。
- Wolf 等（2019），《[HuggingFace's Transformers: State-of-the-art Natural Language Processing](https://arxiv.org/abs/1910.03771)》。即 transformers 库，这一阶段的测试拿它的实现来对照。
- Radford 等（2019），《[Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)》，OpenAI。即 GPT-2。Qwen 的分词器沿用了它在词表文件中书写字节的办法。
