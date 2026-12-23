# 2. 模型

代码：[`minllm/model.py`](../../minllm/model.py) · 测试：[`tests/test_model.py`](../../tests/test_model.py)

模型读入一串 token id，在每个位置上，给每个可能的下一个 token 一个概率。读到 `"Once upon a"` 之后，训练好的模型给 `" time"` 的概率超过 99%。训练调整模型的权重，也就是它用来计算的那些数，让实际跟在后面的 token 得到高概率。生成文本时，从这个分布中抽取一个 token，叫作采样（sampling）；把它接在序列末尾，再让模型算一次。这一步搭建模型。它的权重还是随机数，所以能看的是它的结构和大小。

## 按形状看前向计算

记 `B` 为批大小，`T` 为序列长度，`dim` 为宽度，`V` 为词表大小：

```
idx                      (B, T)         一串 token id
embed(idx)               (B, T, dim)    每个 token 一个可学习的向量
N x Block                (B, T, dim)    每个块把结果加到残差流上
norm                     (B, T, dim)
lm_head                  (B, T, V)      每个可能的下一个 token 的得分（logit）
```

![模型：嵌入、残差流上的八个块，以及输出层](figures/model-architecture.svg)

张量在各个块（block）之间依次流过，形状始终是 `(B, T, dim)`。这个张量就是**残差流**（residual stream）。块从不替换它：块读取它经过归一化的副本，做一些计算，再把结果加回去。一个块有两部分：注意力（attention），以及一个两层的小网络，即 MLP（多层感知机）：

```python
x = x + self.attn(self.attn_norm(x), cos, sin)   # token 之间交换信息
x = x + self.mlp(self.mlp_norm(x))               # 每个 token 单独处理
```

只有在注意力中，各个位置之间才相互作用。其余部分都分别作用在每个 token 的向量上，彼此独立。

## 注意力

模型从每个 token 的向量算出另外三个向量：查询（query）、键（key）和值（value）。一个 token 的查询与另一个 token 的键之间的得分，表示前者想从后者读取多少。softmax 把一个 token 的各个得分变成权重：都是正数，加起来等于 1。输出就是各个值按这些权重的加权平均：

```
weights = softmax(q kᵀ / sqrt(head_dim) + mask)      (T, T)，每行之和为 1
out     = weights v
```

掩码（mask）在对角线以上取负无穷，所以每个 token 只能读取它自己和在它之前的 token。这让模型成为**因果**（causal）模型，训练也依赖这一点。对 `T` 个 token 做一次前向计算（forward pass），就得到 `T` 个预测，每个预测都是在看不到自己答案的情况下做出的。`test_causal` 改动一个 token，确认它之前的预测一个都没有变，以此检查这一点。

这个计算分成 `n_heads` 份相互独立地进行，每一份叫一个注意力头（attention head）。每个头作用在宽度为 `head_dim = dim / n_heads` 的切片上。不同的头可以关注不同的东西。下面是下一阶段训练好的模型中的两个头，作用在同一个句子上：

![训练好的模型中两个头在一句话上的注意力权重](figures/model-attention.svg)

没有人告诉这些头该做什么。（层和头的编号都从 0 开始。）在层 1 的头 2 中，`"She"` 这个词把 96% 的注意力放在 `"Lily"` 上，`"her"` 则回头看 `"Lily"` 和 `"girl"`。在这句话里，这个头找出了代词指的是谁。层 5 的头 5 往往看紧挨在前面的那个 token。这两种模式都是在预测下一个 token 的训练中形成的。（`scripts/dump_attention.py` 提取这些权重。）

为了速度，`Attention.forward` 调用 PyTorch 的 `scaled_dot_product_attention`。`test_attention_matches_the_formula` 用显式的循环把同样的计算逐步写出来，检查两者结果一致。

## GPT-2 之后的变化

nanoGPT 是 Karpathy 写的一套小巧、读者很多的训练代码，它实现的模型是 GPT-2（2019 年）。2023 年以来发布的公开模型，大多对 GPT-2 的块做了四处共同的改动，这个模型四处都有。

**用 RMSNorm 代替 LayerNorm。** 两者都是让向量中的数保持稳定的大小。LayerNorm 先减去均值、除以标准差，再乘以可学习的增益（gain）、加上偏置。RMSNorm 只保留缩放这一步：除以均方根（root mean square），再乘以增益。它的计算更省，而后来发现，去掉的那些部分并不重要。和 GPT-2 一样，归一化作用在每个子层（sublayer，即注意力或 MLP）的输入上，残差流本身不动。

**用旋转位置编码（rotary position embeddings，RoPE）代替可学习的位置嵌入。** 上面写出的注意力几乎看不出顺序：一个 token 所读取的那些 token，不论怎样重新排列，它算出的输出都不变。GPT-2 的办法是给每个位置配上可学习的向量，加到嵌入上，这让模型受限于训练中见过的那些位置。RoPE 则在做点积之前，把每个查询和键旋转一个角度，角度与它的位置成正比。把两个向量分别旋转 `m` 和 `n`，它们点积的变化只取决于 `m - n`。所以得分取决于两个 token 之间的*距离*，与它们各自在哪里无关。旋转作用在成对的维度上，每一对有自己的转速。最快的一对每个 token 转 1 弧度，最慢的约转 `1/theta` 弧度。`test_rope_is_relative` 检查这一性质：位置 5 与位置 2 之间的得分，等于位置 45 与位置 42 之间的得分。支线 [2b](02b-context.md) 让模型读到超出训练窗口的地方，在那里，转得慢的维度对会转到它从未见过的角度。

**用 SwiGLU 代替 GELU MLP。** 经典的 MLP 是 `down(act(up(x)))`：把向量变宽，经过一个非线性函数（例如 GELU），再变窄。SwiGLU 把向量变宽两次，让其中一份逐个数地缩放另一份：`down(silu(gate(x)) * up(x))`。这样矩阵从两个变成三个。所以隐藏层宽度设为约 `8/3 * dim`，而不是 `4 * dim`，使参数量保持不变。

**分组查询注意力（grouped-query attention，GQA）。** 标准的注意力中，KV 头（键和值的头）和查询头一样多。GQA 的 KV 头更少：这里 6 个查询头共用 2 个 KV 头，每个 KV 头供三个查询头使用。生成时，之前所有 token 的键和值都保存在内存中。这就是第 4 阶段的 KV 缓存（KV cache），GQA 让它按同样的倍数缩小。对这么小的模型来说，这只是细节。对要为长上下文提供服务的模型，它决定一块 GPU 上能容纳多少个请求。

这个模型也没有偏置项（矩阵乘法之后加上的常数）和 dropout（训练时随机把一些数置零），这在如今很常见。

## 权重共享与初始化

嵌入矩阵把 token 映射成向量，输出层把向量映射成每个 token 的得分。两者形状相同，都是 `(V, dim)`；设置 `tie_embeddings` 后，它们就是同一个矩阵。这时每个 token 的得分，就是最后的向量与该 token 嵌入的点积。这样省下 `V * dim` 个参数。

权重的初始值是很小的高斯噪声（标准差 0.02）。往残差流里写入的那些矩阵，初始值还要再小 `sqrt(2 * n_layers)` 倍。这样，所有块的贡献加在一起，起初只有单个块的量级。所以，未经训练的模型预测的是几乎均匀的分布，它的损失（loss）接近 `ln(V)`。（损失是正确的 token 所得概率的对数取负，再对各个 token 求平均。）`test_untrained_model_is_uniform` 检查这一点。开始一次训练运行时，这也是首先要看的数：`V = 4096` 时，应当得到略高于 `ln(4096) = 8.32` 的值。初始损失如果大得多，就说明初始化有问题。

## 参数量

默认的 `Config` 有 14.2M 参数：

| 部分 | 形状 | 参数 |
|---|---|---|
| 嵌入，与输出层共享 | 4096 × 384 | 1,572,864 |
| 注意力，每个块 | q, o: 384 × 384; k, v: 128 × 384 | 393,216 |
| MLP，每个块 | 3 个 384 × 1024 的矩阵 | 1,179,648 |
| 归一化增益，每个块 | 2 × 384 | 768 |
| 8 个块 | | 12,589,056 |
| 最后的归一化 | 384 | 384 |
| 合计 | | 14,162,304 |

`test_shapes_and_params` 在小配置上做同样的计数。

三分之二的参数在 MLP 中。在大模型中，这个比例差不多，或者更高。支线 [2a](02a-moe.md) 用混合专家（mixture of experts）代替 MLP，也就是用好几个 MLP，每个 token 只用其中少数几个。许多大模型就是这样，拥有的参数多于处理任何一个 token 时用到的参数。

换一组数，同一套代码就能描述公开模型：

| | minllm 默认配置 | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|
| `vocab_size` | 4,096 | 151,936 | 151,936 |
| `dim` | 384 | 896 | 1,024 |
| `n_layers` | 8 | 24 | 28 |
| `n_heads` / `n_kv_heads` | 6 / 2 | 14 / 2 | 16 / 8 |
| `mlp_dim` | 1,024 | 4,864 | 3,072 |
| `rope_theta` | 10,000 | 1,000,000 | 1,000,000 |
| 参数 | 14M | 494M | 596M |

第 5 阶段载入 Qwen2.5。剩下的差别很小。Qwen2.5 在 q、k、v 上有偏置项，第 5 阶段以选项 `qkv_bias` 的形式把它加上。Qwen3 对查询和键做归一化，头的宽度也不随 `dim` 而定，而是单独设定，这是第 5 阶段的一道练习。

## 运行

这一阶段还没有要训练的东西。构建模型，看一看它：

```sh
uv run pytest tests/test_model.py -v
uv run python -c "
import torch
from minllm.model import Config, Transformer
model = Transformer(Config())
print(f'{model.num_params():,} parameters')
logits, loss = model(torch.randint(0, 4096, (2, 16)), torch.randint(0, 4096, (2, 16)))
print(logits.shape, loss.item())
"
```

`test_overfits_one_batch` 快速检查这个文件中的全部代码。它在四个随机序列上训练一个很小的模型，直到损失接近零。如果前向计算的任何部分出了妨碍学习的错误，模型就无法记住这四个序列。

## 练习

1. 去掉因果掩码（`is_causal=False`），运行测试。`test_overfits_one_batch` 仍然通过，一次训练运行也会显示损失在下降。哪个测试能发现这个错误？为什么训练出的模型无法用来生成？
2. 让 `apply_rope` 原样返回 `x`。哪些测试失败，哪些仍然通过？没有位置信息的模型还能学到什么？
3. 设置 `n_kv_heads=6`。模型多了多少参数？KV 缓存变大了多少？
4. 用标准差 0.2 而不是 0.02 初始化所有权重，看一看初始损失。解释这个数。
5. 嵌入共享（tied embeddings）时，未经训练的模型给*当前* token 的得分略高于其他 token。验证这一点，并从前向计算出发解释它。

## 实践中

Hugging Face 的 `transformers` 收录了大多数已公开架构的参考实现。它的模型文件有几百行，做的是与这里相同的操作，再加上这个文件省去的缓存和配置选项。推理引擎（inference engine），如 vLLM、llama.cpp 和 MLX，都为了速度各自重新实现了前向计算。如今多数公开模型之间的差别，是配置文件里的数，以及对块的一些小改动，例如 Qwen3 对查询和键做的归一化。更大的改动较为少见，例如 DeepSeek 模型所用的潜在注意力（latent attention），见 [2c](02c-latent-attention.md)。

## 参考文献

- Vaswani 等（2017），《[Attention Is All You Need](https://arxiv.org/abs/1706.03762)》。Transformer：注意力是各个位置之间交换信息的唯一途径，它的周围是残差连接（residual connection）、归一化和 MLP。
- Radford 等（2018），《[Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)》，OpenAI。即 GPT。单独使用解码器（decoder），训练它预测下一个 token，把它本身当作完整的模型。
- Xiong 等（2020），《[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)》。说明为什么归一化应当放在每个子层之前，而不是之后。
- Zhang 与 Sennrich（2019），《[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)》。RMSNorm：去掉中心化和偏置的层归一化（layer normalization）。
- Su 等（2021），《[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)》。旋转位置编码：把位置表示为对查询和键的旋转。
- Shazeer（2020），《[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)》。SwiGLU，以及 MLP 的其他几种门控变体。
- Shazeer（2019），《[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)》。多查询注意力（multi-query attention）：所有查询头共用一个键头和一个值头。
- Ainslie 等（2023），《[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)》。分组查询注意力，介于多查询注意力与完整的多头注意力（multi-head attention）之间。
- Press 与 Wolf（2016），《[Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)》。让输出层与输入嵌入共享同一个矩阵。
- Touvron 等（2023），《[LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)》。LLaMA 把放在子层之前的 RMSNorm、SwiGLU 和旋转位置编码组合进同一个块，此后的公开模型一直沿用这种块。
- Qwen Team（2024），《[Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)》。这套代码的结构与这个模型系列一致；第 5 阶段载入的，就是这个系列中最小的指令微调模型。
- Karpathy，[nanoGPT](https://github.com/karpathy/nanoGPT)。最小的完整 GPT-2，也是本仓库在可读性上给自己定的标准。
