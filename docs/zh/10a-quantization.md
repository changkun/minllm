# 10a. 量化

代码：[`minllm/quantize.py`](../../minllm/quantize.py)、[`minllm/checkpoint.py`](../../minllm/checkpoint.py)、[`minllm/export.py`](../../minllm/export.py) · 脚本：[`scripts/quantize.py`](../../scripts/quantize.py)、[`scripts/bench_quantize.py`](../../scripts/bench_quantize.py)、[`scripts/check_quantize.py`](../../scripts/check_quantize.py) · 测试：[`tests/test_quantize.py`](../../tests/test_quantize.py) · 日志：[`runs/quant/`](../../runs/quant/)

第 5 阶段的 0.5B 模型是 988 MB 的文件：4.94 亿个权重，每个 16 位。人们在自己的机器上运行的模型，常以每个权重 4 或 5 位存储。做到这一点靠的是量化：它把每个权重舍入到少数几个值中的一个，并存下是哪一个。

这是[第 10 阶段](10-stack.md)的支线，不是流水线的一步。这篇笔记把 0.5B 模型的文件变小，并测量代价有多大。每个权重 8 位时，模型解出的数学题和以前一样多。4 位时，解出的题少了三分之一，从损失上却几乎看不出来。这篇笔记还测量内存和速度，既在本仓库里测，也在 MLX 里测，MLX 是 Apple 为自家芯片写的计算库。模型是已经训练好的，这里什么也不训练，所以这种方法叫训练后量化（post-training quantization）。

## 码值、缩放因子和偏移量

每个权重存成小的整数，即它的**码值**（code）。另外两个数把码值变回权重：

```
weight = code * scale + offset
```

用 4 位时，码值是 16 个值中的一个，所以权重只能是 16 个数中的一个，这些数在 `offset` 和 `offset + 15 * scale` 之间均匀排开。缩放因子（scale）和偏移量的选法，是让这些数从最小的权重排到最大的权重，每个权重再舍入到其中最近的一个。`quantize.quantize` 用几行代码做这件事（有删减）：

```python
low, high = groups.amin(-1), groups.amax(-1)
scale = (high - low) / (2**bits - 1)
codes = ((groups - low) / scale).round()              # 0 到 2^bits - 1
...
weight = codes * scale + low                          # 反量化：码值所代表的数
```

舍入最多把权重移动半步，也就是 `scale` 的一半。`test_error_is_at_most_half_a_step` 检查这一点。步长有多大，取决于哪些权重共用一个缩放因子。

![一行权重和整行共用的 16 个值，以及其中一组 64 个权重和这一组自己的值](figures/quant-levels.svg)

如果矩阵的一整行共用一个缩放因子，它的 16 个值就得覆盖这一行最极端的两个权重。大多数权重接近零，于是挤在中间的几个值上。现在把这一行切成每组 64 个权重，每组有自己的缩放因子和偏移量。小的一组很少含有这一行的极端值，所以步长更小。在图中的那一行里，步长缩小了三分之一。

分组要占空间。每组存一个缩放因子和一个偏移量，都是 16 位浮点数。所以每组 64 个权重、码值 4 位时，每个权重要用 `4 + 32 / 64 = 4.5` 位。这是本仓库的默认设定，也是 MLX 的默认设定。

码值打包后存储，八个 4 位码值装进一个 32 位的字。`Quantized` 以这种形式存放矩阵。`QuantLinear` 是线性层，每次用到时都把自己的权重解包；`QuantEmbedding` 只解包被查到的那些行。`quantize.apply` 把它们放进模型。

## 位宽的代价

```sh
uv run scripts/quantize.py --model out/base --sweep
uv run scripts/quantize.py --model qwen --sweep
```

第一条命令需要[第 3 阶段](03-pretraining.md)的 `out/base`。

这次扫描试六种位宽，每种位宽有三种共用缩放因子的方式：每行一个，每 64 个权重一组，每 16 个权重一组。每次都舍入模型的矩阵，再在留出文本上测量损失，也就是我们的训练从没用过的文本。对 14M 模型，这是故事，与第 3 阶段相同。GSM8K 是一套小学数学应用题；对 0.5B 模型，用的是其中 160 道题的解答，与第 6 阶段相同。

![两个模型因舍入而增加的损失，对照每个权重的位数](figures/quant-bits.svg)

下表每行是一种位宽，每 64 个权重一组，列出损失升高多少：

| 每个码值的位数 | 14M 模型，原为 1.465 | 0.5B 模型，原为 0.831 |
|---|---|---|
| 8 | +0.000 | −0.001 |
| 6 | +0.001 | +0.008 |
| 5 | +0.004 | +0.075 |
| 4 | +0.016 | +0.089 |
| 3 | +0.079 | +0.984 |
| 2 | +0.636 | +12.6 |

**8 位的代价，从损失上看不出来。** 对 0.5B 模型，0.003 以下的差别是噪声。8 位时它的损失甚至略微下降，这不是舍入能解释的。

**低于 4 位，0.5B 模型就垮了。** 3 位时，它的损失翻倍。2 位时，损失高于 11.9，那是从全部 151,936 个 token 中随便猜一个的损失。14M 模型在 3 位时仍然只升高 0.079。每少一位，舍入误差的大小翻倍；在位数少的一端，损失增长得比这快得多。

**分组对较大的模型有影响。** 4 位时，0.5B 模型的损失在每行一个缩放因子时升高 0.547，每 64 个权重一组时升高 0.089，每 16 个权重一组时升高 0.047。它的行最长有 4,864 个权重，其中一个极端的权重就会把其余所有权重的步长拉大。14M 模型的行长是 384 或 1,024，影响较小：0.026、0.016 和 0.009。

**分组并非越小越好。** 每 16 个权重一组时，缩放因子和偏移量使每个权重多用 2 位。所以图中按实际存储的全部位数来画。这样算，每 16 个权重一组从来不是三者中最好的，即使领先，差距也在噪声之内。这些位用在码值上更好。对 14M 模型，每行一个缩放因子与每 64 个权重一组一样好。对 0.5B 模型，在每个权重 3.5 到 6.5 位之间，每 64 个权重一组是三者中最好的。

**0.5B 模型的嵌入表舍入起来没有代价。** 这张表同时也是它的输出层，占权重的 28%。只把这张表舍入到 4 位，损失变化 −0.004。只把各个块舍入到 4 位，损失升高 0.088。

**曲线并不平滑。** 每 64 个权重一组时，从 4 位到 5 位，舍入误差减半，代价却只从 0.089 降到 0.075。再到 6 位，代价降到 0.008。舍入到最近的值，让每个权重都接近原值，却不保证模型的输出同样接近原来的输出。“实践中”一节的那些方法，就是从这个观察出发的。

## 在任务上

解答上的损失测起来很快。真正要紧的，是模型能解出多少道测试题，和第 7 阶段一样：

```sh
uv run scripts/quantize.py --model qwen --bits 4                 # 写出 out/qwen-q4
uv run scripts/evaluate.py --model out/qwen-q4 --task gsm8k
uv run scripts/evaluate.py --model qwen --task gsm8k --bits 6    # 在内存中舍入，不写文件
```

下表每行是一种位宽，每 64 个权重一组。6 位和 5 位只在内存中舍入过，所以这两行的大小是算出来的。最后一列与未舍入的模型逐题比较：

![16、8、6、5 和 4 位时的 GSM8K 测试题解题率](figures/quant-task.svg)

| 每个码值的位数 | 文件 | 留出损失 | GSM8K 测试题 | 与 16 位浮点数相比 |
|---|---|---|---|---|
| 16 位浮点数 | 988 MB | 0.831 | 46.8% | |
| 8 | 525 MB | 0.829 | 47.3% | +0.5，在噪声之内 |
| 6 | 401 MB | 0.838 | 46.7% | −0.1，在噪声之内 |
| 5 | 340 MB | 0.905 | 43.7% | −3.1，区间为 −5.7 到 −0.7 |
| 4 | 278 MB | 0.919 | 31.9% | −14.9，区间为 −17.6 到 −12.0 |

**6 位时，模型解出的题和以前一样多**，大小是公开文件的 41%。

**4 位时，它解出的题少了三分之一。** 许多模型就是以 4 位公开发布的。对这么小、舍入得这么简单的模型，这个位数太少了。

**从损失上几乎看不出这一点。** 从 5 位到 4 位，损失变动 0.014，解题率却下降 12 个百分点。测量损失时，喂给模型的是现成的解答。预测错一次之后，下一个位置又从正确的文本开始。解一道题，模型却要连续写出几百个自己的 token，算术上错一处，答案就毁了。所以每个 token 上的一点损伤会累积起来。

**读回答也看不出这一点。** 4 位模型写出的解答同样流畅、格式同样工整。未舍入的模型解出的 617 道题中，它做错了 288 道；未舍入的模型没解出的题里，它解出了 92 道。在第 8 和第 9 阶段，读输出发现了得分掩盖的东西。在这里，只有数一数答对的题才能发现。

## 文件、内存与速度

```sh
uv run scripts/quantize.py --model qwen --bits 4
```

```
qwen: 494.0M parameters, held-out loss 0.8306
out/qwen-q4: 278.1 MB, 4.50 bits per parameter, held-out loss 0.9193 (+0.0887)
```

目录 `out/qwen-q4` 存放着整个模型，`checkpoint.load` 读取它时不需要原来的模型。打印出的损失，是把文件读回来之后测得的。

```sh
uv run scripts/quantize.py --model qwen --bits 8
uv run scripts/export.py --model out/qwen-q4 && uv run scripts/export.py --model out/qwen-q8
uv run --with mlx-lm scripts/bench_quantize.py      # 16、8 和 4 位时的内存与速度，在本仓库和 MLX 中
```

![16、8 和 4 位时的每秒 token 数与内存，在本仓库和在 MLX 中](figures/quant-speed.svg)

**在本仓库的代码里，省下的只是磁盘空间。** `QuantLinear` 每次用到时，都把码值解包成普通的矩阵。所以每生成一个 token，全部 4.94 亿个权重都要重新解包一遍。4 位模型每秒写 6.5 个 token，未舍入的模型每秒写 92 个。它的权重占 0.29 GB 的 GPU 内存，而不是 0.99 GB。可是解包出的副本也要占内存。写完一个序列后，程序占着 2.8 GB，未舍入的模型只需要 1.1 GB。这段代码只求算出的数正确，测试检查的就是这一点，所以它很慢。它缺的是核函数，即为 GPU 写的一段计算程序，能直接用打包的码值做乘法。

**MLX 有这样的核函数，而且读的是同一个文件。** `quantize.pack` 的打包方式就是 MLX 的打包方式，`export.py` 按 MLX 要求的名字写出量化模型：

```sh
uv run scripts/export.py --model out/qwen-q4
uv run --with mlx-lm scripts/check_quantize.py --model out/qwen-q4
```

```
logits: largest difference 0.273 where the largest logit is 30.2, over 4,710,016 values
generation: identical for 48 of 48 tokens: 'I had a garden in my backyard where I could grow flowers and vegetables. […]'
```

（输出保存在 `runs/export/check-qwen-q4.txt`。）

logits 是下一个 token 的原始分数，两边最多相差最大那个分数的 1%，因为 MLX 用 16 位浮点数计算。贪心解码每次都取最可能的 token，写出的文本与本仓库代码写出的逐个 token 相同。

在 MLX 中，0.5B 模型用 16 位浮点数时每秒写 227 个 token，8 位时 333 个，4 位时 476 个。它的内存从 1.02 GB 降到 0.59 GB 和 0.34 GB。对速度的通常解释是：每生成一个 token，都要从内存中把每个权重读一遍，位数少就读得快。

所以，程序若能直接对打包的权重做计算，量化就既省内存又省时间。代价是准确率，代价多大取决于位宽。对这个模型，8 位测不出代价，6 位保住了准确率。4 位最小也最快，代价却太高。

导出的量化模型只采用 MLX 的布局。`transformers` 读不了它，也没有写出供 llama.cpp 用的 GGUF 文件。

## 练习

1. MLX 选缩放因子时，让零恰好是一组的各个值之一。把 `quantize.quantize` 改成这样，再运行一次扫描。4 位和 5 位时各发生了什么？这说明表中的单个数能解读到什么程度？
2. `--embed-bits` 设定嵌入表的位宽，`--bits` 设定各个块的位宽。0.5B 模型的嵌入表舍入起来没有代价，块则有。哪一对位宽能给出最小的文件，同时损失与原来相差不超过 0.01？
3. 这里的缩放因子从一组中最小的权重铺到最大的权重，所以一个极端的权重就决定了另外 63 个的步长。给每组试几个更窄的范围，留下平方误差最小的那个。这在 4 位时有什么效果？在 3 位时呢？
4. 去掉偏移量：让 16 个值关于零对称排列，只用一个缩放因子。这样，每组 32 个权重时，每个权重也是 4.5 位。两种设定哪一种损失更低？
5. `lora.add` 可以用在量化模型上：码值保持不变，适配器用 32 位浮点数训练。像第 6 阶段那样在 GSM8K 上微调 `out/qwen-q4`，把内存与 LoRA 在那里用掉的 14 GB 比较。这就是 QLoRA。
6. 量化 [2a](02a-moe.md) 的混合专家模型，连路由器一起，再对它运行 `analyze_moe.py`。token 还会分给同样的专家吗？
7. 每次只把 0.5B 模型的一类矩阵舍入到 4 位：查询、键和值的投影，输出投影，MLP。哪一类让损失升高最多？

## 实践中

- **格式。** 人们在自己的机器上常用 llama.cpp 的 GGUF 文件和 MLX 的文件。两者都像这里一样，把码值按小块存放，每块配一个缩放因子。GGUF 常用的 `Q4_K_M` 让一部分矩阵保持 6 位，其余为 4 位，缩放因子也量化。合计每个权重约 4.8 位。bitsandbytes 在 PyTorch 内以 4 位载入模型，例如供 QLoRA 使用。
- **更好的舍入。** GPTQ 和 AWQ 让少量示例文本通过模型。它们选择码值或缩放因子时，要保持接近的是每一层的*输出*，这里的办法则让每个权重保持接近。这样，4 位可用，有时 3 位也可用。
- **模型大小。** 通常的建议是，参数超过几十亿时，4 位的代价很小。更小的模型损失更多，这个模型就是例子，它们常以 6 位或 8 位运行。
- **带着舍入训练。** 量化感知训练（quantization-aware training）一边训练一边舍入权重，让模型学到舍入后仍然好用的权重。它要多花一次训练，在位数很少时帮助最大。
- **不只是权重。** 这里只舍入权重，运算仍然用浮点数。有些芯片没有快速的浮点运算。在这些芯片上，流过模型的数，也就是激活，也要舍入，并用整数计算。

## 参考文献

- Jacob 等（2017），《[Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)》。把权重存成整数，配一个缩放因子和一个零点，并用训练让模型为此做好准备。
- Nagel 等（2021），《[A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295)》。综述训练之后的舍入和带着舍入的训练。
- Dettmers 等（2022），《[LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)》。8 位的语言模型，质量没有损失。
- Frantar 等（2022），《[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)》。GPTQ：用几百个样本，逐层选择码值，让该层的输出保持接近。
- Lin 等（2023），《[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)》。AWQ：按权重遇到的激活有多大来选择缩放因子。
- Dettmers 等（2023），《[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)》。QLoRA：用于权重的 4 位数据类型，以及在它之上训练的适配器。
- Gerganov 等，[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)。llama.cpp 的文件格式，可以存放量化的权重。
- Apple，[mlx-lm](https://github.com/ml-explore/mlx-lm)。它写出的打包布局与这篇笔记相同，并直接在这种布局上计算。
