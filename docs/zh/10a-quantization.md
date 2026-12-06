# 10a. 量化

代码：[`minllm/quantize.py`](../../minllm/quantize.py)、[`minllm/checkpoint.py`](../../minllm/checkpoint.py)、[`minllm/export.py`](../../minllm/export.py) · 脚本：[`scripts/quantize.py`](../../scripts/quantize.py)、[`scripts/bench_quantize.py`](../../scripts/bench_quantize.py)、[`scripts/check_quantize.py`](../../scripts/check_quantize.py) · 测试：[`tests/test_quantize.py`](../../tests/test_quantize.py) · 日志：[`runs/quant/`](../../runs/quant/)

第 5 阶段的 0.5B 模型是 988 MB 的文件：4.94 亿个权重，每个 16 位。人们在自己的机器上运行的模型，以每个权重 4 或 5 位存储。做到这一点靠的是量化：它把每个权重舍入到少数几个值中的一个，并存下是哪一个。

这是[第 10 阶段](10-stack.md)的支线，不是流水线的一步。第 10 阶段把模型写成其他工具读取的格式，这篇笔记把它写得更小。它拿已经训练好的模型，把前面各阶段的问题再问一遍：损失和第 7 阶段的任务会怎样，第 4 阶段的速度会怎样，第 10 阶段的导出会怎样。这里什么也不训练，所以这种方法叫训练后量化（post-training quantization）。在广泛使用的量化方法中，它是最简单的一种。

## 码值、缩放因子和偏移量

每个权重存成小的整数，即它的**码值**（code）。另外两个数把码值变回权重：

```
weight = code * scale + offset
```

用 4 位时，码值是 16 个值中的一个，所以权重只能是 16 个数中的一个，这些数在 `offset` 和 `offset + 15 * scale` 之间均匀排开。缩放因子（scale）和偏移量的选法，是让这些数从最小的权重排到最大的权重，每个权重再舍入到其中最近的一个。`quantize.quantize` 用几行代码做的就是这件事：

```python
low, high = groups.amin(-1), groups.amax(-1)
scale = (high - low) / (2**bits - 1)
codes = ((groups - low) / scale).round()              # 0 到 2^bits - 1
...
weight = codes * scale + low                          # 反量化：码值所代表的数
```

舍入最多把权重移动半步，也就是 `scale` 的一半。`test_error_is_at_most_half_a_step` 检查这一点。所以一切都取决于步长有多大，而步长又取决于哪些权重共用一个缩放因子。

![一行权重和整行共用的 16 个值，以及其中一组 64 个权重和这一组自己的值](figures/quant-levels.svg)

如果整行共用一个缩放因子，它的 16 个值就得覆盖这一行最极端的两个权重，而大多数权重接近零，挤在中间的几个值上。把这一行切成每组 64 个权重，每组有自己的缩放因子和偏移量，步长就变小了，因为小的一组很少含有这一行的极端值。在图中的那一行里，步长缩小了三分之一。

分组不是没有代价的。每组要存一个缩放因子和一个偏移量，都是 16 位浮点数，所以每组 64 个权重、码值 4 位时，每个权重要用 `4 + 32 / 64 = 4.5` 位。这是最常用的设定，也是本仓库的默认设定。

码值打包后存储，八个 4 位码值装进一个 32 位的字。`Quantized` 以这种形式存放矩阵；`QuantLinear` 是线性层，每次用到时都把自己的权重解包；`QuantEmbedding` 只解包被查到的那些行。`quantize.apply` 把它们换进模型。

## 位宽的代价

```sh
uv run scripts/quantize.py --model out/base --sweep
uv run scripts/quantize.py --model qwen --sweep
```

这次扫描按六种位宽和三种共用缩放因子的方式舍入模型的矩阵，每次都在留出文本上测量损失：对 14M 模型是第 3 阶段的故事，对 0.5B 模型是 160 道 GSM8K 题的参考解答，也就是第 6 阶段所看的那个损失。

![两个模型因舍入而增加的损失，对照每个权重的位数](figures/quant-bits.svg)

每 64 个权重一组时，损失升高：

| 每个码值的位数 | 14M 模型，原为 1.465 | 0.5B 模型，原为 0.831 |
|---|---|---|
| 8 | +0.000 | −0.001 |
| 6 | +0.001 | +0.008 |
| 5 | +0.004 | +0.075 |
| 4 | +0.016 | +0.089 |
| 3 | +0.079 | +0.984 |
| 2 | +0.636 | +12.6 |

**8 位没有代价。** 公开文件的 16 位里，有一半不带任何损失看得出的东西。对 0.5B 模型，0.003 以下的差别是噪声：8 位时它的损失略微下降，这不是舍入能解释的。

**低于 4 位，模型就垮了。** 3 位时，0.5B 模型的损失翻倍；2 位时，它高于从全部 151,936 个 token 中任猜一个时的 11.9。表里一行到下一行的增幅并不均匀。每少一位，舍入误差的大小翻倍，而在位数少的一端，损失增长得比这快得多。

**分组对大模型有影响。** 4 位时，0.5B 模型的代价在每行一个缩放因子时是 0.547，每 64 个权重一组时是 0.089，每 16 个权重一组时是 0.047。它的行最长有 4,864 个权重，其中一个离群值就会把其余所有权重的步长拉大。14M 模型的行长是 384 和 1,024，几乎不受影响：0.026、0.016 和 0.009。

**分组并非越小越好。** 每 16 个权重一组，每个权重要分摊 2 位的缩放因子。像图中那样按实际存储的位数来画，每 16 个权重一组在两个模型上都从未胜出：这些位用在码值上更好。对 14M 模型，每行一个缩放因子与每 64 个权重一组一样好。对 0.5B 模型，在每个权重 3.5 到 6.5 位之间，每 64 个权重一组是三者中最好的。

**嵌入表舍入起来没有代价。** 只把 0.5B 模型的嵌入表（它同时也是输出层）舍入到 4 位，损失变化 −0.004。只把它的各个块舍入到 4 位，损失升高 0.088。嵌入表占模型权重的 28%，把它缩小不花任何代价。

**曲线并不平滑。** 每 64 个权重一组时，从 4 位到 5 位，舍入误差减半，代价却只从 0.089 降到 0.075。再到 6 位，代价降到 0.008。舍入到最近的值，让每一个权重都尽可能接近原值，这不等于让模型的输出接近原来的输出，而且权重碰巧往哪边舍入也有影响。“实践中”一节的那些方法，就是从这个观察出发的。

## 在任务上

参考解答上的损失测起来很快，但它不是人们想从模型得到的东西。第 7 阶段问的是：它能解出多少道测试题。

```sh
uv run scripts/quantize.py --model qwen --bits 4                 # 写出 out/qwen-q4
uv run scripts/evaluate.py --model out/qwen-q4 --task gsm8k
uv run scripts/evaluate.py --model qwen --task gsm8k --bits 6    # 在内存中舍入，不写文件
```

![16、8、6、5 和 4 位时的 GSM8K 测试题解题率](figures/quant-task.svg)

| 每个码值的位数 | 文件 | 留出损失 | GSM8K 测试题 | 与 16 位浮点数相比 |
|---|---|---|---|---|
| 16 位浮点数 | 988 MB | 0.831 | 46.8% | |
| 8 | 525 MB | 0.829 | 47.3% | +0.5，在噪声之内 |
| 6 | 401 MB | 0.838 | 46.7% | −0.1，在噪声之内 |
| 5 | 340 MB | 0.905 | 43.7% | −3.1，区间为 −5.7 到 −0.7 |
| 4 | 278 MB | 0.919 | 31.9% | −14.9，区间为 −17.6 到 −12.0 |

这些比较是配对的，逐题比较，和第 7 阶段一样。

**6 位让模型保持完好**，大小是公开文件的 41%。

**4 位让它失去原本能力的三分之一。** 多数量化模型就是以这个设定公开发布的；而对这么小、舍入得这么简单的模型，这个位数太少了。

**从损失看不出这一点。** 从 5 位到 4 位，损失变动 0.014，解题率变动 12 个百分点。测量损失时，喂给模型的是参考解答：预测错一次只付出一点代价，下一个位置又从正确的文本开始。解一道题，却要模型连续写出几百个自己的 token，算术上错一处，答案就毁了。每个 token 上的一点损伤会累积起来。第 7 阶段遇到的是损失改善了、任务却变差了。这里是损失几乎不动，任务却垮了。

**读回答也看不出这一点。** 4 位模型写出的解答同样流畅、格式同样工整。未舍入的模型解出的 617 道题中，它做错了 288 道；未舍入的模型没解出的题里，它解出了 92 道。在第 8 和第 9 阶段，读输出发现了数字掩盖的东西。这一次，只有数一数才能发现。

## 文件、内存与速度

```sh
uv run scripts/quantize.py --model qwen --bits 4
```

```
qwen: 494.0M parameters, held-out loss 0.8306
out/qwen-q4: 278.1 MB, 4.50 bits per parameter, held-out loss 0.9193 (+0.0887)
```

这个目录存放着整个模型，`checkpoint.load` 读取它时不需要它所出自的那个模型。打印出的损失，是把文件读回来之后测得的。

```sh
uv run scripts/quantize.py --model qwen --bits 8
uv run scripts/export.py --model out/qwen-q4 && uv run scripts/export.py --model out/qwen-q8
uv run --with mlx-lm scripts/bench_quantize.py      # 16、8 和 4 位时的内存与速度，在本仓库和 MLX 中
```

![16、8 和 4 位时的每秒 token 数与内存，在本仓库和在 MLX 中](figures/quant-speed.svg)

**在本仓库的代码里，省下的只是磁盘空间。** `QuantLinear` 每次用到时，都把码值解包成普通的矩阵，所以每生成一个 token，全部 4.94 亿个权重都要重新解包一遍。4 位模型每秒写 6.5 个 token，未舍入的模型每秒写 92 个。它的权重占 0.29 GB 的 GPU 内存，而不是 0.99 GB，可是那些来来去去的解包副本占掉的比省下的还多：写完一个序列后，GPU 的内存池已经涨到 2.8 GB，未舍入的模型需要 1.1 GB。这段代码算出的数是对的，测试检查的就是这一点；但它是运行量化模型最慢的方式。缺的是核函数：直接读取打包码值的矩阵乘法。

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

MLX 用 16 位浮点数计算，logit 上 1% 的差别就来自这里。贪心解码的续写，与本仓库的代码用同样舍入过的权重给出的，逐个 token 相同。

在 MLX 中，0.5B 模型用 16 位浮点数时每秒写 227 个 token，8 位时 333 个，4 位时 476 个，它的内存从 1.02 GB 降到 0.59 GB 和 0.34 GB。在那里，位数越少越快。通常的解释是：生成一个 token 要把每个权重读一遍，而在这个规模上，时间花在搬动内存里的权重上。

所以，在运行环境直接对打包权重做计算的地方，量化在内存和速度上都划算，而它在准确率上的代价随位宽而定。对这个模型，8 位是纯收益，6 位保住准确率，4 位带来这种方法为人所知的速度和大小，代价却太高。

导出的量化模型只采用 MLX 的布局。transformers 读不了它，也没有写出供 llama.cpp 用的 GGUF 文件。

## 练习

1. MLX 选缩放因子时，让零恰好是一组的各个值之一。把 `quantize.quantize` 改成这样，再运行一次扫描。4 位和 5 位时各发生了什么？这说明表中的单个数能解读到什么程度？
2. `--embed-bits` 单独设定嵌入表的位宽，与各个块的位宽分开。嵌入表舍入起来没有代价，块则不然。哪一对位宽能给出最小的文件，同时损失与原来相差不超过 0.01？
3. 按最小值和最大值定缩放因子，会让一组里的一个离群值决定另外 63 个权重的步长。改为试几个更窄的范围，留下平方误差最小的那个，以此选定每组的缩放因子。这在 4 位时有什么效果？在 3 位时呢？
4. 去掉偏移量：让 16 个值关于零对称排列，只用一个缩放因子。这样，每组 32 个权重时，每个权重也是 4.5 位。这半位有两种花法，哪一种更好？
5. `lora.add` 可以用在量化模型上：码值保持不变，适配器用 32 位浮点数训练。像第 6 阶段那样在 GSM8K 上微调 `out/qwen-q4`，把内存与 LoRA 在那里用掉的 14 GB 比较。这就是 QLoRA。
6. 量化 [2a](02a-moe.md) 的混合专家模型，连路由器一起，再对它运行 `analyze_moe.py`。token 还会分给同样的专家吗？
7. 每次只把 0.5B 模型的一类矩阵舍入到 4 位：查询、键和值的投影，输出投影，MLP。损伤出在哪一类上？

## 实践中

- **格式。** 多数人在本地运行的，是 llama.cpp 的 GGUF 文件和 MLX 转换出的文件。两者都像这里一样，把码值按小块存放，每块配一个缩放因子。GGUF 常用的 `Q4_K_M` 让一部分矩阵保持 6 位，其余为 4 位，并把缩放因子本身也量化，合计每个权重约 4.8 位。bitsandbytes 在 PyTorch 内以 4 位载入模型，供 QLoRA 使用。
- **更聪明的舍入。** GPTQ 和 AWQ 让几百个样本通过模型，选择码值或缩放因子时，要保持接近的是每一层的*输出*，而不是每个权重。上面那条不平滑的曲线要求的就是这个，4 位乃至 3 位也是这样才变得可用的。
- **规模有影响。** 大模型经得起舍入：通常的建议是，参数超过几十亿时，4 位的代价很小。小模型的余量更少，这个模型就是例子，它们以 6 位或 8 位运行。
- **带着舍入训练。** 量化感知训练（quantization-aware training）在训练时的前向计算中舍入权重，让模型学到经得起舍入的权重。它要花一次训练运行的代价，在位数很少时给出最好的模型。
- **不只是权重。** 这里只舍入权重，运算仍然用浮点数。没有快速浮点运算的芯片还会舍入激活，并用整数计算，这是“量化”一词更早的含义。

## 参考文献

- Jacob 等（2017），《[Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)》。把权重存成整数，配一个缩放因子和一个零点，并用训练让模型为此做好准备。
- Nagel 等（2021），《[A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295)》。综述训练之后的舍入和带着舍入的训练。
- Dettmers 等（2022），《[LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)》。8 位的语言模型，质量没有损失。
- Frantar 等（2022），《[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)》。GPTQ：用几百个样本，逐层选择码值，让该层的输出保持接近。
- Lin 等（2023），《[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)》。AWQ：按权重遇到的激活有多大来选择缩放因子。
- Dettmers 等（2023），《[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)》。QLoRA：用于权重的 4 位数据类型，以及在它之上训练的适配器。
- Gerganov 等，[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)。llama.cpp 的文件格式，多数量化模型以这种格式发布。
- Apple，[mlx-lm](https://github.com/ml-explore/mlx-lm)。它的转换器写出的打包布局，就是这篇笔记写出的布局，它的运行环境直接在这种布局上计算。
