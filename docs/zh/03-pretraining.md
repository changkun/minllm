# 3. 预训练

代码：[`scripts/train.py`](../../scripts/train.py)、[`scripts/encode_data.py`](../../scripts/encode_data.py)、[`scripts/sample.py`](../../scripts/sample.py)、[`minllm/data.py`](../../minllm/data.py) · 参考运行的日志：[`runs/base/log.jsonl`](../../runs/base/log.jsonl)

预训练（pretraining）让模型获得关于语言的知识。任务很简单：读一段文本，预测下一个 token。不需要任何人做标注，因为答案就在文本里，所以这一阶段能用的数据比其他任何阶段都多。在这里，笔记本电脑上的 20 分钟，把第 2 阶段的随机权重变成一个会写短故事的模型。从运行的四个时刻取出的样本，显示了它怎样走到这一步。

## 训练目标

模型给词表中的每个 token 输出一个概率。单个位置上的*损失*（loss），是模型给实际出现的下一个 token 的概率取负对数。训练损失是所有位置上的均值：

```
loss = -mean(log p(next token | tokens so far))
```

这就是交叉熵（cross-entropy）。因为取的是自然对数，单位叫奈特（nat）。有两种读法能让这个数变得具体：

- `exp(loss)` 是**困惑度**（perplexity）：模型不确定的程度，相当于从这么多个 token 中均匀地任选一个。未经训练的模型，损失约为 `ln(4096) = 8.32`，相当于从全部 4,096 个 token 中任选一个。损失为 1.5 时，相当于从 4.5 个 token 中选。
- 在真实文本上，损失永远不可能降到零，因为下一个 token 并不是完全确定的。在 `"Once upon a time, there was a little"` 之后，有好几种续写都对。任何模型所能达到的最低损失，叫语言的熵（entropy）。

## 数据

文本是 TinyStories，也就是用幼儿的词汇写成的短故事，分为训练部分和留出（held-out）部分。`encode_data.py` 把每一部分转成一个很长的 token id 数组，每个故事前面放一个 `<|endoftext|>`：

```
<|endoftext|> Once upon a time ... happy. <|endoftext|> One day, Tom ...
```

训练样本是从随机位置截取的窗口，含 `seq_len + 1` 个连续的 token。前 `seq_len` 个 token 是输入 `x`，后 `seq_len` 个是目标 `y`，所以 `y[t] = x[t + 1]`：

```
x:  <|endoftext|>  Once   upon   a      time
y:  Once           upon   a      time   ,
```

注意力是因果的，所以位置 `t` 上的预测只取决于 `x[0..t]`。于是，对 256 个 token 的窗口做一次前向计算，就得到 256 个训练样本，上下文长度从 1 到 256 各种都有。窗口从故事中间开始，也会跨过故事之间的边界。模型由此学会从任何地方接着写，并在 `<|endoftext|>` 之后开始新的故事。

## 训练的一步

`train.py` 中的循环反复执行下面几行，这里略去了学习率和日志：

```python
x, y = get_batch(train_tokens, batch_size, seq_len, device)
_, loss = model(x, y)                # 预测错得有多厉害？
optimizer.zero_grad()
loss.backward()                      # 每个权重该往哪个方向移动？
clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()                     # 移动它
```

调用 `loss.backward()` 计算梯度（gradient）：对 1400 万个权重中的每一个，算出这个权重稍微变大一点时损失会怎样变化。PyTorch 用链式法则从前向计算推导出梯度。本仓库从 PyTorch 拿来的是自动微分、张量运算和 AdamW 的更新规则。循环的其余部分都在这里写出。

**AdamW** 把梯度变成更新量。普通的梯度下降（gradient descent）会减去 `lr * gradient`。其中 `lr` 是学习率（learning rate），也就是步子的大小。Adam 为每个权重保存梯度的滑动平均和梯度平方的滑动平均，每一步按前者除以后者的平方根来走。这样，每个权重无论梯度很大还是很小，移动的步调都差不多。W 指权重衰减（weight decay）：每一步还会把矩阵朝零稍稍收缩。

**学习率调度**分两段。前 200 步里，学习率逐步升高，因为 Adam 的滑动平均起初是空的，而随机初始化的模型最初的梯度方向杂乱无章。之后它沿余弦曲线降到峰值的十分之一。前期步子大，进展快；后期步子小，权重得以稳定下来。

**梯度裁剪**（gradient clipping）在梯度的范数（把它看成一个长向量时的长度）超过 1 时，把梯度按比例缩小。这样，单独一个反常的批就不会把权重推得很远。

## 评估

训练损失是在模型正在拟合的文本上测得的。模型在新文本上做得怎样，要看*验证损失*（validation loss），也就是留出故事上的损失。`train.py` 每 500 步计算一次，每次都用同样的 40 个批，使前后的值可以相互比较。

如果训练损失还在下降，验证损失却停滞或上升，那就是模型在记忆它的训练集（training set），而不是在学习语言。下面要讲的参考运行几乎没有机会这样。它从 131M 个 token 中随机选位置，抽取 98M 个，所以大部分文本它最多只见到一次。练习 5 有意让这种情况发生。

## 速度

训练步越快，模型在给定时间内学过的文本就越多，所以速度就是模型质量。有两个开关很重要，而且除了舍入误差，两者都不改变计算的内容：

![四种配置下训练步的每秒 token 数](figures/pretraining-speed.svg)

| 默认模型，64 × 256 个 token 的批 | 每秒 token 数 |
|---|---|
| 纯 PyTorch，32 位浮点数 | 27k |
| 开启 `autocast`，转为 bfloat16 | 35k |
| 开启 `torch.compile` | 42k |
| 两者都开，即默认设置 | 100k |

这些数只包括前向计算、反向计算（backward pass）和优化器更新，是在 M5 Pro 上由 `scripts/bench_train.py` 测得的。笔记本电脑上的速度会有波动。后来在机器上没有其他任务时又跑了三次，纯 PyTorch 版本测得 32.5k 到 32.6k，默认设置测得 122.5k 到 125.5k。两者之比保持在 3.77 到 3.85 之间（`runs/bench/train-mps-repeat-*.json`）。完整的循环还要载入数据、裁剪梯度和写日志。在参考运行中，它每秒处理 76k 到 96k 个 token，中位数为 84k。

`torch.compile` 记录模型执行哪些操作，把小操作融合成较大的操作。如果逐个运行，每个小操作（一次归一化、一次旋转、一次加法）都要在内存中读写整个张量。在这块 GPU 上，这部分开销在每个训练步中都占很大一部分。

`autocast` 用 16 位的数字格式 bfloat16 做算术，权重和它们的更新仍然保持 32 位。bfloat16 能表示的大小范围与 32 位浮点数相同，精度较低：十进制有效数字是 2 到 3 位，而不是 7 位。训练本身的噪声足够大，这点损失看不出来。

两个开关都与纯 PyTorch 版本核对过。从同一个随机种子出发训练 300 步，不开时验证损失为 2.4977，打开后为 2.4960。（命令是 `train.py --steps 300 --eval-every 300`，分别加与不加 `--no-compile --no-amp`；日志在 `runs/bench/check/` 中。）

## 参考运行

```sh
uv run scripts/encode_data.py
uv run scripts/train.py
```

这两条命令要用[第 1 阶段](01-tokenizer.md)的故事和分词器。这次运行共 6,000 步，每步 16,384 个 token，总共 98M（M 表示百万）个 token，用时 19.9 分钟。

![参考运行的训练损失和验证损失，下方是学习率](figures/pretraining-loss.svg)

| 训练步 | 读过的 token | 分钟 | 验证损失 | 困惑度 |
|---|---|---|---|---|
| 0 | 0 | 0.0 | 8.408 | 4,482.4 |
| 500 | 8M | 1.5 | 2.219 | 9.2 |
| 1,000 | 16M | 3.1 | 1.932 | 6.9 |
| 2,000 | 33M | 6.5 | 1.731 | 5.6 |
| 3,000 | 49M | 9.8 | 1.626 | 5.1 |
| 4,000 | 66M | 13.1 | 1.546 | 4.7 |
| 5,000 | 82M | 16.4 | 1.491 | 4.4 |
| 6,000 | 98M | 19.9 | 1.465 | 4.3 |

最初的 90 秒把损失从 8.4 降到 2.2。其余 18 分钟把它从 2.2 降到 1.47，故事就是在这较慢的一段里开始变得通顺。下面是其中四次评估时打印的样本，每次都续写 `"Once upon a time"`：

- **第 0 步。** `Samonest pow comb stepped green gi touch wouldn wouldn` 这些 token 几乎是均匀采样出来的。
- **第 500 步。** `, there was a little girl named Lily. She loved to collect things. One day, she found a big box. She opened it and found lots of toys. Lily wanted to show them to her toy store. Lily started to get thermometer.` 开头的套话、人名和语法最先出现。句子之间还没有前后承接。
- **第 2,000 步。** `, there was a little girl called Lucy. She was three years old and loved to explore the world. One day, when she was out on a hot day, she was feeling worried. She was getting her mom's help and said she could go outside and play.` 每句话本身都没问题，句子之间的线索却很松散。
- **第 6,000 步。** `, there was a little girl named Lucy. She had a big, open box. Inside the box, there was a beautiful apron. Lucy loved to wear the apron to help her mom in the garden. One sunny day, Lucy met a friendly ant.`

训练结束后，`uv run scripts/sample.py` 会写出完整的故事。你自己的运行会写出不同的故事。这里的两则都保存在 `runs/samples/` 中。下面这则是脚本写出的三则中的第二则：

> Once upon a time, there was a little bird named Tim. Tim loved to sing and
> play all day. One day, Tim noticed that his tree was not strong. It was
> weak, and it could not spread like the other birds.
>
> Tim was sad. He wanted to fix his weak tree. He tried to tie a knot at the
> top of the tree, but it was still weak. So, he asked his friends for help.
>
> His friends helped him tie the knot. They all worked and fixed the tree. The
> tree became strong again, and every day, Tim sang a beautiful song. Everyone
> was happy, and Tim was happy too.

这一则是所在文件中的第一则，续写的是常见开头以外的提示词，`--prompt "The tiny robot was sad because" --temperature 0.5`。（温度越低，模型越贴近概率最高的 token，第 4 阶段会解释。）

> The tiny robot was sad because he had never been so far away. He looked
> everywhere, but he couldn't find anywhere. He was so sad and he started to
> cry.
>
> Then, he heard a voice. It was a little girl. She said, "Don't worry, I
> will help you find your robot."
>
> The robot was so happy! He started to walk around the house, looking all
> around. He asked the little girl if she wanted to come with him. […]

模型掌握了语法、对话的写法和故事的结构：有人物，有难题，有朋友相助，有圆满的结局。它能跨段落记住名字和目标。它欠缺的东西，在单个句子里看得出来。一棵树 `"could not spread like the other birds"`（不能像别的鸟那样伸展）。一个机器人 `"couldn't find anywhere"`（找不到任何地方）。还有一个小女孩要帮机器人找它的机器人。训练 20 分钟之后，故事写得流畅，却不总是合情合理。

最后 200 步的训练损失为 1.45，验证损失为 1.47。两者持平，所以模型没有在记忆训练集。曲线仍在下降，所以更多的步数会让它进一步降低。更大的模型也会：[2a](02a-moe.md) 中参数为三倍的那个模型，用同样的步数达到 1.39。

## 检查点

每次评估都会写出检查点（checkpoint）`out/base/ckpt.pt`，其中有配置、权重、优化器状态和步数。`--resume` 从它接着训练。这个文件是权重大小的三倍（权重 57 MB，文件 170 MB），因为 Adam 的两个滑动平均各自和模型一样大。

如果检查点已经存在，`train.py` 会拒绝开始，不会覆盖它。传入 `--out`，就能让几次运行并存。

## 练习

1. 用 `--no-compile --no-amp` 运行 300 步，把速度和损失与默认设置比较。然后每次只开一个开关试试。
2. 分别用 `--lr 1e-2` 和 `--lr 1e-4` 训练 1,000 步。两种情况下损失各自怎样变化？
3. 设置 `--warmup 1`，把前 200 步与默认设置比较。
4. 把预算定为五分钟。哪个更好：步数更多的 `--dim 256 --n-layers 4 --n-heads 4 --mlp-dim 688`，还是步数更少的默认模型？预算为一小时呢？
5. 在只有 2M 个 token 的语料上训练，并根据 `log.jsonl` 画出训练损失和验证损失。会发生什么？从哪一步开始？

   ```sh
   mkdir -p data/small && cp data/tinystories/valid.bin data/small/
   head -c 4000000 data/tinystories/train.bin > data/small/train.bin
   uv run scripts/train.py --data data/small --steps 3000 --out out/small
   ```
6. 用 `download_data.py --train-mb 0` 下载整个语料，编码后训练一整夜，共 30,000 步。
7. 自己写出 AdamW，写成以权重、它们的梯度和两个滑动平均为输入的函数，约 15 行。检查它走 100 步的结果与 `torch.optim.AdamW` 一致。

## 实践中

无论规模多大，循环都是这个循环。变的是它周围的东西：

- **数据。** 数万亿个 token 的网页文本、代码和书籍，经过过滤，去掉了重复的内容。它们从许多文件中以流的方式读入，而不是放在单个文件里。
- **并行。** 把批分到许多块 GPU 上，梯度取平均；模型在一块 GPU 上放不下时，模型本身也可能被拆开。
- **精度与核函数。** bfloat16 autocast、编译过的模型，以及由一个 GPU 例程完成的注意力（融合的核函数，kernel），是常见的默认做法，原因就是上面测到的那些。一些最大规模的运行更进一步，大部分矩阵乘法用 8 位浮点数（DeepSeek-V3）。
- **预算。** 学习率这类设置（超参数，hyperparameter）先在小模型上调好，再搬过去用，因为完整的运行只做一次。

大规模的预训练运行，一般都用像这样自己写的循环。Hugging Face 的 `Trainer` 和 `accelerate` 封装的是同样的步骤，主要用于微调。

从这里分出三条支线。[3a](03a-distillation.md) 运行这个循环时，多了第二个模型作为教师模型（teacher），学生模型（student）既从文本学习，也从教师模型的预测学习。[3b](03b-data.md) 从爬取的网页中准备文本，并在上面训练这个模型，以衡量清洗有多大价值。[3c](03c-scaling.md) 以八种规模和四种计算预算训练这个模型。它找出一份预算应当换来多大的模型，并用一个公式回答练习 4。

## 参考文献

- Bengio、Ducharme、Vincent 与 Jauvin（2003），《[A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html)》，Journal of Machine Learning Research 3。用神经网络预测下一个词，网络为每个词学习一个向量。
- Radford 等（2019），《[Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)》，OpenAI。即 GPT-2：数据和模型都很大时，只用下一个 token 预测训练的模型能做到什么。
- Kingma 与 Ba（2014），《[Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)》。Adam：根据梯度和梯度平方的滑动平均，给每个权重各自的步长。
- Loshchilov 与 Hutter（2017），《[Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)》。AdamW：权重衰减直接作用在权重上，与梯度分开。
- Loshchilov 与 Hutter（2016），《[SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983)》。余弦学习率调度。
- Pascanu、Mikolov 与 Bengio（2012），《[On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)》。裁剪梯度的范数。
- Micikevicius 等（2017），《[Mixed Precision Training](https://arxiv.org/abs/1710.03740)》。用 16 位浮点数训练，权重保留为 32 位。
- DeepSeek-AI（2024），《[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)》。有 6710 亿参数的模型，训练时大部分矩阵乘法用 8 位浮点数。
- Eldan 与 Li（2023），《[TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)》。TinyStories：足够小、足够简单的语料，几百万参数的模型也能用它学会写连贯的文本。
- Kaplan 等（2020），《[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)》。损失怎样随模型规模、数据量和计算量下降，呈幂律（power law）。
- Hoffmann 等（2022），《[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)》。计算量固定时，怎样在更大的模型和更多的数据之间分配。
- Karpathy，[nanoGPT](https://github.com/karpathy/nanoGPT)。同样结构的训练循环，用于 GPT-2。
