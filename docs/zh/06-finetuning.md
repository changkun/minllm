# 6. 微调

代码：[`minllm/chat.py`](../../minllm/chat.py)、[`minllm/lora.py`](../../minllm/lora.py)、[`minllm/tasks.py`](../../minllm/tasks.py)、[`minllm/checkpoint.py`](../../minllm/checkpoint.py) · 脚本：[`scripts/finetune.py`](../../scripts/finetune.py) · 测试：[`tests/test_lora.py`](../../tests/test_lora.py)、[`tests/test_tasks.py`](../../tests/test_tasks.py)、[`tests/test_checkpoint.py`](../../tests/test_checkpoint.py)、[`tests/test_pretrained.py`](../../tests/test_pretrained.py)

预训练让模型知道文本是什么样子。微调教它该做什么：在体现所需行为的样本上接着训练。在这一阶段之前，请故事模型写一个故事，它会把这个请求当成某个故事的中间部分。微调 11 分钟之后，它就会回答这个请求。在文献中，这一步称为监督微调（supervised fine-tuning，SFT）；样本是指令及其回答时，也称为指令微调（instruction tuning）。

训练的一步与第 3 阶段相同，变的是它周围的三件事。数据是对话。损失只计算回答部分。学习率是原来的三分之一到百分之一，因为权重已经不错，只需要调整。第四处改动是可选的：不训练原有的全部权重，而只训练一小组新加的权重。

## 两个任务

后面的各个阶段都要有任务可做。任务有两个，每个模型一个。

**指定词任务，用于 14M 模型。** `"Write a short story using these words: garden, kitten."`（用这几个词写一个短故事。）样本直接从 TinyStories 中截取：取一个故事，挑出其中一到三个不太常见的词，要求写一个用到这些词的故事。那么原来的故事就是一个正确答案。`tasks.words_examples` 从训练文本中做出 436,157 个这样的样本。这些词有没有出现，用程序就能检查，后面的阶段要依靠这一点。

**GSM8K，用于 0.5B 模型。** 7,473 道小学数学应用题，每道都有完整的解答，以一行 `#### 18` 结尾。它是常用的基准，也就是用来比较各个模型的一组固定题目，另有 1,319 道题的测试集。这里又从训练题中留出 200 道，训练从不接触它们，下文的留出损失就在其中 160 道上测量。

## 只学回答

用第 5 阶段的对话格式写成的对话，大部分内容并不需要模型学着去写。指令是给定的，指令周围的格式也是给定的。只有回答才是要教的行为。

![一段训练对话，逐个 token 显示，目标 token 填了色](figures/finetuning-targets.svg)

`chat.training_example` 返回一段对话的 token id，以及与之对应的标签。在模型应当学会生成某个 token 的地方，标签就是这个 token 本身；其他地方都是 `-100`，即损失忽略的值。回答末尾的 `<|im_end|>` 也是目标。漏掉它是常见的错误，那样模型学会了回答，却永远学不会停下。测试 `test_training_example_learns_only_the_replies` 解码这些标签，检查它们拼出的正是各个回答及其结尾，没有别的。

一个批里的样本长短不一，在右侧填充，填充处的标签为 `-100`。训练不需要为此再加掩码：填充位于真实 token 之后，而因果掩码本来就让每个 token 看不到它后面的东西。

略去不学的位置，还省下了输出层的大部分代价。第 5 阶段发现，在 0.5B 模型上，这一层每个位置有 151,936 个 logit，占去了训练内存的很大一部分。`Transformer.hidden` 返回进入输出层的那些向量，训练的一步只在有目标的位置上应用输出层：

```python
h = model.hidden(x)                     # (batch, seq, dim)，所有位置
learn = y != -100
logits = model.lm_head(h[learn])        # (targets, vocab)，只在要学习的位置
loss = F.cross_entropy(logits, y[learn])
```

## LoRA

训练较大那个模型的全部 4.94 亿个权重是可行的，但代价很高。每个权重要一个梯度和两个滑动平均。连同权重本身，合计 8 GB，这还不算前向计算的中间结果，也就是激活（activation）。模型每保留一个变体，就要一个 1 GB 的文件。

LoRA（low-rank adaptation，低秩适配）训练的东西要小得多。微调把权重矩阵 `W` 变成 `W + ΔW`。LoRA 假设 `ΔW` 用不着完整矩阵那么大的自由度，因为适应一个任务只让模型在少数几个方向上移动。所以把 `ΔW` 写成两个窄矩阵的乘积 `B A`。两个矩阵窄的那一边长度都是 `r`，也就是秩，图中是 16：

![冻结的权重矩阵，加上两个经过训练的窄矩阵的乘积](figures/finetuning-lora.svg)

```python
y = base(x) + (x @ A.T) @ B.T * (alpha / r)
```

`W` 是冻结的。`A` 的初始值是很小的随机数，`B` 的初始值是零，所以两者的乘积起初为零，训练恰好从预训练模型出发。系数 `alpha / r` 决定更新的大小，本仓库一直取 2。每个块的全部七个线性层都用 `r = 16` 时，模型训练 880 万个数，占它权重的 1.8%。一层上的这样一对矩阵，叫作适配器（adapter）。

`minllm/lora.py` 约 80 行，其中两个函数在这一阶段之外也很重要：

- `enable(model, False)` 关掉适配器，模型算出的就是预训练模型算出的结果。强化学习需要把起点模型当作参照，让训练中的模型不离它太远。这个函数提供了这个参照，又不必在内存中再存一份模型。
- `merge(model)` 把 `B A` 乘上那个系数，加进 `W`，并去掉适配器。留下的是一个普通的模型，可以导出使用。

需要保存的只有适配器：35 MB，而它们所属的模型有 1 GB。

## 运行

```sh
uv run scripts/finetune.py --task words               # 14M 模型，全部权重，11 分钟
uv run scripts/finetune.py --task gsm8k --lora 16     # 0.5B 模型，用 LoRA
uv run scripts/finetune.py --task gsm8k               # 0.5B 模型，全部权重
uv run scripts/finetune.py --task gsm8k --lora 16 --keep-pool --steps 60 --out out/pool-check   # 任由内存池增长
uv run scripts/chat.py --model out/sft-words --prompt "Write a short story using these words: garden, kitten."
```

### 故事模型学会遵循指令

这次运行共 2,000 步，每步 64 段对话，学习率 3e-4，用时 11 分钟。下面是微调前后对同一条指令的回答，指令要求用上 *mole* 和 *protect* 两个词。每个 token 都取最可能的那个，这叫贪心解码（`chat.py --temperature 0`，保存在 `runs/samples/` 中）：

> **微调前。** The mole was so happy that he had found a way to make the
> story. He thanked the wise old owl for the words and flew away.

> **微调后。** Once upon a time, there was a little mole. The mole lived in a
> hole in the ground. He had many friends, but his best friend was a big,
> strong lion. One day, the mole and the lion were playing near the hole. The
> mole said, "I want to protect my friends. […]"

基础模型（base model）从没见过对话格式，把指令当作某个故事的中间部分。微调后的模型则回答指令。回答得怎样，下表用下一阶段的评估脚本在 1,000 条留出指令上统计：

| | 指定词使用率 | 指定词全部用上的比例 |
|---|---|---|
| 基础模型 | 6.5% | 2.5% |
| 微调后的模型 | 39.6% | 20.5% |

微调教会了模型格式，以及任务的一部分。五次中有四次，故事仍然漏掉某个词。更多的微调大概会有帮助。第 9 阶段走的是另一条路：直接为用上这些词而奖励模型。

### 0.5B 模型用两种方式学 GSM8K

两次运行都是 900 步，每步 8 道题，约等于把训练集过一遍。一次用 LoRA，一次训练全部权重。

![两次运行的留出题目上的损失、训练的权重数、用时、内存和文件大小](figures/finetuning-gsm8k.svg)

| | LoRA，秩 16 | 全量微调 |
|---|---|---|
| 训练的权重数 | 8.8M | 494M |
| 学习率 | 2e-4 | 1e-5 |
| 留出题目上的损失（起点为 0.831） | 0.586 | 0.600 |
| 用时 | 9.9 分钟 | 19.8 分钟 |
| 每秒 token 数 | 2,600 | 1,250 |
| 内存池峰值 | 14 GB | 25 GB |
| 保存的文件 | 35 MB | 988 MB |

LoRA 用一半的时间，内存略多于一半，最终的损失还略低一些。这里比较的是两组默认设置，两种方法都没有调过。更大的学习率很可能让全量微调在同样的步数内走得更远。练习 5 则看看学习率大得过头时会怎样。

两次运行学到了什么，看一个回答就知道。下面是同一道留出题目在微调前后的回答，照运行时打印的原样（`runs/sft-gsm8k-lora/console.log`）：

> **微调前。** To determine the number of Kia vehicles on the lot, we can
> follow these steps: 1. **Total number of vehicles on the lot**: 400
> vehicles. 2. **Number of Dodge v**[…]

> **微调后，用 LoRA。** There are 400/2=200 Dodge vehicles on the lot. There are
> 200/2=100 Hyundai vehicles on the lot. Thus, there are 100/2=50 Kia vehicles
> on the lot. #### 50

公开模型用它自己的风格长篇解释。微调后的模型写得像 GSM8K 的参考解答：几行简短的算式，最后是 `####`。这正是损失所要求的，因为损失衡量的就是模型对参考解答预测得有多好。

它的数学是否变好了，是另一个问题。下一阶段来测量，而下降的损失所提示的答案是错的。

### 越积越满的内存池

这两次运行最初的尝试，都在第 5 阶段设定的 26 GB 上限处因内存不足错误而中止。原因出在 PyTorch 分配内存的方式上。它把释放出来的 GPU 内存留在一个池子里，而一个内存块多半只会重新用于同样大小的张量。样本长度不一，每一步的张量都是新的大小，于是池子里堆满了再也用不上的内存块。选项 `--keep-pool` 不清理内存池。加上它时，10 步之后，LoRA 运行持有 2.0 GB 的张量，内存池为 17.6 GB；50 步之后，内存池为 22.3 GB（`runs/pool-check/`）。函数 `common.free_memory` 清空内存池。`finetune.py` 每四步调用它一次，这让 LoRA 运行的内存池保持在 15 GB 以下。预训练从没遇到这个问题，因为它的所有批都是同一个形状。

## 练习

1. 在 `chat.training_example` 中把 `<|im_end|>` 从目标里去掉，把故事模型微调 300 步，然后和它对话。写到故事结尾时，它会做什么？
2. 在每个 token 上训练，而不只在回答上训练（`labels = ids`）。比较回答部分的留出损失，以及 0.5B 模型上一步所用的内存。
3. 用 `--lora 16`，通过 LoRA 微调故事模型。它离全量微调有多近？再试试秩 2 和秩 64。
4. 在 `LoRALinear` 中，用随机数而不是零来初始化 `B`。第 0 步的留出损失是多少？为什么这是一个糟糕的起点？
5. 用预训练的学习率 `--lr 1e-3`，对 0.5B 模型做训练全部权重的微调。观察留出损失。

## 实践中

Hugging Face 的 `peft` 为任意模型提供 LoRA 及其变体，`trl` 的 `SFTTrainer` 封装了这一阶段的循环。QLoRA 把冻结的权重存成 4 位，内存是 16 位权重的四分之一，所以同一台笔记本电脑装得下更大的模型。关于[量化](10a-quantization.md)的支线做出了这样的权重，它的一道练习把这里的适配器装到这些权重上。不同任务的适配器可以分别保存、随时切换，也可以在同一份基础模型上同时提供服务。支线 [6a](06a-tool-calling.md) 用这一阶段的配方，教 0.5B 模型调用计算器。

这一阶段常见的错误出在数据上：对话格式与模型训练时所用的格式差一个换行符，漏掉了结束 token，或者目标里包含了提示词。这三种情况下，训练都照常进行，毫无报错，模型的表现却很古怪。只要把模型实际在学的内容解码出来看一看，三种错误都能发现。

## 参考文献

- Howard 与 Ruder（2018），《[Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146)》。把微调预训练语言模型作为适用于新任务的通用方法。
- Wei 等（2021），《[Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652)》。指令微调：在许多写成指令的任务上微调，能让模型遵循新的指令。
- Ouyang 等（2022），《[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)》。InstructGPT：在示范数据（demonstrations）上做监督微调，作为后训练（post-training）的第一步。
- Wang 等（2022），《[Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560)》。由语言模型写出的指令数据。
- Hu 等（2021），《[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)》。LoRA：冻结的权重矩阵，加上一个经过训练的低秩更新。
- Dettmers 等（2023），《[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)》。QLoRA：同样的适配器，装在冻结权重以 4 位存储的模型上。
- Cobbe 等（2021），《[Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)》。GSM8K，即 0.5B 模型在其上微调和测试的小学数学应用题。
- Hugging Face，[peft](https://github.com/huggingface/peft)。实践中用于 LoRA 及其变体的库。
