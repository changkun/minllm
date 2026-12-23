# 3a. 知识蒸馏

代码：[`minllm/distill.py`](../../minllm/distill.py) · 脚本：[`scripts/train.py`](../../scripts/train.py)（`--teacher`）、[`scripts/dump_targets.py`](../../scripts/dump_targets.py) · 测试：[`tests/test_distill.py`](../../tests/test_distill.py) · 日志：[`runs/distill/`](../../runs/distill/)

这是[第 3 阶段](03-pretraining.md)的支线，不是流水线的一步。第 3 阶段只用文本训练模型。蒸馏（distillation）让一个较大的模型（教师模型）对同一段文本作出预测，再用这些预测训练一个小模型（学生模型）。许多小模型就是这样做出来的：手里有一个大模型，但它太慢或太大，没法在需要它的地方运行，于是把它的能力尽可能多地装进一个小模型。在这里，一个 1400 万参数的模型向一个 4200 万参数的模型学习。训练同样的步数，它的结果比只用文本训练时更好。

除了第 3 阶段的东西，它什么都不需要：同样的数据，同样的脚本，再用这个脚本训练一个模型当教师。

## 教师模型多给了什么

在每个位置上，文本给出接下来出现的是哪个 token。这是 4,096 个 token 中的一个，而且有几分偶然：故事接的是 `"girl"`，也完全可以接 `"boy"`。用文本训练的模型，看到的只是一个个这样的结果。每种续写有多大可能，它得从许多次结果中自己推算。

训练好的模型已经做完了这项工作。在同一个位置上问它，它会给每个 token 都回答一个概率。

![教师模型在一句话的三个位置上的预测，以及实际的下一个 token](figures/distill-targets.svg)

在 `"there was a little"` 之后，文本给出的是 *girl*。教师模型给 *girl* 和 *boy* 的概率差不多，也分给 *dog*、*bird* 和 *cat* 一些。在 `"play with her"` 之后，文本碰巧接的是 *red*，教师模型只给了它 0.8%。文本中实际的下一个 token 叫标签（label）。在这里，标签把一个不太可能的转折当成了唯一的答案。在教师模型训练时没有见过的留出故事上，它平均给 6 个 token 超过 1% 的概率；在 63% 的位置上，实际的下一个 token 是它的首选。（这些数由 `scripts/dump_targets.py` 测量。）

学生模型可以用教师模型的整个回答来训练，而不只用那一个 token。这样，每个位置教给它的东西更多，受偶然的影响也更小。这种形式的蒸馏出自 Hinton、Vinyals 与 Dean（2015）。

## 损失

`distill.soft_loss` 衡量学生模型给出的概率离教师模型的有多远。用的量是 KL 散度（KL divergence，又称相对熵）：对每个 token，取两个模型的对数概率之差，乘以教师模型给它的概率，再对所有 token 求和。

```python
student = F.log_softmax(student_logits / T, dim=-1)
teacher = F.log_softmax(teacher_logits / T, dim=-1)
soft = (teacher.exp() * (teacher - student)).sum(-1).mean() * T**2
```

两者一致时，它为零。如果教师模型认定是某一个 token，它就是针对那个 token 的普通交叉熵。所以第 3 阶段的损失是一个特例：教师模型只知道标签。`test_a_certain_teacher_is_a_label` 检查这一点。

温度（temperature）`T` 在比较之前把两个分布都压平。温度高于 1 时，教师模型认为不太可能、但并非不可能的 token 会得到更多权重。分布压平之后，梯度也会变小，大约缩小到原来的 1/`T**2`，式子末尾的因子就是用来补偿它的。这里 `T` 保持为 1，练习会改变它。

`train.py --teacher` 在每个批上运行教师模型，不计算梯度，并用权重 `alpha` 把两个损失混合起来：

```python
logits, loss = model(x, y)                       # 学生模型，以及它在标签上的损失
with torch.no_grad():
    target, _ = teacher(x)                       # 教师模型读同一个窗口
soft = distill.soft_loss(logits, target, T)
objective = alpha * soft + (1 - alpha) * loss
```

`alpha` 为 1 时，学生模型从来见不到标签。它关于文本学到的一切，都来自教师模型。

## 教师模型与学生模型

```sh
uv run scripts/train.py --mlp-dim 4096 --out out/wide                                      # 教师模型
uv run scripts/train.py --teacher out/wide --out out/distilled                             # 一半文本，一半教师模型
uv run scripts/train.py --teacher out/wide --alpha 1.0 --out out/distilled-teacher-only    # 只从教师模型学习
```

教师模型就是第 3 阶段的模型，只是 MLP 的宽度是原来的四倍，共 42.5M 参数。它同样训练 6,000 步，用时 38 分钟，最终验证损失为 1.387。（支线 2a 也训练了同一个模型，作为它的宽模型参照。如果 `out/wide` 已经存在，就跳过第一条命令：`train.py` 不会覆盖已有的运行。）

学生模型是第 3 阶段的 14.2M 模型，没有任何改动。它和第 3 阶段的参考运行从同样的随机权重出发，按同样的顺序读同样的批，所以几次运行可以逐步比较。唯一的区别，是要求学生模型预测什么。

![学生模型的验证损失：只从文本学习、从文本和教师模型学习、只从教师模型学习](figures/distill-loss.svg)

每一行是一个训练好的模型，后面是它最终的损失和训练所用的时间：

| 14M 模型，6,000 步 | 验证损失 | 分钟 |
|---|---|---|
| 只从文本学习，第 3 阶段的运行 | 1.465 | 19.9 |
| 一半文本，一半教师模型 | 1.418 | 33.7 |
| 只从教师模型学习 | 1.445 | 31.9 |
| 教师模型，42M | 1.387 | 38.2 |

无论模型用什么训练，验证损失始终是留出文本上普通的交叉熵。

**学生模型朝教师模型走完了 60% 的路。** 模型相同，数据相同，步数也相同。用混合的损失训练，它最终比只用文本训练时低 0.047，而教师模型低 0.078。从第一次评估起它就领先：第 500 步时它的损失为 2.08，没有教师模型时为 2.22。

**只靠教师模型，就足以学会语言。** `alpha` 为 1 时，从来没有人告诉学生模型下一个 token 实际是什么。它最终的损失仍然低于只用文本训练的模型。训练初期它是三者中最快的，500 步后为 2.02。在第 3,500 步到第 4,000 步之间，混合两种损失的那次运行超过了它。一个可能的原因是，教师模型在有些地方是错的，只模仿它的学生模型会把这些错误也学过来。标签虽有噪声，却来自文本本身。

**给同样的时间，只用文本的模型胜出。** 每一个批都要先等教师模型作出预测，所以每一步花的时间是原来的 1.7 倍。如果让一次运行在 20 分钟后结束，也就是第 3 阶段参考运行的时间，它能走 3,550 步：

```sh
uv run scripts/train.py --teacher out/wide --steps 3550 --out out/distilled-20min
```

它最终为 1.481。把同样时间花在 6,000 步文本上的模型，最终为 1.465。带教师模型的一步，比不带的一步更有价值，但不到 1.7 倍。

**而且教师模型得先训练出来**，这花了 38 分钟。蒸馏并不让训练更便宜。它带来的好处是，在给定的步数下得到一个更好的小模型。如果这个小模型以后要运行很多次，这就划算，因为训练的代价只付一次。学生模型的大小是教师模型的三分之一，生成也更快。

蒸馏出来的模型写的故事和其他模型差不多（`uv run scripts/sample.py --ckpt out/distilled/ckpt.pt`，下面是三则中的第一则，保存在 `runs/samples/` 中）：

> Once upon a time, in a small town, there was a boy named Tim. Tim was a
> tough boy who loved to play with his toy missile. He had a toy missile that
> he played with every day.
>
> One day, Tim and his friends went to the park. They played on the swings,
> slide, and seesaw. The sun was out, and it was very warm. But then, Tim
> dropped his missile, and it rolled away. Tim's friends tried to catch it,
> but it was too fast. […]

## 练习

1. 分别用 `--temperature 2` 和 `--temperature 4` 训练。哪个有帮助？前 500 步里，学生模型在文本上的损失怎样变化？
2. 分别用 `--alpha 0.9` 和 `--alpha 0.1` 训练。这篇笔记中学生模型的两次运行，`alpha` 分别是 0.5 和 1。最好的混合比例在哪里？
3. 把学生模型变小：`--dim 192 --n-layers 4 --n-heads 4 --mlp-dim 512`。分别带教师模型和不带教师模型训练它。收益比 14M 学生模型的大还是小？两者各自离教师模型有多远？
4. 另一种形式的蒸馏只需要教师模型写的文本，不需要它的预测。用教师模型写出几百万个 token 的故事（`sample.py --ckpt out/wide/ckpt.pt`，分批进行），像 `encode_data.py` 编码 TinyStories 那样编码它们，再用 `--data` 在上面训练一个学生模型。另外用同样数量的真实文本 token 训练一个学生模型，与它比较，做法同第 3 阶段的练习 5。
5. 换一个更差的教师模型：第 3 阶段的参考模型本身，`--teacher out/base`，学生模型与它大小相同。如果教师模型并不比学生模型最终能达到的更好，学生模型还能从它那里学到东西吗？
6. 做完支线 [2a](02a-moe.md) 和 [10a](10a-quantization.md) 之后：让混合专家模型来教学生模型，或者让舍入到 4 位的宽模型来教。这对学生模型有影响吗？

## 实践中

- **两种形式。** 像这里这样匹配教师模型的预测，需要教师模型的概率，两个模型还要共用一个词表。在教师模型写出的文本上训练，这两样都不需要。如今语言模型常用的是后一种，因为教师模型往往要通过 API 使用，API 返回的是文本，而不是每个 token 的概率。第 3 阶段的数据 TinyStories 本身就是这样的数据集。它的故事由 GPT-3.5 和 GPT-4 写成，第 3 阶段所用的版本则只由 GPT-4 写成。
- **大模型的小版本。** DistilBERT 和 DistilGPT2 是通过匹配预测做出来的。DeepSeek-R1 的蒸馏版本是一些较小的公开模型，又在这个大模型写出的文本上继续训练过。
- **代价。** 每个训练样本都要运行一次教师模型。它的预测也可以只算一次并存下来，每个位置只保留最大的几个。
- **与量化相比。** 两者都让模型运行起来更便宜。量化保留原来的模型，用更少的位存储它的数。蒸馏则训练一个更小的模型。两者可以结合：蒸馏出来的模型也会被量化。

## 参考文献

- Buciluǎ、Caruana 与 Niculescu-Mizil（2006），《[Model Compression](https://doi.org/10.1145/1150402.1150464)》，KDD。用一个大型集成（ensemble）的输出训练一个小模型。
- Hinton、Vinyals 与 Dean（2015），《[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)》。今天所说的蒸馏：以教师模型的整个分布为目标，并用温度把它变得平缓。
- Kim 与 Rush（2016），《[Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)》。在教师模型生成的文本上训练的蒸馏，不需要读取它的概率。
- Sanh 等（2019），《[DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108)》。用蒸馏预训练的语言模型，比它的教师模型小 40%。
- Eldan 与 Li（2023），《[TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)》。TinyStories，即第 3 阶段的数据，由 GPT-3.5 和 GPT-4 写成。第 3 阶段用的是只由 GPT-4 写成的版本。
- DeepSeek-AI（2025），《[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)》。一个大型推理模型（reasoning model），与在它写出的文本上微调的几个小模型一同发布。
