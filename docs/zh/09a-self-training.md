# 9a. 自训练

代码：[`minllm/selftrain.py`](../../minllm/selftrain.py)、[`minllm/rl.py`](../../minllm/rl.py) · 脚本：[`scripts/self_train.py`](../../scripts/self_train.py) · 测试：[`tests/test_selftrain.py`](../../tests/test_selftrain.py) · 日志：[`runs/self/`](../../runs/self/)

这是[第 9 阶段](09-rlvr.md)的支线，不是流水线的一步。让模型回答许多题，留下对的回答，把它们当作数据来微调模型，再让新的模型回答一遍。这个循环叫做自训练。它比第 9 阶段的强化学习方法 GRPO 简单，GRPO 还会从错的回答中学习。在下面的实验中，自训练对故事模型有效，对数学题毫无作用。这篇笔记对两者都做测量，并解释为什么不同。

这个想法有好几个名字。STaR（Zelikman 等，2022）把它用在写出推理过程的语言模型上。Llama 2（Touvron 等，2023）称它为拒绝采样微调（rejection sampling fine-tuning），挑选回答的是在人的偏好上训练出的奖励模型。Llama 2 的 RLHF 在最初几轮只用了这一种方法，后来才加上 PPO。在游戏对弈中，它叫专家迭代（expert iteration）。

## 循环

`scripts/self_train.py` 的一轮（有删减）：

```python
prompts, replies, texts = rl.rollout(model, tok, conversations, samples, max_new_tokens)   # 1. 回答
scores = [score(example, text) for example, text in ...]                                   # 2. 验证
kept = selftrain.keep(texts, scores, finished, samples, per_prompt=2)                      # 3. 留下对的
x, y, _ = rl.batch(prompts[kept], replies[kept], device)                                   # 4. 在它们上面微调
loss = F.cross_entropy(rl.target_logits(model, x, y), y[y != -100])
```

第 1 步和第 2 步是第 9 阶段的：采样回答，再用验证器检查，验证器就是给回答打分的那段程序。第 3 步留下最好的，第 8 阶段也这样做过，用的是奖励模型。第 4 步是第 6 阶段的损失，用在模型自己的回答上。能微调模型、又能检查答案的人，就能运行它。

什么算对，`selftrain.keep` 卡得很严。一个回答只有在模型把它写完、而且得分为 1 时才会留下：指定词全部用上，或者数是对的。每个提示词至多留下两个不同的回答，免得容易的提示词把其余的挤掉。

与 GRPO 相比，有两点不同：

- **从什么中学习。** GRPO 用每一个回答。比同一个提示词的其他回答好的，变得更可能；比它们差的，变得更不可能。自训练只用正确回答，权重全都相同，其余的丢掉。
- **离开多远。** 模型训练所用的文字是它自己刚刚写出的，所以它不会离自己原本的写法太远。GRPO 要做到这一点，得加上 KL 惩罚，即离开起点模型所要付的代价。

两者有同样的局限：一道题如果每个回答都错，两种方法都学不到东西。

## 故事模型

这篇笔记从[第 6 阶段](06-finetuning.md)的两个模型出发：这里用 `out/sft-words`，数学题用 `out/sft-gsm8k-lora`。比较时还需要第 9 阶段的模型和第 7 阶段的评估结果。

```sh
uv run scripts/self_train.py --task words      # 6 轮，每轮 1,600 个提示词 x 4 个故事，13 分钟
uv run scripts/evaluate.py --model out/self-words --task words
uv run scripts/evaluate.py --model out/self-words --task taste --temperature 1
uv run scripts/analyze_stories.py --models sft-words,grpo-words,grpo-words-kl,self-words --out runs/self/stories.json
```

起点模型是第 6 阶段微调后的故事模型，它用上 40% 的指定词。这次运行一共采样 38,400 个故事。第 9 阶段的 GRPO 起点相同，故事数也相同，所以两者可以比较。

故事用上了每一个指定词并且写完了，才算写对。留出得分是在从不用来训练的提示词上测得的指定词使用率。下表每行是一轮，第 0 行是起点模型：

![两个任务上，自训练与 GRPO 的留出得分对照已采样的回答数](figures/self-rounds.svg)

| 轮 | 6,400 个故事中写对的故事 | 有写对的故事的提示词 | 留下的个数 | 留出得分 |
|---|---|---|---|---|
| 0 | | | | 37.4% |
| 1 | 12.7% | 32.0% | 729 | 48.5% |
| 2 | 20.5% | 44.1% | 1,072 | 53.7% |
| 3 | 26.0% | 51.9% | 1,305 | 56.5% |
| 4 | 31.3% | 59.2% | 1,537 | 59.7% |
| 5 | 34.8% | 62.9% | 1,665 | 62.5% |
| 6 | 39.0% | 67.5% | 1,826 | 64.7% |

**它有效，但比 GRPO 慢。** 在 1,000 个测试提示词上，模型从 39.6% 升到 68.7%，提高 29.1 个百分点，区间为 26.5 到 31.7。GRPO 用同样数量的故事达到了 93.6%。每一轮之后模型都更好，写对的故事也更多，所以下一轮可学的东西更多。即便如此，提高的幅度还是在缩小：先是 11 个百分点，然后是 5 个，再往后是 3、3、3 和 2 个。

**它采样的东西，用上的很少。** 第一轮的 6,400 个故事中留下了 729 个。三个指定词用上了两个的故事，和一个都没用上的故事一起被丢掉。GRPO 从这样的故事中也能学习，因为它总比同组的其他故事好一些或差一些。

**它不钻检查的空子。** 下表像第 9 阶段那样，测量每个模型采样的 1,000 个故事。怪异度是预训练故事模型给这些故事的损失：

![起点模型、GRPO、带 KL 惩罚的 GRPO 与自训练的指定词使用率、被截断的故事和怪异度](figures/self-stories.svg)

| 采样的 1,000 个故事 | 指定词使用率 | 被截断的故事 | 怪异度 |
|---|---|---|---|
| 微调后的起点模型 | 25% | 2% | 1.55 |
| GRPO | 96% | 77% | 3.15 |
| GRPO，LoRA 加 KL 惩罚 | 65% | 3% | 1.70 |
| 自训练 | 63% | 2% | 1.86 |

GRPO 的得分是靠把词一直重复到 token 上限赢来的，要有 KL 惩罚才能继续写故事。自训练没有惩罚项，最终与带惩罚的那次运行打平：在测试提示词上是 68.7% 对 70.2%，差别在噪声之内。它的故事有结尾。在预训练模型看来，它们比带惩罚的那次运行的故事稍怪一点，比普通 GRPO 的故事则远没有那么怪。被要求用 *mole* 和 *protect* 时：

> Once upon a time, there was a little mole named Tim. Tim lived in a small
> hole in the ground. He had a friend named Sam. Sam was a strong mole. They
> liked to play together in the sun. One day, Tim was playing with his
> friend, Sam. […] Tim said, "Sam, I protect you. I protect you from being
> strong and brave." Sam was happy to hear this.

原因很可能在于每种方法用什么来训练。GRPO 朝着得分更高的东西推，每走一步就推得更远，于是走到了任何故事模型都不会写的文字。自训练提高的，只是模型已经完整写出过的故事的概率。怪异度仍在上升，六轮中从 1.55 升到 1.86。练习 4 会继续追踪它。

## 0.5B 模型做 GSM8K

```sh
uv run scripts/self_train.py --task gsm8k     # 2 轮，每轮 480 道题 x 8 个回答，40 分钟
uv run scripts/evaluate.py --model out/self-gsm8k --task gsm8k
```

起点模型仍然与 GRPO 的相同：第 6 阶段在 GSM8K 的解答上微调过的 0.5B 模型。GSM8K 是一套小学数学应用题，这个模型能解出 36.6% 的测试题。一轮采样 3,840 个回答，与 GRPO 的整次运行一样多，一共两轮。留出得分是模型在 200 道从不用来训练的题上的解题率：

| 轮 | 3,840 个回答中的正确回答 | 有正确回答的题 | 留下的个数 | 留出得分 |
|---|---|---|---|---|
| 0 | | | | 46.5% |
| 1 | 32.9% | 72.3% | 611 | 42.5% |
| 2 | 34.2% | 72.7% | 627 | 45.5% |

![公开模型、微调后的模型、GRPO 之后以及自训练之后的模型在 GSM8K 测试题上的解题率](figures/self-gsm8k.svg)

```
out/sft-gsm8k-lora             36.6% ± 2.6%
out/self-gsm8k                 35.4% ± 2.6%
difference -1.2%, 95% interval -3.7% to +1.1%: within noise
```

**在这里它毫无作用。** 两轮用了 40 分钟和 GRPO 两倍的回答，模型解出的测试题和之前差不多一样多。GRPO 只用一半的回答就提高了 5.9 个百分点。它最终比自训练高 7.1 个百分点，区间为 4.5 到 9.9。采样回答的正确率几乎没动，从 32.9% 到 34.2%。在 GRPO 下，它从 31% 升到了 57%。留出得分先降后升，但 200 道题太少，从中看不出什么。

这只是一种设置的结果。两轮分别是 77 步和 79 步，学习率为 1e-4，是第 6 阶段所用的一半，两者都没有调过。更大的步长、更多的轮数，或者像 STaR 那样从起点模型重新训练，也许会更好。

**两个任务为什么不同。** 写对的故事与写错的故事，对每个提示词都是同一种不同：它的用词取自指令。模仿写对的故事，学到的就是这一点。一道数学题的正确解答和错误解答却看起来很像。它们形式相同，长度差不多，步骤的种类也相同，只在一两个数上分开，而原因每道题都不一样。所以在正确解答上微调，教给模型的大多是它已经在做的事。第一轮中，它在留下的回答上的损失平均为 0.44，远低于它在 GSM8K 原有解答上的 0.59。

GRPO 会比较。它的优势是回答的奖励减去所在组的均值，所以正确回答和错误回答共有的东西大多相互抵消，剩下的指向两者不同的地方。自训练提高留下的回答中所有内容的概率，而其中大部分本来就没有问题。

## 练习

1. STaR 每一轮都重新从起点模型出发，在这一轮留下的回答上微调它；这个脚本则接着训练上一轮的模型。把它改过来。在指定词任务上，六轮之后哪一种走得更远？
2. 分别用 `--samples 2 --prompts 3200` 和 `--samples 16 --prompts 400` 运行指定词任务。故事的总数不变。有写对的故事的提示词所占的比例会怎样？得分呢？
3. 分别用 `--per-prompt 1` 和 `--per-prompt 4` 运行。模型做起来容易的提示词会把其他提示词挤掉吗？
4. 在指定词任务上运行 20 轮，然后从得到的模型采样故事（`evaluate.py --task taste --temperature 1`），用 `analyze_stories.py` 测量它们。得分会变平吗？到那时怪异度是多少？
5. 把至少用上一半指定词的故事也留下。模型因此学得更快了，还是只是没那么准确了？
6. 从公开的 0.5B 模型出发，配上新的适配器：`--task gsm8k --model qwen --lora 16 --max-new-tokens 512`。它用自己的长篇写法写出正确解答。它能超过自己的 46.8% 吗？
7. 在 GSM8K 上先运行一轮自训练，再从得到的模型出发运行 GRPO（`grpo.py --task gsm8k --model out/self-gsm8k`）。Llama 2 也是这个顺序，只是后一步用 PPO。在回答数相同的条件下，两者合用比单用其中任何一种更好吗？

## 实践中

- **它适合最先尝试。** 它需要样本、一道筛选和微调，不需要强化学习的代码。留下的回答就是一个数据集，可以阅读、清洗、与其他数据混合，也可以重复使用。
- **裁判各不相同。** 在这里它是一段程序。代码用测试；数学用已知的答案，STaR 就是这样。RLHF 用奖励模型，如第 8 阶段。
- **它有局限，上面各轮已经显示出来。** 它只从至少答对一次的提示词中学习。采样的东西它只用上一小部分，后面各轮的提高也比第一轮少。故事还会变得更相像：自训练后的模型写的故事，有 61% 以同样的六个词开头，起点模型是 47%。
- **同样的样本，强化学习用得更充分。** 它也从错的回答中学习，并把回答相互比较。它还能写到模型一开始写不出的回答。第 9 阶段说明，这可以让模型变好，也可能带来 reward hacking。

## 参考文献

- Anthony、Tian 与 Barber（2017），《[Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439)》。专家迭代：下棋的模型靠搜索找到更好的走法，再训练它模仿这些走法，如此反复。
- Zelikman 等（2022），《[STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465)》。STaR：语言模型自己写出推理过程，得出正确答案的就留下来微调，一轮接一轮。
- Touvron 等（2023），《[Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)》。Llama 2 后训练中的拒绝采样微调，由奖励模型挑选回答。
- Yuan 等（2023），《[Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825)》。数学题上的拒绝采样微调：提高多少，取决于留下了多少个互不相同的正确解答。
- Gulcehre 等（2023），《[Reinforced Self-Training (ReST) for Language Modeling](https://arxiv.org/abs/2308.08998)》。同一个循环分成两步：用模型的回答扩充数据集，再用其中通过筛选的部分改进模型。
