# 9a. 自训练

代码：[`minllm/selftrain.py`](../../minllm/selftrain.py)、[`minllm/rl.py`](../../minllm/rl.py) · 脚本：[`scripts/self_train.py`](../../scripts/self_train.py) · 测试：[`tests/test_selftrain.py`](../../tests/test_selftrain.py) · 日志：[`runs/self/`](../../runs/self/)

这是[第 9 阶段](09-rlvr.md)的支线，不是流水线的一步。第 9 阶段让模型把一个提示词回答几次，让程序检查这些回答，再用一步策略梯度提高较好回答的概率。自训练保留前两步，把第三步换成更简单的做法：留下对的回答，把它们当作数据，在上面微调。然后由变好了的模型再回答一遍。

这是一个老想法，有好几个名字。在语言模型的推理上，它叫 STaR（Zelikman 等，2022，arXiv:2203.14465）。Llama 2（Touvron 等，2023，arXiv:2307.09288）称它为拒绝采样微调（rejection sampling fine-tuning），由奖励模型当裁判；它的 RLHF 在最初几轮只用了这一种方法，PPO 是后来才加上去的。在游戏对弈中，它叫专家迭代（expert iteration）。

它需要第 6 至 9 阶段：微调后的模型、验证器和 rollout。

## 循环

`scripts/self_train.py` 的一轮：

```python
prompts, replies, texts = rl.rollout(model, tok, conversations, samples, max_new_tokens)   # 1. 回答
scores = [score(example, text) for example, text in ...]                                   # 2. 验证
kept = selftrain.keep(texts, scores, finished, samples, per_prompt=2)                      # 3. 留下对的
x, y, _ = rl.batch(prompts[kept], replies[kept], device)                                   # 4. 在它们上面微调
loss = F.cross_entropy(rl.target_logits(model, x, y), y[y != -100])
```

其中没有一样是新的。第 1 步和第 2 步是第 9 阶段的。第 3 步就是第 8 阶段那种从 N 个中挑最好的（best-of-N）做法，评判的是程序，而不是奖励模型。第 4 步是第 6 阶段的损失，用在模型自己的回答上。这种方法吸引人的地方就在这里：谁能微调、能检查答案，谁就能运行它。

什么算对，`selftrain.keep` 卡得很严。一个回答只有在模型自己把它写完、而且得分为 1 时才会留下：指定词全部用上，或者数是对的。同一个提示词的回答中，相同的文字只算一次，至多留下两个，这样模型做起来容易的提示词就不会把其余的挤掉。

与 GRPO 相比，有三点不同：

- **信用分配。** GRPO 用每一个回答来推动模型：比同一个提示词的其他回答好的，把它推高；比它们差的，把它压低。自训练只用正确回答，权重全都相同，错误回答则丢掉。没有什么被压低。
- **距离。** 模型训练所用的文字是它自己刚刚写出的。这让它离自己原本的写法不远，不需要惩罚项把它拴在那里。
- **学不到东西的地方。** 一个提示词如果在所有尝试中都没有得到正确回答，就什么也教不了。GRPO 有同样的局限，表现为每个回答得到的奖励都相同的组。

## 故事模型

```sh
uv run scripts/self_train.py --task words      # 6 轮，每轮 1,600 个提示词 x 4 个故事，13 分钟
uv run scripts/evaluate.py --model out/self-words --task words
uv run scripts/evaluate.py --model out/self-words --task taste --temperature 1
uv run scripts/analyze_stories.py --models sft-words,grpo-words,grpo-words-kl,self-words --out runs/self/stories.json
```

起点模型是第 6 阶段微调后的故事模型，它用上 40% 的指定词；这次运行一共采样 38,400 个故事。这两项都与第 9 阶段的 GRPO 相同，所以两者可以按回答数比。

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

故事用上了每一个指定词并且写完了，才算写对。留出得分是指定词使用率，与第 9 阶段相同。

**它有效，但比 GRPO 慢。** 在 1,000 个测试提示词上，模型从 39.6% 升到 68.7%，提高 29.1 个百分点，区间为 26.5 到 31.7。GRPO 用同样数量的故事达到了 93.6%。这个循环的确能自己供给自己：模型变好，写对的故事就更多，所以每一轮可学的东西都比上一轮多。即便如此，提高的幅度还是在缩小：先是 11 个百分点，然后是 5 个，再往后是 3、3、3 和 2 个。

**它采样的东西，用上的很少。** 第一轮的 6,400 个故事中留下了 729 个。三个指定词用上了两个的故事，和一个都没用上的故事一起被丢掉。GRPO 则连这样的故事也能从中学习：它比同组的其他故事好，或者差，无论哪种情况都会推动模型。

**它不作弊。** 按第 8 和第 9 阶段的办法测量，这些故事是这样的：

![起点模型、GRPO、拴着缰绳的 GRPO 与自训练的指定词使用率、被截断的故事和怪异度](figures/self-stories.svg)

| 采样的 1,000 个故事 | 指定词使用率 | 被截断的故事 | 怪异度 |
|---|---|---|---|
| 微调后的起点模型 | 25% | 2% | 1.55 |
| GRPO | 96% | 77% | 3.15 |
| GRPO，LoRA 加 KL 惩罚 | 65% | 3% | 1.70 |
| 自训练 | 63% | 2% | 1.86 |

GRPO 的得分是靠把词一直重复到 token 上限赢来的，要有惩罚项才能继续写故事。自训练最终与拴着缰绳的 GRPO 落在同一处，在测试提示词上是 68.7% 对 70.2%，在噪声之内，而它没有用惩罚项。它的故事有结尾；在预训练模型看来，它们比拴着缰绳的那次运行的故事稍怪一点，比 GRPO 的故事则远没有那么怪。被要求用 *mole* 和 *protect* 时：

> Once upon a time, there was a little mole named Tim. Tim lived in a small
> hole in the ground. He had a friend named Sam. Sam was a strong mole. They
> liked to play together in the sun. One day, Tim was playing with his
> friend, Sam. […] Tim said, "Sam, I protect you. I protect you from being
> strong and brave." Sam was happy to hear this.

原因在于每种方法能到达哪里。策略梯度朝着得分更高的东西推，每走一步就推得更远，它就是这样走到了任何故事模型都不会写的文字。在留下的故事上微调，只能提高模型已经完整写出过的东西的概率，而一个故事要先被采样出来，才可能被留下。模型一直待在它自己的故事中间。怪异度确实在慢慢上升，六轮中从 1.55 升到 1.86，练习 4 会继续追踪它。

## 0.5B 模型做 GSM8K

```sh
uv run scripts/self_train.py --task gsm8k     # 2 轮，每轮 480 道题 x 8 个回答，40 分钟
uv run scripts/evaluate.py --model out/self-gsm8k --task gsm8k
```

起点模型仍然与 GRPO 的相同：在参考解答上微调过的 0.5B 模型，能解出 36.6% 的测试题。一轮采样 3,840 个回答，与 GRPO 的整次运行一样多，一共两轮。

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

**在这里它毫无作用。** 两轮之后，用了 GRPO 两倍的回答和 40 分钟，模型解出的测试题和之前一样多。GRPO 用其中一半就提高了 5.9 个百分点，最终比自训练高 7.1 个百分点，区间为 4.5 到 9.9。采样回答的正确率几乎没动，从 32.9% 到 34.2%。在 GRPO 下，它从 31% 升到了 57%。留出得分是在 200 道题上测的，它先降后升，都在 200 道题所能分辨的范围之内。

这是一种配方的结果，不是这种方法的结果。两轮分别是 77 步和 79 步，学习率为 1e-4，是第 6 阶段所用的一半，两者都没有调过。更大的步长、更多的轮数，或者像 STaR 那样从起点模型重新训练，也许能找到这次运行没有找到的东西。

**两个任务为什么不同。** 写对的故事与写错的故事处处不同，而且对每个提示词都是同一种不同：它的用词取自指令。模仿写对的故事，学到的就是这一点。一道数学题的正确解答和错误解答却看起来很像。它们形式相同，长度相同，步骤的种类也相同，在一两个数上出现分歧，而分歧的原因每道题都不一样。所以在正确解答上微调，教给模型的大多是它已经在做的事：第一轮中，它在留下的回答上的损失平均为 0.44，远低于它在参考解答上的 0.59。

GRPO 的优势是一个减法：回答的奖励减去它所在组的均值。一道题的正确回答和错误回答共有的东西，从它那里得不到任何推动，推动落在两者出现分歧的地方。自训练什么也不比较。它提高留下的回答中所有内容的概率，而其中大部分本来就不成问题。这又是第 8 阶段的基线，只是这一次看到的是没有基线时会怎样。

## 练习

1. STaR 每一轮都重新从起点模型出发，在这一轮留下的回答上微调它；这个脚本则接着训练上一轮的模型。把它改过来。在指定词任务上，六轮之后哪一种走得更远？
2. 分别用 `--samples 2 --prompts 3200` 和 `--samples 16 --prompts 400` 运行指定词任务。回答的总数相同。有写对的故事的提示词所占的比例会怎样？得分呢？
3. 分别用 `--per-prompt 1` 和 `--per-prompt 4` 运行。模型做起来容易的提示词会把其他提示词挤掉吗？
4. 在指定词任务上运行 20 轮，然后从得到的模型采样故事（`evaluate.py --task taste --temperature 1`），用 `analyze_stories.py` 测量它们。得分会变平吗？到那时怪异度是多少？
5. 留下至少用上一半指定词的故事，而不只是全部用上的故事。模型因此学得更快了，还是只是没那么准确了？
6. 从公开的 0.5B 模型出发，配上新的适配器：`--task gsm8k --model qwen --lora 16 --max-new-tokens 512`。它的正确解答是用它自己的长篇风格写的，不是第 6 阶段那种简短的风格。它能超过自己的 46.8% 吗？
7. 在 GSM8K 上先运行一轮自训练，再从得到的模型出发运行 GRPO（`grpo.py --task gsm8k --model out/self-gsm8k`），这就是 Llama 2 所用的顺序。在回答数相同的条件下，两者合用比单用其中任何一种更好吗？

## 实践中

- **它常常是最先该试的办法。** 它不需要强化学习的代码，也不需要读取概率，只需要样本、一道筛选和微调。留下的回答就是一个数据集：可以阅读、清洗、与其他数据混合，也可以重复使用。Llama 2 就这样做了几轮后训练，之后才加上 PPO。
- **裁判各不相同。** 在这里它是一段程序。代码用测试套件；数学用已知的答案，STaR 用的就是它；RLHF 用奖励模型，如第 8 阶段。
- **限制它的东西**，上面各轮已经显示出来。它只从各次尝试中至少答对一次的提示词学习，采样的东西它用上一小部分，后面各轮增加的比第一轮少。它还会变窄：自训练后的模型写的故事，有 61% 以同样的六个词开头，起点模型是 47%。从自己的输出中学习的模型，得到的是更多它本来就做得好的东西。
- **强化学习值得用的地方**在于：用上每一个样本，包括错误的；把回答相互比较；以及到达模型一开始写不出的回答。在 GSM8K 上，比较就是全部的信号。第 9 阶段既显示了收益，也显示了代价。

## 参考文献

- Anthony、Tian 与 Barber（2017），《[Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439)》。专家迭代：反复训练一个策略，让它模仿搜索借助它找到的更好的走法。
- Zelikman 等（2022），《[STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465)》。STaR：语言模型在自己写出的、得出了正确答案的推理过程（rationale）上微调，一轮接一轮。
- Touvron 等（2023），《[Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)》。Llama 2 后训练中的拒绝采样微调，由奖励模型挑选回答。
- Yuan 等（2023），《[Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825)》。数学题上的拒绝采样微调：提高多少，取决于留下了多少个互不相同的正确解答。
- Gulcehre 等（2023），《[Reinforced Self-Training (ReST) for Language Modeling](https://arxiv.org/abs/2308.08998)》。把这个循环看作离线强化学习：从模型生成并扩充一个数据集，再用其中筛选出的部分改进模型。
