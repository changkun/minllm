# 7. 评估

代码：[`minllm/evaluate.py`](../../minllm/evaluate.py)、[`minllm/tasks.py`](../../minllm/tasks.py) · 脚本：[`scripts/evaluate.py`](../../scripts/evaluate.py) · 测试：[`tests/test_evaluate.py`](../../tests/test_evaluate.py)、[`tests/test_tasks.py`](../../tests/test_tasks.py) · 结果：[`runs/eval/`](../../runs/eval/)

第 6 阶段的微调，把 0.5B 模型在 GSM8K 上的损失从 0.83 降到了 0.59。可是让它去做测试题，微调后的模型解出 36.6%，公开模型解出 46.8%。损失说的是模型预测文本有多准。人们要的是故事用上了指定的词，数学题的答案是对的。这一阶段直接测量这些，此后的一切都用这些测量来评判。强化学习还会拿它们来训练。

## 一次评估由什么组成

1. **模型没有在上面训练过的样本。** 对 GSM8K，是含 1,319 道题的测试集，微调从未接触过它。对指定词任务，是用留出故事做成的提示词。
2. **对每个样本的回答**，默认用贪心解码生成，也就是每次都取最可能的 token。贪心解码没有随机性，所以换随机种子不会改变得分。不过在 GPU 上，分批方式仍然可能让得分稍有变化，“比较两个模型”一节会说明这一点。
3. **打分函数。** 读取回答、返回一个数的程序。
4. **平均分，以及它有多可信。**

`evaluate.replies` 用第 4 阶段的批量生成完成第二步，并按提示词长度排序，让花在填充上的计算尽量少。

## 打分函数

它们都很短，但每一个里面都有几处选择。

`tasks.words_score` 返回指定词中出现在故事里的比例。词只有完整出现才算：*gardener* 不能算作 *garden*。这是有意从严，因为训练用的故事原样包含指定词。

`tasks.gsm8k_score` 比较的是数。提示词要求模型以 `#### <number>` 结尾，最后一个 `####` 之后的数就是它的答案。从没微调过的模型往往不理会这个格式，所以没有 `####` 时，回答中的最后一个数算作答案。比较之前，先去掉逗号、美元符号和末尾的句点。

取最后一个数的这条规则，比看上去重要。同样重要的还有打分函数之外的一项设置：回答最长可以写多长。下面的结果会说明这两点。

## 一个得分有多可信

测试样本只是从所有可能提出的题目中抽出的一部分，所以在它们上面得到的得分是一个估计值。标准误（standard error）说明它的误差通常有多大。95% 区间是得分两边的一个范围。如果这样抽样很多次，100 个区间里大约有 95 个会包含模型在全部题目上的得分。

```
standard error = standard deviation of the scores / sqrt(number of examples)
95% interval   = mean ± 1.96 standard errors
```

得分在 50% 附近时，每一行给出一种样本数能换来的区间：

| 样本数 | 95% 置信区间 |
|---|---|
| 100 | ± 9.8 个百分点 |
| 500 | ± 4.4 个百分点 |
| 1,319 | ± 2.7 个百分点 |
| 5,000 | ± 1.4 个百分点 |

区间要缩小一半，样本就要增加到四倍。一种新的训练方法能提高 2 个百分点，就值得用。但单看 500 个样本上的一个得分，看不出这样的提高，因为区间比 2 个百分点还宽。

## 比较两个模型

用同样的样本给两个模型打分时，可以比较得精确得多。上面的不确定性大多来自抽到了哪些样本。有的容易，有的难，而两个模型碰上的是同样的运气。逐个样本地看两者之差，就能去掉这部分不确定性。

`evaluate.paired_difference` 从样本中重新抽出同样多的一组，允许重复。它这样抽 2,000 次，记下平均差异怎样变化。这种方法叫自助法（bootstrap）。在 `test_paired_difference` 中，两个模型只在 200 个样本中的一个上结果不同。分开来看，两者的区间各是 ± 7 个百分点，什么也说明不了；配对的区间则约为 1 个百分点。

```sh
uv run scripts/evaluate.py --compare runs/eval/gsm8k-sft-gsm8k-lora.json runs/eval/gsm8k-sft-gsm8k.json
```

```
out/sft-gsm8k-lora             36.6% ± 2.6%
out/sft-gsm8k                  34.5% ± 2.6%
difference -2.1%, 95% interval -4.6% to +0.3%: within noise
```

第 6 阶段的两种微调方式相差 2 个百分点，而这个差异的区间包含零。靠这 1,319 道题，看不出哪一种更好。

**区间不包括运算带来的变化。** 它只衡量一件事：碰巧抽到了哪些题。在这台笔记本电脑的 GPU 上用 16 位浮点数时，贪心解码的回答还取决于它是在哪个批里生成的。换一个批，同样的数就按另一种顺序相加，舍入也不同。两个 token 的可能性几乎相等时，这足以改变选择。公开模型在前 500 道测试题上，以不同的分批方式贪心解码两次。一次解出 48.6%，另一次解出 46.6%，两次运行在 46 道题上结果不同。一个回答很长的模型，在这 500 道题中有 125 道与自己不一致（[9c](09c-reasoning.md)）。在 [4b](04b-speculative.md) 中，一次前向计算的形状也有同样的影响，而用 32 位浮点数或在 CPU 上就没有这种影响。所以，相差一两个百分点时，单凭区间不能下结论。

## 结果

![基础模型与微调后的模型在两个任务上的得分](figures/evaluation-scores.svg)

每行是一个模型在一个任务上的得分：

| 任务 | 模型 | 得分 | 95% 置信区间 |
|---|---|---|---|
| 指定词 | 14M 基础模型 | 6.5% | ± 1.2 |
| | 微调后 | 39.6% | ± 2.4 |
| GSM8K | 公开的 0.5B 模型 | 46.8% | ± 2.7 |
| | LoRA 微调 | 36.6% | ± 2.6 |
| | 全量微调 | 34.5% | ± 2.6 |

**在指定词任务上，微调达到了目的。** 模型用上了 39.6% 的指定词，基础模型只用上 6.5%。相差 33.1 个百分点，区间为 30.4 到 35.7。

**在 GSM8K 上，微调让模型变差了。** 它解出 36.6% 的测试题，公开模型解出 46.8%。少了 10.2 个百分点，区间为 7.2 到 13.0，而让留出损失下降的，正是同一次微调。

看看回答，就知道这两件事怎样同时成立。第一道测试题里，Janet 的鸭子每天下 16 个蛋。她吃掉三个，烤点心用掉四个，剩下的每个卖 2 美元。公开模型的回答是这样结尾的，其中的 LaTeX 标记已改成普通写法：

> 4. **Calculate the total revenue from selling the eggs:**
>    - Janet sells each egg for $2.
>    - The number of eggs sold is 9.
>    - Therefore, the total revenue is: 9 eggs × 2 dollars/egg = 18 dollars
>
> Thus, Janet makes 18 dollars every day at the farmers' market.

下面是微调后的模型的完整回答：

> First find the total number of eggs the ducks lay per day: 16 eggs/day * 7 days/week = 112 eggs/week\
> Then subtract the number of eggs she eats to find the number of eggs she sells: 112 eggs/week - 3 eggs/meal - 4 eggs/meal = 95 eggs/week\
> Then multiply the number of eggs she sells by the price per egg to find her daily earnings: 95 eggs/week * $2/egg = $190/week\
> #### 190

公开模型推理得很长，典型的回答有 920 个字符。微调后的模型学会了像 GSM8K 的参考解答那样写：211 个字符，99% 的回答里有一行 `####`。损失奖励的正是这个，因为它衡量的就是模型对这些参考解答预测得有多好。参考解答很简短，小模型写得同样简短，大概就漏掉了它本来需要的步骤。损失下降，是因为模型模仿参考解答模仿得更像了，但它解出的题并没有因此变多。

## 两个模型，三种判定

同样两个模型，可以得出三种不同的结论，取决于评估中的两个选择。每行是一种打分规则和一种长度上限的组合：

| | 公开模型 | LoRA 微调 | 对微调的判定 |
|---|---|---|---|
| 严格：没有 `####` 就不给分 | 1.1% | 36.6% | 巨大成功 |
| 宽松，回答最多 320 个 token | 41.5% | 36.5% | 损失 5 个百分点 |
| 宽松，回答最多 512 个 token | 46.8% | 36.6% | 损失 10 个百分点 |

严格的规则只给公开模型 1%，因为它只在 3% 的回答中写出 `####`。按这条规则，微调似乎让一个几乎什么题都不会做的模型学会了解出三分之一的题。它真正教会的是格式。

token 上限是途中发现的错误。这项评估的第一个版本允许生成 320 个新 token，这个数是看着微调后模型的回答选的。它截断了公开模型 1,319 个回答中的 460 个，其中许多还没写到答案。在让脚本去数这些回答之前，一直没人注意到。上限为 512 个 token 时，被截断的有 55 个，得分高 5.3 个百分点。这个模型的开发者报告的是 49.6，用的是他们自己的设置。

表中没有哪个数是错的。每个数回答的是不同的问题，只有最后一行回答了本来要问的那个。`evaluate.py` 现在每给出一个得分，都同时打印被截断的回答数。它还把所有回答保存到 `out/eval/`，因为要发现这类错误，办法就是读这些回答。

## 运行

```sh
uv run scripts/evaluate.py --model out/base --task words
uv run scripts/evaluate.py --model out/sft-words --task words
uv run scripts/evaluate.py --model qwen --task gsm8k               # 1,319 道题，几分钟
uv run scripts/evaluate.py --model qwen --task gsm8k --max-new-tokens 320 --out runs/eval/gsm8k-qwen-320.json
uv run scripts/evaluate.py --model out/sft-gsm8k-lora --task gsm8k
uv run scripts/evaluate.py --model out/sft-gsm8k-lora --task gsm8k --max-new-tokens 320 --out runs/eval/gsm8k-sft-gsm8k-lora-320.json
uv run scripts/evaluate.py --model out/sft-gsm8k --task gsm8k
uv run scripts/analyze_replies.py                   # 回答有多长，有多少个回答含有 #### 行
```

每次运行都把得分和其中十个回答写到 `runs/eval/`，把全部回答写到 `out/eval/`。读一读这些回答：得分说的是模型多常答对，回答才能说出原因。

## 练习

1. 用 `--temperature 0.8`，在五个不同的 `--seed` 值下评估微调后的故事模型。得分在不同随机种子之间变动多少？与脚本打印的区间相比如何？
2. 为 GSM8K 写第三条打分规则，介于严格与宽松之间：只接受 `\boxed{}` 里的数，或 `"the answer is"` 之后的数，其他一概不算。用 `out/eval/` 中的回答给三个模型重新打分。面对怀疑你结果的人，你会为哪条规则辩护？
3. 利用结果文件中的 `requested_words` 字段，按指定词的个数拆分指定词得分。要求用三个词，难度是要求用一个词的三倍吗？
4. 只在 200 个样本上评估，而不是在全部样本上（`--n 200`），比较 LoRA 模型和公开模型。差异还清楚吗？LoRA 与全量微调之间的差异会清楚吗？
5. 用 `--max-new-tokens 1024` 评估公开模型。还有多少个回答被截断？这些回答是什么样子的？

## 实践中

`lm-evaluation-harness` 用同一个接口运行 60 多个基准，其中有几百个子任务。英国人工智能安全研究所（UK AI Security Institute）的 Inspect，则是为涉及工具和多轮对话的评估做的。组成部分就是这一阶段的那几样：数据集、提示词格式、生成设置和打分函数。

难处也是这一阶段遇到的那些。得分取决于提示词的措辞，也取决于怎样从回答里取出答案，影响往往大于两个模型之间的差异。所以不同论文里的数很少能相互比较。公开的测试集可能混进训练数据。区间则很少有人报告。支线 [7a](07a-multiple-choice.md) 测量提问方式会让多项选择题的得分变动多少。支线 [7b](07b-judge.md) 测量语言模型当裁判（judge）的表现，它评判的是没有程序能打分的回答。

## 参考文献

- Cobbe 等（2021），《[Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)》。GSM8K：1,319 道测试题，每道题的答案是一个数。
- Efron（1979），《[Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552)》，The Annals of Statistics 7(1)。自助法：从算出一个估计值的数据中重抽样，由此得知这个估计值会变动多少。
- Koehn（2004），《[Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/)》，EMNLP。配对自助法（paired bootstrap），用于在同一个测试集上比较两个系统。
- Miller（2024），《[Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640)》。语言模型评估中的标准误、配对差异与样本量（sample size）。
- Biderman 等（2024），《[Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782)》。是什么让语言模型的评估难以复现；作者就是 `lm-evaluation-harness` 的开发者。
- EleutherAI，[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)。评估框架（evaluation harness）：用同一种办法运行许多基准的程序。
