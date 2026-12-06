# 7. 评估

代码：[`minllm/evaluate.py`](../../minllm/evaluate.py)、[`minllm/tasks.py`](../../minllm/tasks.py) · 脚本：[`scripts/evaluate.py`](../../scripts/evaluate.py) · 测试：[`tests/test_evaluate.py`](../../tests/test_evaluate.py)、[`tests/test_tasks.py`](../../tests/test_tasks.py) · 结果：[`runs/eval/`](../../runs/eval/)

到目前为止，每个阶段的好坏都用损失来评判。损失说的是模型预测文本有多准，可没有人是为了这个才需要模型。人们要的是故事用上了指定的词，数学题的答案是对的。这一阶段直接测量这些，此后的一切都用这些测量来评判。强化学习更进一步，直接拿它们来训练。

## 一次评估由什么组成

1. **模型没有在上面训练过的样本。** 对 GSM8K，是含 1,319 道题的测试集，微调从未接触过它。对指定词任务，是用留出故事做成的提示词。
2. **对每个样本的回答**，默认用贪心解码生成。贪心解码没有随机性，所以换随机种子不会改变得分。不过在 GPU 上，分批方式仍然可能让得分稍有变化，“比较两个模型”一节会说明这一点。
3. **打分函数。** 读取回答、返回一个数的程序。
4. **平均分，以及它有多可信。**

`evaluate.replies` 用第 4 阶段的批量生成完成第二步，并按提示词长度排序，让花在填充上的计算尽量少。

## 打分函数

它们都很短，每一个里面都有几处选择。

`tasks.words_score` 返回指定词中出现在故事里的比例。词只有完整出现才算：*gardener* 不能算作 *garden*。这很严格，也是有意的选择：训练用的故事原样包含指定词，所以教给模型的任务本来就是精确的。

`tasks.gsm8k_score` 比较的是数。提示词要求模型以 `#### <number>` 结尾，最后一个 `####` 之后的数就是它的答案。从没微调过的模型往往不理会这个格式，所以没有 `####` 时，回答中的最后一个数算作答案。比较之前，先去掉逗号、美元符号和末尾的句点。

第二条规则比看上去重要；同样重要的还有一项根本不属于打分函数的设置：回答最长可以写多长。下面的结果会说明这两点。

## 一个得分有多可信

测试样本只是从所有可能提出的题目中抽出的一部分。在它们上面得到的得分是一个估计值，带有误差，误差的大小用标准误（standard error）衡量：

```
standard error = standard deviation of the scores / sqrt(number of examples)
95% interval   = mean ± 1.96 standard errors
```

得分在 50% 附近时，不同的样本数能换来的区间如下：

| 样本数 | 95% 置信区间 |
|---|---|
| 100 | ± 9.8 个百分点 |
| 500 | ± 4.4 个百分点 |
| 1,319 | ± 2.7 个百分点 |
| 5,000 | ± 1.4 个百分点 |

区间要缩小一半，样本就要增加到四倍。提高 2 个百分点，对一种新的训练方法来说已是不错的结果，但在 500 个样本上根本看不出来。这么大的提高常有人报告，而在小基准上，它们都落在这个区间之内。

## 比较两个模型

用同样的样本给两个模型打分时，有一种灵敏得多的工具。上面的不确定性大多来自抽到了哪些样本：有的容易，有的难，而两个模型碰上的是同样的运气。逐个样本地看两者之差，就能去掉这部分不确定性。

`evaluate.paired_difference` 对样本有放回地重抽样 2,000 次，记下平均差异怎样变化，这就是自助法（bootstrap）。在 `test_paired_difference` 中，两个模型只在 200 个样本中的一个上结果不同：分开来看，两者的区间各是 ± 7 个百分点，什么也说明不了；配对的区间则约为 1 个百分点。

```sh
uv run scripts/evaluate.py --compare runs/eval/gsm8k-sft-gsm8k-lora.json runs/eval/gsm8k-sft-gsm8k.json
```

```
out/sft-gsm8k-lora             36.6% ± 2.6%
out/sft-gsm8k                  34.5% ± 2.6%
difference -2.1%, 95% interval -4.6% to +0.3%: within noise
```

第 6 阶段的两种微调方式相差 2 个百分点，而这个差异的区间包含零。在 1,319 道题上，分不出两者的高下。

**区间不包括运算带来的变化。** 它只衡量一件事：碰巧抽到了哪些题。在本书所用的这台笔记本电脑的 GPU 上用 16 位浮点数时，贪心解码的回答还取决于它是在哪个批里生成的。换一种分批方式，同样的求和就按另一种顺序相加；在两个 token 接近平局的地方，这足以改变选择。公开模型在前 500 道测试题上以不同的批贪心解码两次，一次解出 48.6%，另一次解出 46.6%，两次运行在 46 道题上结果不同；一个回答很长的模型，在这 500 道题中有 125 道与自己不一致（[9c](09c-reasoning.md)）。在 [4b](04b-speculative.md) 中，一次前向计算的形状也会造成同样的变化，而用 32 位浮点数或在 CPU 上则不会。所以，相差一两个百分点时，单凭区间不能下结论。

## 结果

![基础模型与微调后的模型在两个任务上的得分](figures/evaluation-scores.svg)

| 任务 | 模型 | 得分 | 95% 置信区间 |
|---|---|---|---|
| 指定词 | 14M 基础模型 | 6.5% | ± 1.2 |
| | 微调后 | 39.6% | ± 2.4 |
| GSM8K | 公开的 0.5B 模型 | 46.8% | ± 2.7 |
| | LoRA 微调 | 36.6% | ± 2.6 |
| | 全量微调 | 34.5% | ± 2.6 |

**在指定词任务上，微调达到了目的。** 模型用上了 39.6% 的指定词，基础模型只用上 6.5%，相差 33.1 个百分点，区间为 30.4 到 35.7。

**在 GSM8K 上，微调让模型变差了。** 它解出 36.6% 的测试题，公开模型解出 46.8%：少了 10.2 个百分点，区间为 7.2 到 13.0。第 6 阶段里，正是这次微调让留出损失从 0.83 降到 0.59。

两件事都是真的，回答说明了它们怎样同时成立。第一道测试题是：Janet 的鸭子每天下 16 个蛋，她吃掉三个，烤点心用掉四个，剩下的每个卖 2 美元。公开模型的回答是这样结尾的，其中的 LaTeX 标记已改成普通写法：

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

公开模型推理得很长，典型的回答有 920 个字符。微调后的模型学会了像 GSM8K 的参考解答那样写：211 个字符，99% 的回答里有一行 `####`。这正是损失所奖励的，因为损失衡量的就是模型对这些参考解答预测得有多好。参考解答很简短，小模型被教得简短，就跳过了它本来需要的步骤。损失下降，是因为模仿得更像了，而模仿的对象错了。

## 同一组回答，三种判定

同一组回答可以支持三种不同的结论，取决于评估中的两个选择。

| | 公开模型 | LoRA 微调 | 对微调的判定 |
|---|---|---|---|
| 严格：没有 `####` 就不给分 | 1.1% | 36.6% | 巨大成功 |
| 宽松，回答最多 320 个 token | 41.5% | 36.5% | 损失 5 个百分点 |
| 宽松，回答最多 512 个 token | 46.8% | 36.6% | 损失 10 个百分点 |

严格的规则只给公开模型 1%，因为它只在 3% 的回答中写出 `####`。按这条规则，微调似乎让一个完全不会算术的模型学会了解出三分之一的题。它教会的其实是一种格式。

token 上限是途中发现的错误。这项评估的第一个版本允许生成 320 个新 token，这个数是看着微调后模型的回答选的。它让公开模型 1,319 个回答中的 460 个还没写到答案就被截断了，而在让脚本去数这些回答之前，一直没人注意到。上限为 512 个 token 时，被截断的有 55 个，得分高 5.3 个百分点。这个模型的开发者报告的是 49.6，用的是他们自己的设置。

表中没有哪个数是错的。每个数回答的是不同的问题，只有最后一行回答了本来要问的那个。`evaluate.py` 现在每给出一个得分，都同时打印被截断的回答数，并把所有回答保存到 `out/eval/`，因为要发现这类问题，办法就是读模型写出的东西。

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

每次运行都把得分和其中十个回答写到 `runs/eval/`，把全部回答写到 `out/eval/`。读一读这些回答。得分说的是频率，只有回答才说出原因。

## 练习

1. 用 `--temperature 0.8`，在五个不同的 `--seed` 值下评估微调后的故事模型。得分在不同随机种子之间变动多少？与脚本打印的区间相比如何？
2. 为 GSM8K 写第三条打分规则，介于严格与宽松之间：只接受 `\boxed{}` 里的数，或 `"the answer is"` 之后的数，其他一概不算。用 `out/eval/` 中的回答给三个模型重新打分。面对怀疑你结果的人，你会为哪条规则辩护？
3. 利用结果文件中的 `requested_words` 字段，按指定词的个数拆分指定词得分。要求用三个词，难度是要求用一个词的三倍吗？
4. 只在 200 个样本上评估，而不是在全部样本上（`--n 200`），比较 LoRA 模型和公开模型。差异还清楚吗？LoRA 与全量微调之间的差异会清楚吗？
5. 用 `--max-new-tokens 1024` 评估公开模型。还有多少个回答被截断？这些回答是什么样子的？

## 实践中

`lm-evaluation-harness` 在同一个接口后面实现了几百个基准，Inspect 则为涉及工具和多轮对话的评估做同样的事。组成部分就是这一阶段的那几样：数据集、提示词格式、生成设置和打分函数。

难处也是这一阶段遇到的那些。得分取决于提示词的措辞和提取答案的方式，影响往往大于两个模型之间的差异，所以不同论文里的数很少能相互比较。测试集一旦公开，就会混进训练数据。区间则很少有人报告。支线 [7a](07a-multiple-choice.md) 测量提问方式会让多项选择题的得分变动多少；[7b](07b-judge.md) 测量语言模型当裁判（judge）的表现，它评判的是没有程序能打分的回答。

## 参考文献

- Cobbe 等（2021），《[Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)》。GSM8K：1,319 道测试题，每道题的答案是一个数。
- Efron（1979），《[Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552)》，The Annals of Statistics 7(1)。自助法：从算出一个估计值的数据中重抽样，由此得知这个估计值会变动多少。
- Koehn（2004），《[Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/)》，EMNLP。配对自助法（paired bootstrap），用于在同一个测试集上比较两个系统。
- Miller（2024），《[Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640)》。语言模型评估中的标准误、配对差异与样本量（sample size）。
- Biderman 等（2024），《[Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782)》。是什么让语言模型的评估难以复现；作者就是多数论文所用的那个评估框架的开发者。
- EleutherAI，[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)。就是上面说的那个评估框架。
