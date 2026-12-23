# 7a. 多项选择题

代码：[`minllm/choice.py`](../../minllm/choice.py)、[`minllm/tasks.py`](../../minllm/tasks.py) · 脚本：[`scripts/evaluate_choice.py`](../../scripts/evaluate_choice.py)、[`scripts/analyze_choice.py`](../../scripts/analyze_choice.py) · 测试：[`tests/test_choice.py`](../../tests/test_choice.py) · 结果：[`runs/eval/`](../../runs/eval/)

这是[第 7 阶段](07-evaluation.md)的支线，不是流水线的一步。第 7 阶段让模型写出回答，再由程序从中读出答案。许多基准分数是用另一种办法得来的，就像让模型在答题卡上打勾。MMLU、ARC、HellaSwag 这些基准的题，都带着几个可能的答案。模型什么也不写：它给每个答案一个概率，概率最大的就算是它的答案。下面，0.5B 模型在同一个基准上得到八个分数，从 31% 到 47% 不等，取决于怎样提问、怎样读取答案。

这篇笔记用到第 7 阶段的区间和配对比较（paired comparison）。它还用到第 8 阶段的一个函数，算的是一段续写的对数概率，也就是某段文本跟在提示词后面的概率的对数。强化学习拿这个数来训练，这里只读取它。

## 思路

下面是 MMLU 的一道题，用的是它的作者发布的提示词：

```
The following are multiple choice questions (with answers) about elementary mathematics.

What is the value of p in 24 = 2p?
A. p = 4
B. p = 8
C. p = 12
D. p = 24
Answer:
```

模型对每个可能排在下一位的 token 都有一个概率，其中四个 token 是 ` A`、` B`、` C` 和 ` D`。比较这四个数，就是评估的全部：

```python
logits = model(prompt)[-1]                     # 一次前向计算，取最后一个位置
answer = logits[[id_A, id_B, id_C, id_D]].argmax()
```

`choice.next_token_logprobs` 对一批提示词做这件事。对这道题，前面放上同一学科的五个带答案的示例时，0.5B 模型给 A 43%，B 35%，C 17%，D 5%。它的答案是 A，而标准答案是 C。

第 7 阶段不得不处理的三件事，在这里都没有了：

- **不采样，也不生成。** 每道题只做一次前向计算，而写出一个回答，每个 token 都要做一次。MMLU 的 14,042 道测试题，每个提示词里有五个带答案的示例时，0.5B 模型要做 10 分钟；没有示例时要 2 分钟。第 7 阶段写出 1,319 个 GSM8K 回答用了 9 分钟。
- **不需要解析。** 没有哪个回答需要靠规则从中找出答案。
- **没有上限会截断答案。** 第 7 阶段因为 320 个 token 的上限丢了 5 个百分点。

取而代之的是新的难处，这篇笔记就来测量它们。答案现在取决于怎样向模型提问。而且无论模型本来要不要说出一个字母，问它的都是哪个字母可能性最大。

## 基准

MMLU（Hendrycks 等，2021）有 14,042 道题，每道题四个选项。它们来自 57 个学科，从初等数学到职业法律考试都有。每个学科还有 5 道题，可以作为带答案的示例给模型看。`tasks.mmlu_examples` 从作者的存档中读取这些题。

一个得分可以与两个数对照。随机猜测能得 25%。而且标准答案在各个字母上分布得并不均匀：26.9% 的题标准答案是 D，22.9% 的题是 A。对每道题都答 D 的模型能得 26.9%。

下面每行是一个模型的得分。第一行是第 3 阶段的 14M 故事模型，它对这些一无所知：

```
out/base on MMLU by letter-plain-0shot: 23.1% ± 0.7% over 14042 questions, 15s
qwen     on MMLU by letter-plain-5shot: 46.9% ± 0.8% over 14042 questions, 629s
```

第二行是公开的 0.5B 模型，按 MMLU 作者的方式提问。上面的提示词当作要续写的纯文本，题目前面放同一学科的五个带答案的示例。Qwen 自己的报告给出，同样规模的基础模型（未经对话训练的那个版本）得 47.5%，所以这里的脚本测出的与他们的大致相同。这篇笔记的其余部分固定题目，除最后一节外也固定模型，只改变怎样提问、怎样读取答案。

![同一个模型、同样的题目，用八种方式打分](figures/choice-methods.svg)

## 怎样提问

每行是一种提问方式。最后一列是在模型接下来可能说的一切之中，四个字母合起来所得的概率。

| 提示词 | 示例数 | 得分 | 四个字母上的概率 |
|---|---|---|---|
| 要续写的文本 | 5 | 46.9% ± 0.8% | 100% |
| 要续写的文本 | 0 | 45.9% ± 0.8% | 100% |
| 对话格式中用户的一轮 | 0 | 38.9% ± 0.8% | 37% |
| 对话格式中用户的一轮 | 5 | 35.2% ± 0.8% | 25% |

**示例让得分高 1 个百分点。** 它们的作用主要是展示答案的形式，而在 `Answer:` 之后，形式已经很明确。不给任何示例，模型的概率也全部落在四个字母上。

**对话格式让得分低 7 到 12 个百分点**，而这个模型是为对话训练过的。最后一列说明了原因。作为纯文本跟在 `Answer:` 之后时，四个字母得到全部概率。在助手一轮的开头，它们只得到三分之一或四分之一：在对话中提问时，这个模型大多不以字母开头。它最可能的下一个 token，在 48% 的题上是 `The`，在 19% 的题上是 `To`，都是一段解释的开头；在 30% 的题上是四个字母之一。这种方法仍然比较四个字母，于是从留在它们上面的那一点概率里读出答案。在这点剩余的概率中，`A` 有 56% 的时候胜出，大概是因为 `A` 也是可以开始一个句子的词。

在对话格式中，示例反而降低得分。它们位于用户的一轮之中，看上去是用户写的文字。有了五个示例，这一轮就更不像是该用一个字母回答的东西：这时 `The` 在 67% 的题上领先，字母在 7% 的题上领先。

所以，同一个模型在同样的题目上，得分从 35.2% 到 46.9% 不等。多项选择题的得分，属于一个模型加上一个提示词。只有提示词相同，两个得分才能比较。

## 怎样读取答案

读取字母是读取答案的一种方式。另外还有两种，这里用同样的题目来试。

**写出的回答。** 这是第 7 阶段的方式。题目放进一轮不带示例的对话，模型最多写 96 个 token。然后 `choice.read_letter` 在回答中寻找它的答案：在 `"answer is"` 或 `"Answer:"` 之后，或者在一行的开头。下表在其中 1,140 道题上（每个学科 20 道）比较三种方式：

| 读取答案的位置 | 得分 |
|---|---|
| 纯文本提示词后的字母，5 个示例 | 49.6% |
| 对话轮开头的字母 | 41.8% |
| 写出的回答 | 35.1% ± 2.8% |

1,140 个回答中，有 312 个读不出答案。它们一开头就解释（`"To determine the degree of the field extension"`），到 96 个 token 用完时还在解释。这又是第 7 阶段的 token 上限。另外 828 个回答对应的是较容易的题，其中 48.3% 是对的。在同样的 828 道题上，纯文本提示词后的字母有 54.2% 是对的，高 5.9 个百分点（95% 区间为 2.5 到 9.2）。所以写出回答要付两次代价。回答没写完的题就丢了。在写完的题上，模型选对选项的次数也比读取字母时少。

**选项文本。** 这里不给模型看选项。提示词是 `Question: ... Answer:`，每个选项的文本当作续写来打分。分数是它各个 token 的对数概率之和，由 `choice.continuation_logprobs` 算出。没有字母选项的基准就是这样打分的，例如 HellaSwag 的句子结尾。每行是比较这四个和的一条规则：

| 选答案的依据 | 得分 |
|---|---|
| 最大的和 | 31.1% |
| 最大的每个 token 平均值 | 33.5% |
| 最大的和减去同一文本单独跟在 `Answer:` 之后时的和 | 34.5% |

直接求和偏向短的选项，因为每多一个 token，和就更小。除以 token 数可以纠正这一点。减去文本在没有题目时的得分（Brown 等，2020），则能纠正那些不管问什么都很可能出现的选项。这两种纠正分别让得分高出 2.4 和 3.4 个百分点。三条规则都远低于读取字母时的 46.9%，原因之一在基准本身。MMLU 有 38% 的题写着 `"which of the following"` 之类的话，看不到后面列出的内容就无法回答。打分方式必须与题目的写法相配。

## 起作用的不只是答案，还有字母

用纯文本提示词、带五个示例时，模型的答案在各个字母上的分布，几乎与标准答案的分布一样。它在 30% 的题上选 C，而标准答案是 C 的占 26%；在 20% 的题上选 D，而标准答案是 D 的占 27%。这看起来无害，得分似乎也证实了这一点。参数 `--rotate 1` 把每道题的选项轮换一位，原来在 A 下的内容移到 B 下。得分几乎不变：

| 选项顺序 | 得分 |
|---|---|
| 原始顺序 | 46.9% ± 0.8% |
| 轮换 1 位 | 46.4% ± 0.8% |
| 轮换 2 位 | 46.2% ± 0.8% |
| 轮换 3 位 | 47.3% ± 0.8% |

四个得分彼此一致，背后的答案却不一致：

- 只有在 44.5% 的题上，模型在四种顺序下都选同一个选项。超过一半的题，它选哪个选项，取决于这个选项排在哪个字母下。
- 27.6% 的题在四种顺序下都答对，32.2% 在任何顺序下都没答对，40.3% 在部分顺序下答对。随机猜测在四种顺序下都答对的题占 0.4%。
- 不论顺序如何，标准答案在 B 或 C 下时（51% 和 50%），模型都比标准答案在 A 或 D 下时（43% 和 42%）答对得多。

所以，46.9% 的得分并不说明模型知道 46.9% 的题的答案。不论顺序如何它都答对的，约占 28%。另有 40%，它在有些顺序下答对，在另一些顺序下答错。平均值每次都差不多，因为一个字母多得的，另一个字母就少得。

四种顺序也可以派上用场。对每个选项，把它在四个位置上得到的概率加起来，再取和最大的那个。这样得分为 48.7%，因为对字母的偏好相互抵消了。代价是每道题要做四次前向计算。

![模型选哪个字母，以及选项轮换后的得分](figures/choice-letters.svg)

## 有几分把握，答对几成

概率还说明模型有多大把握。在四个字母上，0.5B 模型平均给所选的那个 60.5%，而它答对的时候占 46.9%。

![模型的信心与它答对的比例](figures/choice-calibration.svg)

如果两者相符，那么在模型给所选答案 60% 的题上，它应当有 60% 的时候答对。实际上，在每个水平上，它答对的频率都低于它的把握：它说 39% 时答对 30%，说 67% 时答对 49%，说 96% 时答对 84%。平均而言，它的信心与它的准确率（accuracy）相差 13.6 个百分点。这个平均差距叫作期望校准误差（expected calibration error），Guo 等（2017）用的就是这个指标。

不过，次序是对的：模型越有把握，答对得越多。在它最有把握的那六分之一的题上，它六次中答对五次。允许拒绝作答的系统可以利用这一点。信心按它高估的程度修正之后，就能指出在哪些题上可以相信模型。练习 5 用一个数来做这个修正。

## 57 个学科

![每个学科的得分及其区间](figures/choice-subjects.svg)

57 个学科各有 100 到 1,534 道题，其中一半不到 174 道。有 100 道题时，得分的区间向两侧各延伸 10 个百分点（第 7 阶段），所以一个学科的得分是个粗略的数。57 个学科中有 20 个，区间包含全部题目上的得分。有 7 个学科与随机猜测分不开，其中有大学物理、大学数学和抽象代数。另一端是市场营销（79%）和国际法（73%）。

道德场景有 895 道题，是第二大的学科，得分为 25.0%。它的每道题描述两种情形，问每种情形是否错误。四个选项就是 `"wrong"`（错误）与 `"not wrong"`（没有错误）的四种组合。模型的表现不比随机猜测好。

所以在这里，两个学科之间，或者两个模型在同一个学科上，相差几个百分点说明不了什么。各学科得分的表，应当在每个数旁边写上它的区间。

## 其他模型

测一个得分只要十分钟，所以前面各阶段做出的模型都可以测一测。

![四个模型做 MMLU](figures/choice-models.svg)

14M 故事模型得 23.1% ± 0.7%，不带示例，因为五个示例放不进它的上下文。下面用 `evaluate.py --compare` 把 0.5B 模型的两个改动过的版本与公开模型逐题比较。一个把权重存成 4 位，另一个在 GSM8K 上微调过：

```
qwen                           46.9% ± 0.8%
out/qwen-q4                    44.1% ± 0.8%
difference -2.8%, 95% interval -3.6% to -2.1%: a real difference

qwen                           46.9% ± 0.8%
out/sft-gsm8k-lora             46.8% ± 0.8%
difference -0.1%, 95% interval -0.6% to +0.5%: within noise
```

**故事模型**低于随机猜测。它对 94.5% 的题都答 ` A`，而 A 是其中 22.9% 的题的标准答案。毫无头绪的模型照样能得到一个分数，分数是多少，取决于它碰巧偏爱哪个字母。

**量化到 4 位**，0.5B 模型失去 2.8 个百分点。在 [10a](10a-quantization.md) 中，同样的舍入让它在 GSM8K 上失去了三分之一的得分，从 46.8% 降到 31.9%。计算时错一个数字，答案就毁了；舍入对算题的伤害比对四选一的伤害大，原因大概就在这里。只看 MMLU，4 位模型会显得差不多一样好。

**用 LoRA 在 GSM8K 上微调后**，模型的得分和原来一样。第 7 阶段发现，这次微调让模型在 GSM8K 本身上失去 10 个百分点，它现在写的解答也简短得多。至于它对法律或历史知道多少，这些题看不出变化。

## 运行

```sh
uv run scripts/evaluate_choice.py --model qwen                           # 作者的评测协议，10 分钟
uv run scripts/evaluate_choice.py --model qwen --shots 0 --format chat   # 放在一轮对话中，3 分钟
uv run scripts/evaluate_choice.py --model qwen --shots 0                 # 作者的提示词，不带示例
uv run scripts/evaluate_choice.py --model qwen --format chat             # 放在一轮对话中，带示例
uv run scripts/evaluate_choice.py --model qwen --rotate 1                # 选项轮换 1 位
uv run scripts/evaluate_choice.py --model qwen --rotate 2
uv run scripts/evaluate_choice.py --model qwen --rotate 3
uv run scripts/evaluate_choice.py --model qwen --method cloze            # 把每个选项的文本当作续写
uv run scripts/evaluate_choice.py --model qwen --method generate --shots 0 --per-subject 20
uv run scripts/evaluate_choice.py --model out/base --shots 0             # 第 3 阶段的故事模型，作为下限
uv run scripts/evaluate_choice.py --model out/sft-gsm8k-lora             # 第 6 阶段在 GSM8K 上微调之后
uv run scripts/quantize.py --model qwen --bits 4                         # 10a 的模型，以及它在 GSM8K 上的得分
uv run scripts/evaluate.py --model out/qwen-q4 --task gsm8k
uv run scripts/evaluate_choice.py --model out/qwen-q4
uv run scripts/evaluate.py --compare runs/eval/mmlu-qwen-letter-plain-5shot.json runs/eval/mmlu-qwen-q4-letter-plain-5shot.json
uv run scripts/analyze_choice.py                                         # 这篇笔记中的数，取自上面所有运行
```

第一次运行会下载题目，166 MB。

## 练习

1. 在对话提示词中加上 `"Answer with the letter only."`。有多少概率移到了四个字母上？那 7 个百分点能找回多少？
2. 在对话格式中，也给带前导空格的字母打分，每个字母取两个 token 中可能性更大的那个。得分会变吗？
3. 把五个示例作为用户与助手的五轮对话放进对话中，而不是放进用户的一轮里。`lm-evaluation-harness` 为对话模型提供了这种做法。得分会回升吗？
4. 每道题的选项按随机顺序排列后打分，用三个不同的随机种子。三个得分相差多远？与其中一个得分的区间相比如何？
5. 用一个数校准模型：在 softmax 之前把四个对数概率除以一个温度，温度在每个学科留作示例的那 5 道题上选定。校准之后，信心与准确率相差多远？
6. 评估第 9 阶段从 0.5B 模型训练出的模型。在 GSM8K 上做的强化学习，改变了模型对历史的了解吗？

## 实践中

- **评估框架。** 评估框架是用同一种办法运行许多基准的程序。许多公开发表的数来自 `lm-evaluation-harness`。在那里，一个任务由一个提示词模板、一份要打分的续写列表和一个指标组成。其中的 `loglikelihood` 请求，就是这篇笔记实现的东西。它的结果会随上面那些细节而变，所以报告会写明它的版本和任务的版本。
- **报告的数默认不可比。** 是否给出示例、用什么格式、是否套用对话模板、怎样读取答案，不同的论文选择不同。同一个模型的两份报告相差几个百分点，原因往往就在其中之一。
- **闭源模型无法这样打分**，如果它们的开发者接口不返回概率的话。对它们，以及对许多公开模型来说，答案都是生成出来、再从回答中读出的，就像第 7 阶段那样。于是两种读取方式得出的数出现在同一张表里。
- **作为评估方式，多项选择有一些已知的弱点。** 模型不必能写出答案，也能在上面得分。这种形式容易引出这里看到的字母效应，公开的题目也可能混进训练数据。另外的做法就是第 7 阶段和 7b 所做的：答案能由程序检查的任务，以及由模型评判的回答。

## 参考文献

- Hendrycks 等（2021），《[Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)》。MMLU：题目、每个学科的五个示例，以及这篇笔记所用的提示词。
- Brown 等（2020），《[Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)》。GPT-3：在提示词中放入带答案的示例，按似然（likelihood）给续写打分，以及除以续写单独出现时的似然。
- Robinson、Rytting 与 Wingate（2022），《[Leveraging Large Language Models for Multiple Choice Question Answering](https://arxiv.org/abs/2210.12353)》。给出选项、对字母打分，与对每个选项的文本打分相比较。
- Zheng 等（2023），《[Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882)》。模型偏爱某些字母，以及估计并去除这种偏好的一种方法。
- Pezeshkpour 与 Hruschka（2023），《[Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions](https://arxiv.org/abs/2308.11483)》。选项重新排序后，得分会变动多少。
- Alzahrani 等（2024），《[When Benchmarks are Targets: Revealing the Sensitivity of Large Language Model Leaderboards](https://arxiv.org/abs/2402.01781)》。对多项选择格式做小的改动，就会改变排行榜的次序。
- Guo 等（2017），《[On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)》。信心与准确率的对照、衡量两者差距的一个指标，以及用温度来校准。
- Biderman 等（2024），《[Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782)》。是什么让不同报告中的评估结果不同，作者是 `lm-evaluation-harness` 的开发者。
- EleutherAI，[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)。公开模型许多已发表的基准分数，都出自这个评估框架。
- Qwen Team（2024），《[Qwen2.5-LLM: Extending the boundary of LLMs](https://qwenlm.github.io/blog/qwen2.5-llm/)》。0.5B 基础模型公布的 MMLU 得分，47.5%。
