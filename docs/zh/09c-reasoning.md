# 9c. 推理模型

代码：[`minllm/reasoning.py`](../../minllm/reasoning.py) · 脚本：[`scripts/grpo.py`](../../scripts/grpo.py)、[`scripts/test_time.py`](../../scripts/test_time.py)、[`scripts/make_traces.py`](../../scripts/make_traces.py)、[`scripts/finetune.py`](../../scripts/finetune.py)（`--task gsm8k-traces`） · 测试：[`tests/test_reasoning.py`](../../tests/test_reasoning.py) · 结果：[`runs/reasoning/`](../../runs/reasoning/)

这是[第 9 阶段](09-rlvr.md)的支线，不是流水线的一步。推理模型在回答之前，先写一长段思考：一步一步地做，检查自己，再重新尝试。这段文字称为思维链（chain of thought）。这类模型从 2024 年底起出现，允许它们思考得越久，它们往往答对得越多。DeepSeek-R1 是最早公开训练方法的推理模型之一。它用第 9 阶段的强化学习方法 GRPO 训练：对一道题采样几个回答，让正确的变得更可能。

GSM8K 是一套小学数学应用题。第 9 阶段在它上面用了 GRPO，却没有得到推理模型。那次运行从一个微调后写简短解答的模型出发，只允许 256 个 token，回答一直很短。这篇笔记试三种有人在用的办法：

- **给足思考空间的强化学习。** GRPO 从公开模型出发，回答最多 512 个 token；公开模型本来就会把步骤写出来。这是第 9 阶段的练习 7，也与 DeepSeek-R1-Zero 的训练方式接近，那是只用强化学习训练的版本。
- **不训练，在提问时投入更多计算。** 一种做法是采样几个回答，取其中最常见的答案。另一种是思考写到一定数目的 token 就截断，在那里要求作答。
- **模仿推理模型的思考。** 一个小的推理模型把 GSM8K 的训练题逐一想过，0.5B 模型再在得出正确答案的那些思考上微调。小的 DeepSeek-R1 模型就是这样做出来的，这叫做蒸馏。

在这里，强化学习的提高很小，模仿反而让得分下降。帮助最大的，是从几个答案中取最常见的那个。

## 给足思考空间的强化学习

GRPO 从公开模型出发，加上新的 LoRA 适配器，即另外加上的小矩阵，秩为 16。权重 0.05 的 KL 惩罚让模型留在公开模型附近。一个回答最多 512 个 token。一共 120 次迭代，每次 8 道题，每道题 8 个回答，用了 9.4 小时，同一块 GPU 上还有另外两次运行。

![120 次迭代中留出题上的解题率、每个采样回答的 token 数和在上限前结束的回答，并与第 9 阶段的运行比较](figures/reasoning-curves.svg)

**回答没有变长。** DeepSeek-R1-Zero 的回答在几千步里越写越长。这次运行中，采样回答一直在 300 个 token 上下：前 20 次迭代为 312 个，后 20 次为 301 个。在上限前结束的回答变多了，先是 88%，后来是 94%。留出得分来自 200 道从不用来训练的题，在 54.5% 和 63.5% 之间变动，从 59.5% 开始，最终为 61%。测试集上的结果：

```
qwen                           46.8% ± 2.7%
out/grpo-qwen                  49.1% ± 2.7%
difference +2.3%, 95% interval +0.0% to +4.5%: within noise
```

**提高的 2.3 个百分点处在噪声边缘。** 它的区间从零开始。第 9 阶段的运行从微调后的模型出发，起点低 10 个百分点，提高了 5.9 个百分点。这次的模型对测试题的回答，有 41 个写到了上限，公开模型有 55 个。区间还漏掉了一种噪声，即题目怎样分批。单是分批方式不同，就让公开模型在前 500 道题上的得分变动了 2 个百分点。命令之前的最后一段解释了原因。

## 按需投入更多计算

在前 500 道测试题上，两个模型对每道题在温度 1 下各写了 16 个回答。它们还各写了一个贪心解码的回答，即每次都取最可能的 token。这个回答再按 token 预算截断，并在截断处要求作答。图中还画出下一节的学生模型，它用 8 个样本。

![这篇笔记的每个模型：对多个样本投票，以及在各个预算处截断思考](figures/reasoning-test-time.svg)

**投票有帮助。** 从 16 个采样答案中取最常见的那个，就是投票。它的正确率，公开模型为 56.4%，GRPO 之后为 61.8%。这比两者贪心解码的 46.6% 和 47.0% 高约 10 和 15 个百分点。单个采样回答的正确率，GRPO 之前为 33.4%，之后为 41.9%。可见 GRPO 对采样回答的改进，比对贪心解码的大得多。16 个答案中至少一个正确的题，占 77.8% 和 83.8%，比投票能找出的多。

**把这两个模型截断没有帮助。** 它们不把思考和答案分开写。它们的回答长约 290 个 token，所以截断处落在解题过程的中间。在 128 个 token 处截断，正确率为 4.6% 和 4.4%。在 256 个 token 处，两者都是 36.2%。

## 模仿推理模型的思考

被模仿的模型叫做教师模型，向它学习的叫做学生模型。教师模型是 DeepSeek-R1-Distill-Qwen-1.5B。它对 960 道训练题各写了一个回答，温度为 0.6，最多 2,048 个 token。这与其他运行同时进行，用了 258 分钟。它答对了 77.4%。它的回答平均长 1,395 个 token，其中 76.5% 在上限前结束。

有 701 个回答写完了思考、结束了，而且答对了。这里把它们叫做推理记录。学生模型就是 0.5B 模型，它在其中 601 条上微调，训练全部权重，共两遍，用时 56 分钟。另外 100 条推理记录上的损失从 0.997 降到 0.524。

![每个模型的回答是怎样结束的：答对，答错，或者在上限处被截断，截断时在循环中或不在循环中](figures/reasoning-replies.svg)

```
qwen                           46.8% ± 2.7%
out/sft-gsm8k-traces           36.2% ± 2.6%
difference -10.5%, 95% interval -13.4% to -7.8%: a real difference
```

**学生模型像教师模型那样思考，却常常停不下来。** 它最多可以写 2,560 个 token。它的 1,319 个回答中有 474 个写到了上限，其中 448 个陷入了循环，也就是最后 200 个字符在前面已经出现过。其中第一个回答要算 Wendi 的鸡需要多少饲料。它写下 `"So, the answer should be 20 cups."`，这是对的。接着它写 `"But hold on, the question says"`，把题目重读一遍，又重算一遍，一直到上限。

教师模型在前 192 道测试题中有 57 道写到了上限，但没有一次陷入循环。在这 192 道题上，教师模型解出 69.8%，公开的 0.5B 模型解出 45.8%，学生模型解出 35.4%。在学生模型结束了的回答中，53.3% 是对的。公开模型是 48.7%，不过两者并不是同样的题。可见 601 条推理记录教会了 0.5B 模型长时间思考的形式，没有教会它什么时候停下。DeepSeek-R1 的作者用了 800,000 个样本，他们最小的学生模型有 1.5B 参数。

**截断循环有一点帮助，投票的帮助更大。** 在前 500 道测试题上，学生模型贪心解码的回答正确率为 37.8%，平均长 1,570 个 token。下表每行是让学生模型给出答案的一种办法，以及它在这些题上的正确率：

| 学生模型怎样作答 | 正确率 |
|---|---|
| 贪心解码，最多 2,560 个 token | 37.8% |
| 贪心解码，思考在 2,048 个 token 处截断 | 40.6% |
| 贪心解码，思考在 1,024 个 token 处截断 | 36.6% |
| 贪心解码，思考在 512 个 token 处截断 | 19.8% |
| 单个采样回答 | 25.9% |
| 8 个样本中最常见的答案 | 42.6% |

在 2,048 处截断，截住了 194 个回答。其中 25 个因此答对，而让它们一直写到 2,560 时，答对的有 11 个。在 1,024 处截断，平均留下 922 个 token 的思考。采样回答平均长 1,904 个 token。公开模型的单个样本正确率为 33.4%，8 个样本投票为 49.9%。它贪心解码的回答正确率为 46.6%，所用的 token 是学生模型的五分之一，表中没有一行达到这个水平。

**贪心解码的回答取决于它所在的批。** 第 7 阶段的评估也给这 500 道题写了贪心解码的回答，但那是在全部 1,319 道题当中写的，所以分在别的批里。一道题解没解出，两次运行有时不一致：公开模型有 46 道，GRPO 之后的模型有 35 道，学生模型有 125 道。学生模型在那次运行中解出 35.2%，在这次运行中解出 37.8%。换一批，同样的数就按另一种顺序相加，16 位浮点数的舍入也就不同。两个 token 的概率几乎相等时，这会决定选中哪一个；回答越长，这样的地方越多。在 2,048 处截断的比较，是在同一次运行之内、对同样的回答做的。

## 运行

第一条命令下载教师模型，它采用 MIT 许可证。它用的是 Qwen 的词表，对话标记是它自己的，用同一套模型代码就能载入。

```sh
uv run python -c "from minllm import pretrained; pretrained.download('data/r1-distill-qwen-1.5b', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', files=['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'])"   # 教师模型，3.5 GB
uv run scripts/grpo.py --task gsm8k --model qwen --lora 16 --max-new-tokens 512 --kl 0.05 --iterations 120 --out out/grpo-qwen
uv run scripts/evaluate.py --model out/grpo-qwen --task gsm8k
uv run scripts/evaluate.py --compare runs/eval/gsm8k-qwen.json runs/eval/gsm8k-grpo-qwen.json
uv run scripts/test_time.py --model qwen
uv run scripts/test_time.py --model out/grpo-qwen
uv run scripts/make_traces.py --n 960                               # 教师模型对 960 道训练题的思考，与别的运行同时进行，258 分钟
uv run scripts/make_traces.py --split test --n 192                  # 教师模型自己在开头一批测试题上的得分
uv run scripts/finetune.py --task gsm8k-traces --accumulate 8
uv run scripts/evaluate.py --model out/sft-gsm8k-traces --task gsm8k --max-new-tokens 2560 --batch-size 128
uv run scripts/test_time.py --model out/sft-gsm8k-traces --max-new-tokens 2560 --budgets 64,128,256,512,1024,2048 --samples 8
uv run scripts/analyze_reasoning.py                                 # 各项比较，以及在循环中被截断的回答
```

## 练习

1. 去掉 KL 惩罚，把上限设为 1,024 个 token，再做一次强化学习。回答会变长吗？得分会跟着提高吗？
2. 投票用的样本改在温度 0.6 下采样，而不是 1。16 个样本时，投票在哪个温度下最好？
3. 让 [7b](07b-judge.md) 的 1.5B 裁判从 16 个样本中挑一个，只告诉它题目。它离 pass@16 有多近？pass@16 是 16 个样本中至少一个正确的题所占的比例。
4. 在教师模型的思考上微调学生模型，分别训练一遍和四遍。训练得更多有帮助吗，还是它开始照抄？
5. 从蒸馏得到的学生模型出发做 GRPO。DeepSeek-R1 的作者说，强化学习能在蒸馏之上再有提高。这里也是这样吗？
6. 在各个预算处截断教师模型自己的思考。那么长的思考，它需要其中多少？

## 实践中

- **DeepSeek-R1 是分几步训练的。** 它先在几千条长思维链上微调，学到格式和读得懂的思考。然后在答案由程序检查的题目上用强化学习训练。这个模型答对的回答像 [9a](09a-self-training.md) 那样留下来，加上其他数据，共约 800,000 个样本。再用它们从基础模型重新开始微调。最后是在各类请求上做强化学习。
- **小模型靠蒸馏。** DeepSeek-R1 的作者拿同一个 32B 模型的两份作比较。在 DeepSeek-R1 的思考上微调的那份，推理得比只用强化学习训练的那份更好。这里的教师模型用的是前一种办法，从一个 1.5B 模型做成。
- **预算是一项设置。** 许多推理模型让使用者选择思考多久，选一个推理强度，或者一个 token 数。模型可以经过训练来遵守它。像这里这样截断思考，是强制执行它的最简单的办法。
- **多思考，每问一次都要付出代价。** 投票和更长的思考，每问一次就花一次计算。训练只花一次。

## 参考文献

- DeepSeek-AI（2025），《[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)》。用 GRPO 训练的推理模型，答案由程序检查；以及在它的思考上微调而成的小模型。
- Wei 等（2022），《[Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)》。在答案之前先写出步骤。
- Wang 等（2022），《[Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)》。采样几条思维链，取最常见的答案。
- Muennighoff 等（2025），《[s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393)》。给思考设预算，执行的办法是截断思考并要求作答。
- Snell 等（2024），《[Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314)》。什么时候在提问时多投入计算，比用更大的模型更值得。
- Chen 等（2021），《[Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)》。pass@k 是 k 个样本中至少一个正确的概率；以及怎样用 n 个样本估计它。
- Zeng 等（2025），《[SimpleRL-Zoo: Investigating and Taming Zero Reinforcement Learning for Open Base Models in the Wild](https://arxiv.org/abs/2503.18892)》。在小型公开模型上用强化学习训练推理，其中包括 Qwen2.5-0.5B。
