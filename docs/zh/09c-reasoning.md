# 9c. 推理模型

代码：[`minllm/reasoning.py`](../../minllm/reasoning.py) · 脚本：[`scripts/grpo.py`](../../scripts/grpo.py)、[`scripts/test_time.py`](../../scripts/test_time.py)、[`scripts/make_traces.py`](../../scripts/make_traces.py)、[`scripts/finetune.py`](../../scripts/finetune.py)（`--task gsm8k-traces`） · 测试：[`tests/test_reasoning.py`](../../tests/test_reasoning.py) · 结果：[`runs/reasoning/`](../../runs/reasoning/)

这是[第 9 阶段](09-rlvr.md)的支线，不是流水线的一步。从 2024 年底起，出现了一类称为推理模型的模型：它们在回答之前先写一长段思维链，允许它们思考得越久，答对得就越多。第 9 阶段的 GRPO 就是 DeepSeek-R1 背后的方法，DeepSeek-R1 是这类模型中第一个公开了训练方法的；第 9 阶段把 GRPO 用在了 GSM8K 上。但它训练出的不是推理模型：它从一个经过微调、写简短解答的模型出发，给它 256 个 token，它的回答一直很短。

这篇笔记要弄清推理模型是怎样做成的，用的是三种办法，每一种都有人在用：

- **给足思考空间的强化学习。** 从公开模型出发做 GRPO，回答最多 512 个 token；公开模型本来就会把步骤写出来。这是第 9 阶段的练习 7，也是 DeepSeek-R1 的训练方式。
- **不训练，在提问时投入更多计算。** 采样几个回答，取其中最常见的答案；以及在预算处截断思考，在那里要求模型作答。
- **模仿推理模型的思考。** 一个小的推理模型把 GSM8K 的训练题逐一想过，0.5B 模型再在得出正确答案的那些思考上微调。小的 DeepSeek-R1 模型就是这样做出来的。

## 给足思考空间的强化学习

GRPO 从公开模型出发，加上新的秩 16 的 LoRA 适配器，回答最多 512 个 token，相对公开模型施加 0.05 的 KL 惩罚；公开模型就是关掉适配器的同一个模型。120 次迭代，每次 8 道题，每道题 8 个回答，用了 9.4 小时，同一块 GPU 上还有另外两次运行。

![120 次迭代中留出题上的解题率、每个采样回答的 token 数和在上限前结束的回答，并与第 9 阶段的运行比较](figures/reasoning-curves.svg)

**回答没有变长。** DeepSeek-R1-Zero 是 DeepSeek-R1 只用强化学习训练的那一版，它的回答在几千步里越写越长。这次运行中，采样回答一直在 300 个 token 上下，前 20 次迭代为 312 个，后 20 次为 301 个，而在上限前结束的回答变多了，先是 88%，后来是 94%。留出题上的解题率在 54.5% 和 63.5% 之间变动，从 59.5% 开始，最终为 61%。测试集上的结果：

```
qwen                           46.8% ± 2.7%
out/grpo-qwen                  49.1% ± 2.7%
difference +2.3%, 95% interval +0.0% to +4.5%
```

**2.3 个百分点，处在噪声边缘。** 它的回答有 41 个写到了上限，公开模型有 55 个。第 9 阶段的运行从微调后的模型出发，起点低 10 个百分点，提高了 5.9 个百分点。上面的区间反映的是抽到了哪些题，而不是这些题怎样分批：单是分批方式不同，就让公开模型在前 500 道题上的得分变动了 2 个百分点，下文讲批的那一段说明了这一点。

## 按需投入更多计算

在前 500 道测试题上，两个模型对每道题在温度 1 下各写了 16 个回答，另写了一个贪心解码的回答；这个贪心解码的回答还按 token 预算截断，并在截断处要求作答。图中还画出下一节的学生模型，它用 8 个样本。

![这篇笔记的每个模型：对多个样本投票，以及在各个预算处截断思考](figures/reasoning-test-time.svg)

**投票有帮助，GRPO 的帮助主要在采样上。** 单个采样回答的正确率，公开模型为 33.4%，GRPO 之后为 41.9%；两者贪心解码的回答，正确率为 46.6% 和 47.0%：GRPO 让模型的样本更接近它最好的回答。16 个样本中最常见的答案，正确率为 56.4% 和 61.8%，比贪心解码高约 10 和 15 个百分点。16 个中至少一个正确的题，占 77.8% 和 83.8%：标准答案出现在样本里的时候，比投票能找出它的时候多。

**预算截断的，是这两个模型没有分开写的东西。** 两个模型都不把思考和答案分开写。它们的回答长约 290 个 token，截断处落在一段解题过程的中间：在 128 个 token 处要求作答，正确率为 4.6% 和 4.4%；在 256 个 token 处，两者都是 36.2%。

## 模仿推理模型的思考

教师模型是 DeepSeek-R1-Distill-Qwen-1.5B。它把 GSM8K 的 960 道训练题逐一想过，每道题在温度 0.6 下写一个回答，最多 2,048 个 token，与其他运行同时进行，用了 258 分钟。它答对了 77.4%。它的回答平均长 1,395 个 token，其中 76.5% 在上限前结束。有 701 个回答写完了思考、结束了，而且答对了，它们就是推理记录。0.5B 模型在其中 601 条上微调，训练全部权重，共两遍，用时 56 分钟；另外 100 条上的损失从 0.997 降到 0.524。

![每个模型的回答是怎样结束的：答对，答错，或者在上限处被截断，截断时在循环中或不在循环中](figures/reasoning-replies.svg)

```
qwen                           46.8% ± 2.7%
out/sft-gsm8k-traces           36.2% ± 2.6%
difference -10.5%, 95% interval -13.4% to -7.8%
```

**学生模型像教师模型那样思考，却不停下。** 给它 2,560 个 token，它的 1,319 个回答中有 474 个写到了上限，其中 448 个陷入了循环：最后 200 个字符在前面已经写过。其中第一个回答先算出 Wendi 的鸡需要多少饲料，写下 `"So, the answer should be 20 cups."`，这是对的；接着写 `"But hold on, the question says"`，把题目重读一遍，又重算一遍，一直到上限。教师模型在前 192 道测试题中有 57 道写到了上限，但没有一次陷入循环：它还在思考。在这 192 道题上，教师模型解出 69.8%，公开的 0.5B 模型解出 45.8%，学生模型解出 35.4%。在学生模型结束了的回答中，53.3% 是对的，公开模型是 48.7%，不过两者并不是同样的题。601 条推理记录教会了 0.5B 模型长时间思考的形式，没有教会它什么时候算想完了。DeepSeek-R1 的作者把 800,000 个样本蒸馏进 1.5B 参数及更大的模型。

**截断循环有一点帮助，投票的帮助更大。** 在前 500 道测试题上，学生模型贪心解码的回答正确率为 37.8%，平均长 1,570 个 token。在 2,048 个 token 处截断，让它在思考结束之后就在那里作答，被截断的 194 个回答中有 25 个是对的，而让它们一直写到 2,560 时对的有 11 个：总的正确率为 40.6%。在 1,024 个 token 处截断，平均有 922 个 token 的思考，正确率为 36.6%；在 512 个 token 处为 19.8%。8 个采样回答平均长 1,904 个 token，逐个来看正确率为 25.9%，其中最常见的答案正确率为 42.6%，这是学生模型的最好成绩。公开模型的 8 个样本：33.4% 和 49.9%。无论截断还是投票，都没能让学生模型赶上公开模型贪心解码的回答：在这些题上，公开模型贪心解码的回答正确率为 46.6%，所用的 token 是学生模型的五分之一。

**贪心解码的回答取决于它所在的批。** 第 7 阶段的评估也给这 500 道题写了贪心解码的回答，但那是在全部 1,319 道题当中写的，所以分在别的批里。两次运行解出的题并不一致：公开模型有 46 道不同，GRPO 之后的模型有 35 道，学生模型有 125 道；这 500 道题，学生模型在那次运行中解出 35.2%，在这次运行中解出 37.8%。换一种分批方式，同样的求和就按另一种顺序相加；用 16 位浮点数时，这可能让两个 token 接近平局的地方倒向另一边，而回答越长，这样的地方越多。在 2,048 个 token 处截断的比较，是在同一次运行之内、对同样的回答做的。

## 运行

```sh
uv run python -c "from minllm import pretrained; pretrained.download('data/r1-distill-qwen-1.5b', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', files=['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'])"   # 教师模型，3.5 GB
uv run scripts/grpo.py --task gsm8k --model qwen --lora 16 --max-new-tokens 512 --kl 0.05 --iterations 120 --out out/grpo-qwen
uv run scripts/evaluate.py --model out/grpo-qwen --task gsm8k
uv run scripts/test_time.py --model qwen
uv run scripts/test_time.py --model out/grpo-qwen
uv run scripts/make_traces.py --n 960                               # 教师模型对 960 道训练题的思考
uv run scripts/make_traces.py --split test --n 192                  # 教师模型自己在开头一批测试题上的得分
uv run scripts/finetune.py --task gsm8k-traces --accumulate 8
uv run scripts/evaluate.py --model out/sft-gsm8k-traces --task gsm8k --max-new-tokens 2560 --batch-size 128
uv run scripts/test_time.py --model out/sft-gsm8k-traces --max-new-tokens 2560 --budgets 64,128,256,512,1024,2048 --samples 8
uv run scripts/analyze_reasoning.py                                 # 各项比较，以及在循环中被截断的回答
```

第一条命令下载的教师模型是 DeepSeek-R1-Distill-Qwen-1.5B，采用 MIT 许可证。它用的是 Qwen 的词表，对话标记是它自己的，能载入同一套模型代码。它思考起来要花些时间：在本书所用的这台笔记本电脑上，960 道题用了 258 分钟，同时还有别的运行。

## 练习

1. 去掉 KL 惩罚，把上限设为 1,024 个 token，再做一次强化学习。回答会变长吗？得分会跟着提高吗？
2. 投票用的样本改在温度 0.6 下采样，而不是 1。16 个样本时，投票在哪个温度下最好？
3. 让 [7b](07b-judge.md) 的 1.5B 裁判从 16 个样本中挑一个，只告诉它题目。它离 pass@16（16 次采样中至少一次解出的概率）有多近？
4. 在教师模型的思考上微调学生模型，分别训练一遍和四遍。训练得更多有帮助吗，还是它开始照抄？
5. 从蒸馏得到的学生模型出发做 GRPO。强化学习能在蒸馏之上再有提高吗？DeepSeek-R1 的作者对他们蒸馏出的模型报告了这样的提高。
6. 在各个预算处截断教师模型自己的思考。那么长的思考，它需要其中多少？

## 实践中

- **分几步训练。** DeepSeek-R1 先在几千条长思维链上微调，再在答案由程序检查的题目上用强化学习训练。这个模型答对的回答像 [9a](09a-self-training.md) 那样留下来，加上其他回答，共约 800,000 个，再用它们从基础模型重新开始微调；最后是在各类请求上做强化学习。第一步给出格式和读得懂的思考，第二步给出准确率。
- **小模型靠蒸馏。** DeepSeek-R1 的作者发现，在大型推理模型的思考上微调的小模型，推理得比只用强化学习训练的同一个模型更好。这里的教师模型就是这样做出来的模型之一。
- **预算是一项设置。** 推理模型在提供服务时可以选择思考多久：一个推理强度，或者一个思考 token 的数目。有些模型受过训练，会遵守这个设置；像这里这样截断思考，是强制执行它的最生硬的办法。
- **每个请求都要付出代价。** 对多个样本投票、带验证器的 best-of-n，以及更长的思考，都是每问一次就花一次计算，而训练只花一次。

## 参考文献

- DeepSeek-AI（2025），《[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)》。用 GRPO 在经过验证的答案上训练的推理模型；只用强化学习训练的 R1-Zero，回答在训练过程中越写越长；以及在它的思考上微调而成的小模型。
- Wei 等（2022），《[Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)》。在答案之前先写出步骤。
- Wang 等（2022），《[Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)》。采样几条思维链，取最常见的答案。
- Muennighoff 等（2025），《[s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393)》。给思考设预算，执行的办法是截断思考并要求作答。
- Snell 等（2024），《[Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314)》。什么时候在提问时多投入计算，比用更大的模型更值得。
- Chen 等（2021），《[Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)》。pass@k，以及用 n 个样本对它的无偏估计（unbiased estimate）。
- Zeng 等（2025），《[SimpleRL-Zoo: Investigating and Taming Zero Reinforcement Learning for Open Base Models in the Wild](https://arxiv.org/abs/2503.18892)》。在小型公开模型上用强化学习训练推理，其中包括 Qwen2.5-0.5B。
