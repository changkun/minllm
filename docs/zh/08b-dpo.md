# 8b. 用 DPO 训练解题

代码：[`minllm/dpo.py`](../../minllm/dpo.py) · 脚本：[`scripts/make_preferences.py`](../../scripts/make_preferences.py)（`--task gsm8k`）、[`scripts/dpo.py`](../../scripts/dpo.py)、[`scripts/analyze_dpo.py`](../../scripts/analyze_dpo.py) · 测试：[`tests/test_dpo.py`](../../tests/test_dpo.py) · 结果：[`runs/dpo/`](../../runs/dpo/)

这是[第 8 阶段](08-rlhf.md)的支线，不是流水线的一步。让模型把同一道数学题答八次，有的回答对，有的回答错，一段程序就能分清。第 8 阶段的 DPO 从成对的好回答与差回答中学习，正好可以用这样的回答对。这篇笔记在 0.5B 模型和 GSM8K 上试这个办法，GSM8K 是一套小学数学应用题。结果没有一种设置有用，其中一种还让模型差了很多。这篇笔记说明这是怎样发生的。

从检查过的回答中学习，还有另外两种办法，下面都拿来与 DPO 比较。[9a](09a-self-training.md) 的自训练（self-training）在正确回答上微调，把错误回答丢掉。[第 9 阶段](09-rlvr.md)的 GRPO 从正确和错误的回答中学习，并在学习过程中采样新的回答。三者都从第 6 阶段的同一个模型出发，这个模型用 LoRA 在 GSM8K 的解答上微调过，能解出 36.6% 的测试题。

## 由验证器给出的回答对

验证器（verifier）就是检查回答的那段程序。回答要算正确，模型必须写完了它，而且其中最后一个数就是答案。

`make_preferences.py --task gsm8k` 让模型对 480 道训练题各作答 8 次，温度为 1，最多 256 个 token，与第 9 阶段相同。题目和随机种子都与 9a 的第一轮相同。日志中两边的正确回答数也一样，所以自训练第一轮所学的，很可能就是这些回答。

然后 `dpo.pairs` 从每道题中取至多两对。每对是一个正确回答和一个错误回答，同一段文字不用两次。下表是这 480 道题的统计：

| 480 道题的 3,840 个回答 | |
|---|---|
| 正确 | 32.9% |
| 只有正确回答的题 | 16 |
| 只有错误回答的题 | 133 |
| 两种回答都有、能给出回答对的题 | 331 |
| 回答对 | 551 |

回答全对或全错的题，给不出回答对。回答对中，正确回答平均长 85 个 token，错误回答长 91 个。错误回答中有 99.3% 在上限之前就写完了，可见它们几乎都错在计算上。

## 训练

`scripts/dpo.py` 就是第 8 阶段的那个脚本。DPO 拿模型与一个冻结的参考策略（reference policy）比较，参考策略就是第一步训练之前的模型。有三处做法，让 0.5B 模型在内存里放得下：

- 脚本在训练前把参考策略对所有回答对的对数概率一次算好，所以不必再存一份模型。
- 每步有 16 对，每次只算其中两对，梯度累加起来。
- 模型用 16 位浮点数计算，与第 6 阶段相同。

训练在第 6 阶段的 LoRA 适配器上继续，适配器就是另外加上的小矩阵；GRPO 和自训练也是这样做的。损失就是第 8 阶段的那个，现在放在 `minllm/dpo.py` 中：

```python
gain = logp - reference[:, rows]             # 每个回答的概率比开始时高了多少
loss = dpo.loss(gain[0], gain[1], beta)      # -log sigmoid(beta * (正确回答的 gain - 错误回答的 gain))
```

一共五次运行，都用 beta 0.1、每步 16 对。三次用 GRPO 的学习率 5e-5：训练一遍，训练两遍，训练两遍并加上正确回答自身的损失。另外两次用 1e-5 和 2e-6，各训练两遍。这两个较小的学习率是在最初几次 5e-5 的运行之后加上的，选定时还不知道它们自己的任何结果。DPO 的损失是对整个回答求和，所以在同样的学习率下，它走的步子比微调大。

一遍是 34 步，两遍约需 11 分钟。每 10 步，模型作答 200 道留出的训练题，留出是说从不拿它们来训练。作答用贪心解码，每次都取最可能的 token。这个分数只能粗略反映进展，因为 200 道题给出的区间，上下各约 7 个百分点。

![三次运行在两遍训练中的留出训练题解题率，以及正确回答与错误回答的概率各变化了多少](figures/dpo-curves.svg)

## 两个回答都可能下降

一个回答的增量（gain），是它的对数概率从开始到现在的变化。单位是奈特（nat），即自然对数的单位。增量为 1 奈特，这个回答的概率就变成原来的 2.7 倍；增量为 −1 奈特，概率就只剩原来的 1/2.7。

DPO 只看两个增量之差。学习率为 1e-5 时，它起到了本来的作用。在最后五步中，正确回答比开始时高 1.6 奈特，错误回答低 4.2 奈特。

学习率为 5e-5 时，从第一遍起两者就都在下降。到第 30 步，正确回答低了 2.7 奈特，错误回答低了 5.4 奈特，损失只从 0.693 降到 0.595。第二遍中，模型再次遇到每一对，并把它们几乎全部分开。在最后五步中，损失平均为 0.11。这时错误回答比开始时低 91 奈特，正确回答也低了 21.5 奈特。留出训练题的解题率从 46.5% 降到 33.5%。

DPO 偏好的是正确回答，正确回答的概率却下降了。只要错误回答下降得更快，两个回答一起下降时，损失照样会变小。Razin 等把这称为似然位移（likelihood displacement）。Pal 等发现，回答对只差几个 token 时，这种现象最严重。数学题的正确回答与错误回答就很像，9a 说明了这一点：形式相同，步骤相同，只有一两个数不同。

一种补救办法，是像 Pang 等在数学题上做的那样，加上正确回答自身的逐 token 损失（`--nll 1`）。在同样的学习率下，正确回答最终比开始时高 5.5 奈特，错误回答低 32.5 奈特。

## 测试集上的结果

![起点模型、自训练、五次 DPO 运行与 GRPO 在 GSM8K 测试题上的解题率](figures/dpo-gsm8k.svg)

`analyze_dpo.py` 把每次运行与起点模型逐题比较。下表每行是一次运行：

```sh
uv run scripts/analyze_dpo.py
```

| 对照：起点模型 36.6% | 解题率 | 差值 | 95% 置信区间 |
|---|---|---|---|
| DPO，学习率 2e-6 | 35.7% | −0.9 | −2.4 到 +0.4 |
| DPO，学习率 1e-5 | 35.2% | −1.4 | −3.5 到 +0.5 |
| DPO，学习率 5e-5，一遍 | 34.6% | −2.0 | −4.7 到 +0.5 |
| DPO，学习率 5e-5，两遍 | 29.2% | −7.4 | −10.2 到 −4.9 |
| DPO，学习率 5e-5，加正确回答的损失 | 33.8% | −2.8 | −5.3 到 −0.3 |

**没有一种设置带来提高。** 两个较小的学习率和只训练一遍的运行，最终与起点模型的差别都在噪声之内，即差值的区间包含零。让模型变化最大的两次运行，最终低于起点模型。加上正确回答自身损失的那次运行，在留出训练题上看起来最好，达到 49.5%，在测试集上却少了 2.8 个百分点。200 道题太少，分辨不出来。

自训练用的很可能就是这些回答，再加上第二轮新采样的回答，最终为 35.4%。GRPO 采样的回答与 DPO 一样多，最终为 42.5%。它比学习率 1e-5 的 DPO 高 7.4 个百分点，区间为 4.7 到 9.9。

学习率 5e-5、训练两遍的 DPO，写出的回答仍与起点模型形式相同，以答案结尾的频率也一样，只是答错的题更多。在测试题中，起点模型解出而它没解出的有 221 道，起点模型没解出而它解出的有 123 道。

**回答对没有跟着模型变。** DPO 在训练之前采样一次回答，自训练每轮采样一次。GRPO 在它的 60 步中每一步都采样 64 个新回答，取自当时的模型。一边训练一边采样的方法称为在线（online）方法。这里的 DPO 是离线的：它每走一步，手里的回答对就更不像模型现在写的东西。有两篇论文谈到这个差距。Xu 等发现，在他们做的每一项测试中，PPO 都胜过 DPO，而模型与偏好数据不一致时，DPO 会受损。Tajwar 等发现，在训练过程中从模型采样有帮助，压低它的坏回答也有帮助。这个差距是不是这里的原因，没有测试。练习 1 试一试新采样的回答对。

规模也小。只有 551 对，而且来自一个只能解出三分之一题目的模型。公开模型所属的 Qwen2.5，在这一步用了约 150,000 对。

## 运行

这些命令需要[第 6 阶段](06-finetuning.md)的 `out/sft-gsm8k-lora`。`analyze_dpo.py` 还需要三个模型在测试集上的评估结果：这个模型、第 9 阶段的 `out/grpo-gsm8k` 和 9a 的 `out/self-gsm8k`。

```sh
uv run scripts/make_preferences.py --task gsm8k          # 3,840 个回答、551 对，15 分钟
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k-lr1e-5 --lr 1e-5 --batch-size 16 --chunk 2 --epochs 2 --eval-every 10    # 11 分钟
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k-lr2e-6 --lr 2e-6 --batch-size 16 --chunk 2 --epochs 2 --eval-every 10
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k-1 --batch-size 16 --chunk 2 --epochs 1 --eval-every 10
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k --batch-size 16 --chunk 2 --epochs 2 --eval-every 10
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k-nll --nll 1 --batch-size 16 --chunk 2 --epochs 2 --eval-every 10
for m in dpo-gsm8k-lr1e-5 dpo-gsm8k-lr2e-6 dpo-gsm8k-1 dpo-gsm8k dpo-gsm8k-nll; do uv run scripts/evaluate.py --model out/$m --task gsm8k; done   # 每个 3 分钟
uv run scripts/analyze_dpo.py
```

训练日志写到 `out/<run>/log.jsonl`，`analyze_dpo.py` 从那里读取；`runs/dpo/` 保存着上面各次运行的日志。

## 练习

1. 从学习率 1e-5 训练出的模型采样新的回答对，再训练一轮；Pang 等这样做了四轮。第一轮没有提高，换成模型当前的回答组成的回答对，会有提高吗？把采样的回答数与 GRPO 的比一比。
2. 在学习率 5e-5 下，把 `--beta` 分别改成 0.5 和 0.02。哪一个能让正确回答不再下降？留出训练题上的结果会怎样？
3. `dpo.pairs` 把每个正确回答与一个错误回答配对。改为把一道题的每个正确回答与每个错误回答都配对。来自同样题目的更多回答对有没有用？
4. 从公开模型出发，配上新的适配器。生成回答对和运行 `dpo.py` 时都用 `--model qwen`，后者要先加上对 `--lora 16` 的支持。公开模型的回答更长，答对得也更多。DPO 对更强的模型有帮助吗？
5. 读十个学习率 5e-5 第二遍中的回答对，并与训练后的模型现在对这些题写出的回答放在一起读。关于错误回答，它学到了什么？

## 实践中

- **Qwen2.5 的对话模型**在微调之后就是这样训练的。微调后的模型回答新的题，再比对答案或运行代码来检查，通过的回答比没通过的更受偏好。这样得到约 150,000 对，DPO 在上面训练一遍。接下来是用 GRPO 的在线强化学习，由奖励模型打分。
- **迭代式的变体**从训练后的模型采样新的回答对，再训练一次。Pang 等用加上正确回答损失的 DPO 训练四轮，把 Llama-2-70B-Chat 在 GSM8K 上的得分从 55.6% 提高到 81.6%。只用 DPO 时是 61.8%。
- **防止正确回答下降，有三种办法。** 一是像这里和 Pang 等那样，给正确回答加一项损失。二是在它低于起点时加惩罚（DPO-Positive）。三是去掉使它下降的那些回答对（Razin 等）。在 `trl` 库中，第一种就是 `DPOConfig` 的 `loss_type=["sigmoid", "sft"]`。
- **在程序能检查答案的地方**，近来的配方一边训练一边采样，就像第 9 阶段那样。DeepSeek-R1 就是一例。

## 参考文献

- Rafailov 等（2023），《[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)》。即 DPO。
- Pang 等（2024），《[Iterative Reasoning Preference Optimization](https://arxiv.org/abs/2404.19733)》。由最终答案判定对错的正确思维链（chain of thought）与错误思维链组成回答对；DPO 加上正确回答的损失；每一轮都用新的回答对。
- Pal 等（2024），《[Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive](https://arxiv.org/abs/2402.13228)》。DPO 会降低被偏好回答的概率，只差几个 token 的回答对最严重；以及一种防止这种下降的惩罚。
- Razin 等（2024），《[Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847)》。被偏好的回答为什么会下降，以及哪些回答对会让它下降。
- Xu 等（2024），《[Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study](https://arxiv.org/abs/2404.10719)》。在他们的测试中 PPO 胜过 DPO；DPO 对模型与其偏好数据之间的差距很敏感。
- Tajwar 等（2024），《[Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data](https://arxiv.org/abs/2404.14367)》。在训练过程中从模型采样，并压低它的坏回答。
- Qwen Team（2024），《[Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)》。先做离线 DPO，回答由比对答案和运行代码来检查；再做在线 GRPO。
