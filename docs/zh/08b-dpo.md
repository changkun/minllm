# 8b. 用 DPO 训练解题

代码：[`minllm/dpo.py`](../../minllm/dpo.py) · 脚本：[`scripts/make_preferences.py`](../../scripts/make_preferences.py)（`--task gsm8k`）、[`scripts/dpo.py`](../../scripts/dpo.py)、[`scripts/analyze_dpo.py`](../../scripts/analyze_dpo.py) · 测试：[`tests/test_dpo.py`](../../tests/test_dpo.py) · 结果：[`runs/dpo/`](../../runs/dpo/)

这是[第 8 阶段](08-rlhf.md)的支线，不是流水线的一步。第 8 阶段用 DPO 在模拟标注员给出的比较上训练故事模型，用了 80 秒。这里把同一种方法用在 0.5B 模型和 GSM8K 上，由第 9 阶段的验证器充当标注员：模型对同一道题写出的两个回答中，正确回答比错误回答更受偏好。

这样，从检查过的回答中学习的三种办法，就从同一个起点出发，摆在了一起。[9a](09a-self-training.md) 的自训练（self-training）在正确回答上微调，把错误回答丢掉。DPO 拿正确回答与错误回答成对地训练。GRPO（第 9 阶段）从每一个回答中学习，并在学习过程中采样新的回答。三者都从第 6 阶段的模型出发，这个模型用 LoRA 在 GSM8K 的解答上微调过，能解出 36.6% 的测试题。

这篇笔记需要第 6 阶段的那个模型，以及第 9 阶段和 9a 的评估结果，用来作比较。

## 由验证器给出的回答对

`make_preferences.py --task gsm8k` 让模型对 480 道训练题各作答 8 次，温度为 1，最多 256 个 token，与第 9 阶段相同。题目和随机种子都与 9a 的第一轮相同，正确回答所占的比例、至少有一个正确回答的题所占的比例也都相同，一个回答都不差：就日志所能说明的而言，这些正是自训练在第一轮中学习的那些回答。

回答要算正确，模型必须写完了它，而且其中最后一个数就是答案。然后 `dpo.pairs` 从每道题中取至多两对，每对是一个正确回答和一个错误回答，同一段文字不用两次：

| 480 道题的 3,840 个回答 | |
|---|---|
| 正确 | 32.9% |
| 只有正确回答的题 | 16 |
| 只有错误回答的题 | 133 |
| 两种回答都有、能给出回答对的题 | 331 |
| 回答对 | 551 |

回答全对或全错的题，说明不了哪个回答更好，也给不出回答对。回答对中的正确回答平均长 85 个 token，错误回答长 91 个；错误回答中有 99.3% 是写完了的：它们错在算了什么，而不是被截断。

## 训练

`scripts/dpo.py` 就是第 8 阶段的那个脚本，只做了三处改动，好让它承载得了 0.5B 模型。参考策略（reference policy）就是开始时的模型，即第一步之前的策略；所以训练前在回答对上过一遍，就能得到之后需要参考策略提供的每一个对数概率，不必再存一份模型。每步的 16 对，每次只算其中两对，梯度累加起来。模型用 16 位浮点数计算，与第 6 阶段相同。训练在第 6 阶段的 LoRA 适配器上继续，GRPO 和自训练也是这样做的。损失就是第 8 阶段的那个，现在放在 `minllm/dpo.py` 中：

```python
gain = logp - reference[:, rows]             # 每个回答的概率比开始时高了多少
loss = dpo.loss(gain[0], gain[1], beta)      # -log sigmoid(beta * (正确回答的 gain - 错误回答的 gain))
```

一共五次运行，都用 beta 0.1、每步 16 对：用 GRPO 的学习率 5e-5 训练一遍和两遍；用 1e-5 和 2e-6 各训练两遍；再用 5e-5 训练两遍，并加上正确回答自身的损失。两个较小的学习率是在最初几次 5e-5 的运行之后才加上的，选定时还没有看到它们自己的任何结果：DPO 的损失是对整个回答求和，所以在同样的学习率下，它走的步子比微调大。一遍是 34 步，两遍约需 11 分钟。每 10 步，用贪心解码给 200 道留出训练题打一次分，与 GRPO 的做法相同。这些分数只能当作进展的信号：200 道题给出的区间，上下各约 7 个百分点。

![三次运行在两遍训练中的留出训练题解题率，以及正确回答与错误回答的概率各变化了多少](figures/dpo-curves.svg)

## 两个回答都可能下降

DPO 只看两个回答的概率增量之差。学习率为 1e-5 时，它起到了本来的作用：在第二遍的最后五步中，正确回答的概率比开始时高 1.6 奈特，错误回答低 4.2 奈特。

学习率为 5e-5 时，从第一遍起两者就都在下降。到第 30 步，正确回答的概率低了 2.7 奈特，错误回答低了 5.4 奈特，损失却几乎没动，从 0.693 到 0.595。第二遍中，模型再次遇到每一对，并把它们全部分开：损失降到 0.05；在最后五步中，错误回答的概率比开始时低了 91 奈特，正确回答低了 21.5 奈特。留出训练题的解题率从 46.5% 降到 33.5%。

正确回答是 DPO 偏好的那一个，它的概率却下降了。只要错误回答下降得更快，两个回答一起下降时，损失照样会变小。这称为似然位移（likelihood displacement）。Pal 等发现，只差几个 token 的回答对，这种现象最严重；而数学题的正确回答与错误回答看起来很像，9a 也发现了这一点：形式相同，步骤相同，只在一两个数上出现分歧。像 Pang 等在数学题上做的那样，加上正确回答自身的逐 token 损失（`--nll 1`），就能让正确回答不再下降：在同样的学习率下，正确回答最终的概率高 5.5 奈特，错误回答低 32.5 奈特。

## 测试集上的结果

![起点模型、自训练、五次 DPO 运行与 GRPO 在 GSM8K 测试题上的解题率](figures/dpo-gsm8k.svg)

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

**没有一种设置带来提高。** 两个较小的学习率和只训练一遍的运行，最终与起点模型的差别都在噪声之内；让模型变化最大的两次运行，最终低于起点模型。加上正确回答自身损失的那次运行，在留出训练题上看起来最好，达到 49.5%，在测试集上却少了 2.8 个百分点：200 道题分辨不出来。自训练用这些回答再加上第二轮，最终为 35.4%。GRPO 采样的回答与 DPO 一样多，最终为 42.5%，比学习率 1e-5 的 DPO 高 7.4 个百分点，区间为 4.7 到 9.9。

学习率 5e-5、训练两遍的普通 DPO，写出的回答与起点模型形式相同，以答案结尾的频率也一样，只是答错的题更多：在测试题中，起点模型解出而它没解出的有 221 道，起点模型没解出而它解出的有 123 道。

**回答对一成不变。** 三种方法看到的是同一种数据：起点模型的回答，由程序检查过。DPO 在训练之前采样一次回答，自训练每轮采样一次。GRPO 在它的 60 步中每一步都采样 64 个新回答，取自当时的模型，所以它的比较始终针对模型眼下写出的东西。文献把这一点看作在线（online）方法表现更好的原因：Xu 等发现，在他们做的每一项测试中，PPO 都胜过 DPO，而 DPO 受到模型与其偏好数据之间差距的损害；Tajwar 等发现，在训练过程中从模型采样，以及压低它的坏回答，两者都很重要。在这里，DPO 每走一步，这个差距都在变大：它把回答对学得越多，这些回答对就越不像它自己写的。练习 1 测量新采样的回答对会带来什么变化。

规模也小。从一个只能解出三分之一题目的模型得到 551 对，是很少的。Qwen2.5 的离线训练用约 150,000 对做了同样的事，这些对由答案匹配和运行代码来检查，只训练一遍，然后接着做在线强化学习。

## 运行

这些命令需要第 6 阶段的 `out/sft-gsm8k-lora`，以及这个模型、第 9 阶段的 `out/grpo-gsm8k` 和 9a 的 `out/self-gsm8k` 在测试集上的评估结果，`analyze_dpo.py` 拿它们作比较。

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

1. 从学习率 1e-5 训练出的模型采样新的回答对，再训练一轮；Pang 等这样做了四轮。由模型自己当前的回答组成的回答对，能在第一轮没有提高的地方带来提高吗？把采样的回答数与 GRPO 的比一比。
2. 在学习率 5e-5 下，把 `--beta` 分别改成 0.5 和 0.02。哪一个能让正确回答不再下降？留出训练题上的结果会怎样？
3. `dpo.pairs` 把每个正确回答与一个错误回答配对。改为把一道题的每个正确回答与每个错误回答都配对。来自同样题目的更多回答对有没有用？
4. 从公开模型出发，配上新的适配器：生成回答对和运行 `dpo.py` 时都用 `--model qwen`，后者要先加上对 `--lora 16` 的支持。公开模型的回答更长，答对得也更多。DPO 对更强的模型有帮助吗？
5. 读十个学习率 5e-5 第二遍中的回答对，并与训练后的模型现在对这些题写出的回答放在一起读。关于错误回答，它学到了什么？

## 实践中

- **Qwen2.5 的对话模型**在强化学习的开头就用了这种设置做后训练：对微调后的模型重新采样回答，用答案匹配或运行代码来检查，通过的回答比没通过的更受偏好，约 150,000 对，DPO 训练一遍。之后才是用 GRPO 的在线强化学习。
- **迭代式的变体**从训练后的模型采样新的回答对，再训练一次。Pang 等用加上正确回答损失的 DPO，经过四轮，把 Llama-2-70B-Chat 在 GSM8K 上的得分从 55.6% 提高到 81.6%，而只用 DPO 时达到 61.8%。
- **防止正确回答下降的办法**：像这里和 Pang 等那样，给正确回答加一项损失；在它低于起点时加惩罚（DPO-Positive）；或者去掉使它下降的那些回答对（Razin 等）。`trl` 的 `DPOTrainer` 把第一种作为选项提供，即 `rpo_alpha`。
- **在程序能检查答案的地方**，近来的配方，包括 Qwen2.5 和 DeepSeek-R1 的配方，都以在线强化学习收尾，就像第 9 阶段那样。

## 参考文献

- Rafailov 等（2023），《[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)》。即 DPO。
- Pang 等（2024），《[Iterative Reasoning Preference Optimization](https://arxiv.org/abs/2404.19733)》。由最终答案判定对错的正确思维链（chain of thought）与错误思维链组成回答对；DPO 加上正确回答的损失；每一轮都用新的回答对。
- Pal 等（2024），《[Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive](https://arxiv.org/abs/2402.13228)》。DPO 会降低被偏好回答的概率，只差几个 token 的回答对最严重；以及一种防止这种下降的惩罚。
- Razin 等（2024），《[Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847)》。被偏好的回答为什么会下降，以及哪些回答对会让它下降。
- Xu 等（2024），《[Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study](https://arxiv.org/abs/2404.10719)》。在他们的测试中 PPO 胜过 DPO；DPO 对模型与其偏好数据之间的差距很敏感。
- Tajwar 等（2024），《[Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data](https://arxiv.org/abs/2404.14367)》。在训练过程中从模型采样，并压低它的坏回答。
- Qwen Team（2024），《[Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)》。先在由答案匹配和执行代码检查过的回答上做离线 DPO，再做在线 GRPO。
