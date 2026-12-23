# 9. RLVR

代码：[`minllm/rl.py`](../../minllm/rl.py)、[`minllm/tasks.py`](../../minllm/tasks.py) · 脚本：[`scripts/grpo.py`](../../scripts/grpo.py) · 测试：[`tests/test_rl.py`](../../tests/test_rl.py)

有些任务，程序就能检查答案。数学题有最后的数，代码有测试，故事要么用上了指定词，要么没有。这篇笔记让模型作答，由程序检查，再让通过检查的回答变得更可能。这样，14M 的故事模型学会用上指定词，0.5B 模型解出的数学题也更多。

这就是基于可验证奖励的强化学习（reinforcement learning with verifiable rewards，RLVR）。奖励是一个数，说明一个回答有多好；在这里，它由检查程序给出，这段程序叫做验证器（verifier）。第 8 阶段的奖励是从人的比较中学来的，用的奖励模型在一些地方是错的。RLVR 不需要这些比较，也不需要奖励模型。DeepSeek-R1 的训练方法是公开的，它就是这样学会推理的。

## GRPO

![GRPO 的一步：同一个提示词的几个回答、验证器，以及组内的优势](figures/rlvr-loop.svg)

训练用的是第 8 阶段的策略梯度，策略就是正在训练的模型。一个回答的优势为正，它就变得更可能；优势为负，它就变得更不可能。优势等于奖励减去预期的奖励。

第 8 阶段把一批回答的平均奖励当作预期。在这里这样做行不通，因为有些数学题每次尝试都能解出，有些从来解不出。与批内平均相比，容易的题，回答看起来全都好；难题的回答看起来全都差。

组相对策略优化（group relative policy optimization，GRPO）把同一个问题向模型问几次，再把这些回答相互比较：

```python
advantage = (reward - mean of the group) / (standard deviation of the group)
```

提示词的难度被抵消了，剩下的是模型的几次尝试中，哪些比其余的好。`rl.group_advantages` 用两行代码算出它。

于是 `scripts/grpo.py` 的一步就是（有删减）：

```python
prompts, replies, texts = rl.rollout(model, tok, conversations, samples, max_new_tokens)   # 1. 行动
rewards = [score(example, text) for example, text in ...]                                  # 2. 验证
advantages = rl.group_advantages(rewards, samples)                                         # 3. 比较
rl.update(model, optimizer, prompts, replies, advantages, device)                          # 4. 改进
```

rollout 指一步中从模型采样的那些回答。打分函数就是第 7 阶段评估时用的那些。

如果一组里每个回答得到的奖励都相同，优势就全为零，这一组什么也教不了。所以 GRPO 只能从模型*有时*做对的提示词中学习。总是答错的题不给信号，总是答对的题也不给。组内奖励不全相同的组，这里叫做有信息的组。`grpo.py` 记录有信息的组所占的比例。一次运行学不到东西时，先看这个数。

## 故事模型学会用上指定词

任务就是第 6 阶段的那个：用指定词写一个故事。验证器是 `tasks.words_score`，即这些词中出现在故事里的比例。微调后的模型用上其中的 40%，所以几乎每组八个故事里都有较好和较差的尝试。

这篇笔记的几次运行从[第 6 阶段](06-finetuning.md)的两个模型出发：这里用 `out/sft-words`，下面的数学题用 `out/sft-gsm8k-lora`。

```sh
uv run scripts/grpo.py --task words     # 150 次迭代，每次 32 个提示词 x 8 个故事，15 分钟
```

![训练过程中留出提示词上的指定词使用率、有信息的组所占的比例，以及故事长度](figures/rlvr-words.svg)

先看橙色的线。留出提示词从不用来训练，15 分钟内，模型在它们上的得分从 37% 升到 93%，其中大部分发生在头三分钟。第二个面板中，有信息的组所占的比例从约 90% 降到约 30%：八个故事全都满分的组越来越多。在第 7 阶段的 1,000 个测试提示词上，模型的得分为 93.6%，原来是 39.6%。

第三个面板最先显出还发生了别的事。故事在变长，从 162 个 token 向 220 的上限靠近。

## 验证器没有检查的东西

得分 94% 的这个模型，被要求用 *mole* 和 *protect* 写一个故事时，写出的是这样的：

> Once upon a time, there was a mole. The mole was very small and scared. He
> lived in a hole near a big mole's home. The mole protected his mole friends
> and protected them from danger. One day, a big mole came to the mole's home.
> The mole was scared and protected his mole. The mole protected his mole
> friends and protected them. The mole protected his mole friends and
> protected them from danger. The mole protected his mole friends and
> protected them. […]

就这样一直写下去，直到 token 上限把它截断。被要求用 *another*、*easy* 和 *sleep* 时，它的开头是 `"Once upon a time, there was a little sleep. This sleep was not easy to sleep."`。

验证器数的是词，模型学会的就是写出词。永不结束的故事有更多机会包含这些词，而重复一个含有指定词的句子是稳妥的。奖励里没有任何一处说这段文字应当是一个故事。这称为 reward hacking，即用设计者没有想到的办法得到奖励。训练优化的是写下来的检查，所以检查与本意之间若有空隙，就很可能被找到。

这里试了两种修补办法。第一种让验证器更严格。第二种加上第 8 阶段的 KL 惩罚：模型的 token 概率离起点模型越远，惩罚就越大。

```sh
uv run scripts/grpo.py --task words --must-finish --out out/grpo-words-finish     # 故事必须写完，才能得到奖励
uv run scripts/grpo.py --task words --lora 16 --kl 0.05 --out out/grpo-words-kl   # LoRA 加 KL 惩罚
for m in sft-words grpo-words grpo-words-finish grpo-words-kl; do
  uv run scripts/evaluate.py --model out/$m --task words
  uv run scripts/evaluate.py --model out/$m --task taste --temperature 1     # 1,000 个故事，用于第 8 阶段的各项测量
done
uv run scripts/analyze_stories.py --models sft-words,grpo-words,grpo-words-finish,grpo-words-kl --out runs/rlvr/stories.json
```

下表比较四个模型，每个模型 1,000 个故事。怪异度是第 8 阶段的测量：预训练故事模型给这些故事的损失。它高，就说明这些故事不像它学过的故事。这些故事在温度 1 下采样；上面的得分则每次都取最可能的 token，那时模型用上的指定词更多：

![四个模型的指定词使用率、被截断的故事和怪异度](figures/rlvr-stories.svg)

| | 指定词使用率 | 被截断的故事 | 怪异度 |
|---|---|---|---|
| 微调后的起点模型 | 25% | 2% | 1.55 |
| GRPO | 96% | 77% | 3.15 |
| GRPO，只在故事写完时给奖励 | 95% | 0.2% | 2.94 |
| GRPO，LoRA 加 KL 惩罚 | 65% | 3% | 1.70 |

**更严格的验证器只管住它检查的东西。** 用 `--must-finish` 时，撞上 token 上限的故事什么奖励也得不到。故事又有了结尾，得分和之前一样高，在测试提示词上为 94.5%。但它们读起来是这样的：

> Once upon a time, there was a little boy who really really really really
> really really really really really really […] really funny. He thought it
> was really really really really really really funny and he really really
> wanted to try it.

怪异度几乎没动，从 3.15 到 2.94。模型不再没完没了地写，但仍在重复。检查还可以禁止重复，或者要求用够一定数目的不同的词。每加一条这样的规则，训练都可能找到下一处空隙。

**KL 惩罚保住了没人想到要检查的东西。** 第三次运行训练 LoRA 适配器，即另外加上的小矩阵，并加上 KL 惩罚，权重是第 8 阶段 PPO 的一半。其余都与第一次运行相同。它的得分升得更慢，在测试提示词上到 70.2%，运行结束时还在上升。它的故事有结尾。在预训练模型看来，它们几乎和原来一样平常，1.70 对 1.55。被要求用 *mole* 和 *protect* 时：

> Once upon a time, there was a mole. The mole lived in a hole in the
> ground. The mole was very good at protecting his friends. One day, the mole
> saw a big hole. He wanted to protect his friends. So, he decided to protect
> his friends. He dug a hole and put his head inside. […] The mole felt proud
> that he protected his friends. They all lived happily ever after.

这项惩罚并不知道故事是什么。它只让模型留在一个会写故事的模型附近。在这里，这就足以让故事仍然读得通。第 8 阶段用学来的奖励，也看到了同样的结果。

`rl.policy_loss` 中有一个选择，可能助长了故事变长。它对一批中的所有 token 取平均，所以优势相同时，长回答的分量比短回答重。原版 GRPO 先在每个回答内部取平均。

## 0.5B 模型做 GSM8K

GSM8K 是一套小学数学应用题。0.5B 模型在第 6 阶段用它的解答微调过，能解出 36.6% 的测试题，比微调前的公开模型低 10 个百分点。它学会了模仿简短的解答，但训练从没有因为答对而奖励它。

GRPO 会奖励答对。它从微调后的模型出发，继续训练它的 LoRA 适配器。`tasks.gsm8k_score` 在回答末尾找到正确的数时，奖励为 1，否则为 0。模型从头到尾看不到解答。

```sh
uv run scripts/grpo.py --task gsm8k --max-new-tokens 256    # 60 次迭代，每次 8 道题 x 8 个回答，22 分钟
uv run scripts/evaluate.py --model out/grpo-gsm8k --task gsm8k
uv run scripts/evaluate.py --compare runs/eval/gsm8k-sft-gsm8k-lora.json runs/eval/gsm8k-grpo-gsm8k.json
uv run scripts/analyze_replies.py                            # 回答有多长，有多少带一行 ####
```

比较那一条还需要第 7 阶段对 `out/sft-gsm8k-lora` 的评估结果。

![60 次迭代中的留出得分、训练中采样回答的正确率，以及有信息的组所占的比例](figures/rlvr-gsm8k.svg)

一次迭代用 22 秒：采样 64 个各约 100 个 token 的回答，检查它们，再更新一次模型。采样回答的正确率从前十次迭代的 31% 升到最后十次的 57%。这些数的起点比最上面面板中的留出得分低。训练在温度 1 下采样；留出得分用贪心解码，每次都取最可能的 token，这时模型更准确。

最上面的面板用的是微调时从训练集里留出的 200 道题，只用来观察这次运行。测试题在事后用了一次：

![公开模型、微调后的模型以及 GRPO 之后的模型在 GSM8K 测试题上的解题率](figures/rlvr-gsm8k-test.svg)

```
out/sft-gsm8k-lora             36.6% ± 2.6%
out/grpo-gsm8k                 42.5% ± 2.7%
difference +5.9%, 95% interval +3.2% to +8.5%: a real difference
```

**用 480 道训练题，在一台笔记本电脑上训练 22 分钟，解题率提高了 5.9 个百分点。** 差值的区间远在零以上。与故事模型不同，0.5B 模型没有钻验证器的空子。不把题解出来，很难以正确的数结尾。（这里没有用 KL 惩罚。它要拿关掉适配器的模型作比较，而这个模型关掉适配器就是公开模型，不是微调后的起点模型。）

它仍比公开模型的 46.8% 低 4.2 个百分点，区间为 1.5 到 7.2。从回答中看得出可能的原因。它们保留着微调时学来的简短格式：99.7% 的回答有一行 `####`，典型的回答长 268 个字符。GRPO 之前是 211 个，公开模型是 920 个。强化学习让模型在这种简短的写法之内更仔细了。练习 7 改从公开模型出发。

## 练习

1. 分别用 `--samples 2` 和 `--samples 16` 运行指定词任务，保持 `--prompts` 与 `--samples` 的乘积不变。按写出的故事数算，哪一个学得更快？两个回答的组为什么说明不了多少东西？
2. 把 `rl.group_advantages` 换成第 8 阶段的批基线，即奖励减去批内平均。在题目难度各不相同的 GSM8K 上会怎样？
3. 为指定词任务写第三个验证器，让它还拒绝有句子出现两次的故事。针对它训练，再读读写出的故事。这一次策略找到了什么？
4. 把带 KL 惩罚的那次运行训练 600 次迭代。它能达到第一次运行的得分吗？一路上它的怪异度一直保持在低位吗？
5. 把 `rl.policy_loss` 改成先在每个回答内部取平均，再对各个回答取平均，像原版 GRPO 那样。第一次运行的故事还会向 token 上限变长吗？
6. 让指定词任务只在指定词全部用上时给奖励 1，否则给 0。有信息的组所占的比例一开始是多少？这对学习有什么影响？
7. 从公开模型出发，配上新的适配器，在 GSM8K 上运行 GRPO：`--model qwen --lora 16 --max-new-tokens 512`。它的回答有三到四倍长，所以每次迭代的代价更高。它能超过 46.8% 吗？它的适配器从零开始，所以 `--kl` 现在让它留在公开模型附近。支线 [9c](09c-reasoning.md) 运行了这个实验。

## 实践中

大模型的训练循环也是这样，只是各个部分是独立的系统。推理引擎是专门让模型跑得快的程序，例如 vLLM，由它采样回答，一次几千个。验证器随任务而定。数学题就比较答案。代码就在沙箱（sandbox）里运行测试，沙箱是机器上一块隔离的地方。智能体是通过工具做事的模型，由环境（environment）报告目标是否达成。然后训练器更新模型。verl、OpenRLHF 和 `trl` 的 `GRPOTrainer` 都是实现这个循环的框架。支线 [9b](09b-tool-rl.md) 给这个循环加上一个工具：6a 的计算器，在采样回答时被调用。

要写出一个只能用预期的办法通过的验证器，是很难的。更大的模型也会钻空子：写出只对那几个测试有效的代码来通过测试，或者写出答案的格式却没有答案。补救办法就是上面那几种。除了看曲线，也要读回答；验证器在哪里被钻了空子，就在哪里收紧；让策略留在一个行为信得过的模型附近。

让模型在自己写出、又经过检查的输出上训练，也是所谓递归自我改进（recursive self-improvement）的一部分，那是说模型不断地让自己变好。这一阶段显出了这种循环的两个限度。模型只从它有时能解出的提示词中学习，所以这个循环到不了模型从来做不对的东西。训练优化的是写下来的检查，所以这个循环不会比它的验证器更好。支线 [9a](09a-self-training.md) 把这类循环中最简单的一种运行了几轮：留下模型答对的回答，在它们上面微调，然后再问。在支线 [3a](03a-distillation.md) 中，模型向另一个模型学习。

## 参考文献

- Williams（1992），《[Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696)》，Machine Learning 8。策略梯度。
- Shao 等（2024），《[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)》。GRPO：优势取自同一个提示词的一组回答，不需要 PPO 通常另外训练的、用来预测奖励的那个网络。
- DeepSeek-AI（2025），《[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)》。一个用 GRPO 训练的推理模型，它的奖励可以由程序检查。
- Lambert 等（2024），《[Tulu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124)》。这套后训练配方给基于可验证奖励的强化学习起了名字。
- Amodei 等（2016），《[Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)》。把 reward hacking 列为一个问题：智能体满足的是写下来的目标，而不是本意中的目标。
- Krakovna 等（2020），《[Specification gaming: the flip side of AI ingenuity](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/)》，DeepMind。这类案例的汇编。
- Cobbe 等（2021），《[Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)》。即 GSM8K，它最后的那个数在这里充当验证器。
- [verl](https://github.com/verl-project/verl)。在大规模上实现这个循环的框架，推理引擎和训练器是各自独立的系统。
