# 9b. 带工具的强化学习

代码：[`minllm/tools.py`](../../minllm/tools.py)（`rollout`）、[`minllm/rl.py`](../../minllm/rl.py) · 脚本：[`scripts/grpo.py`](../../scripts/grpo.py)（`--task gsm8k-tools`） · 测试：[`tests/test_tools.py`](../../tests/test_tools.py)、[`tests/test_rl.py`](../../tests/test_rl.py) · 结果：[`runs/rlvr/`](../../runs/rlvr/)

这是[第 9 阶段](09-rlvr.md)的支线，不是流水线的一步。给模型一个计算器，让它带着计算器解数学题，最后的数对了就给奖励。这篇笔记在 0.5B 模型和 GSM8K 上这样做，GSM8K 是一套小学数学应用题。Search-R1 和 ReTool 等已发表的模型，就是这样学会用工具的。在这里，得分没有提高，所以这篇笔记转而看模型变了什么。

模型来自 [6a](06a-tool-calling.md)。它在 GSM8K 的解答上微调过，解答里的每次计算都换成了对计算器的一次调用。它学会了每道题调用 3.4 次，格式总是正确，解出的题却不比以前多。它选错了要算的东西，计算器修不好这一点。微调让它看到调用该放在哪里，却从没告诉它一次调用有没有帮助。

第 9 阶段的强化学习方法 GRPO 能给出这个信号。它对一道题采样几个回答，让奖励较高的变得更可能。这里在采样回答的同时执行调用，于是奖励评判的是整段对话：模型写了什么，向工具问了什么，拿到结果后又做了什么。

## 一个回答分成几轮

现在采样得到的一个回答有好几轮。模型写到一次调用为止，工具返回结果，模型接着写，直到它不再调用、直接作答。右边的说明标出每一部分是谁写的：

```
<|im_start|>assistant
Natalia sold 48/2 =
<tool_call>
{"name": "calculate", "arguments": {"expression": "48/2"}}
</tool_call><|im_end|>                       模型的 token
<|im_start|>user
<tool_response>
24
</tool_response><|im_end|>                   工具的 token，以及格式的 token
<|im_start|>assistant
24 clips in May. ...                         又是模型的 token
```

`tools.rollout` 一次采样一批这样的对话。每一遍，它为每段尚未结束的对话生成下一轮，执行其中的调用，把结果写回去。没有调用的对话就结束了。它与 6a 用于评估的 `tools.run` 有两点不同：

- **采样得到的 token id 原样保留。** `run` 把每一轮存成文本，到下一遍再把整段对话重新编码。这可能改变 id。例如，模型把一个空格和一个词写成两个 token，重新编码后却成了一个。策略梯度必须在模型真正选出的 token 上计算。所以 `rollout` 把采样得到的 id 直接接在后面，只对工具的那一轮做编码。
- **每个 id 都带一个记号，说明它是不是模型写的。** 模型会读到工具的结果和包在外面的对话格式，但从不在它们上面训练。它们不是模型选的，在上面训练，会教模型去预测计算器的输出。`rl.batch` 取这些记号，把其余的目标设为 -100，即损失会忽略的值；第 6 阶段对提示词也是这样做的。

`test_rollout_keeps_the_sampled_ids` 把结果与 `tools.encode` 写出的对话比较。两者的 id 相同，带记号的正是微调会学习的那些 token。

## 从 6a 的模型出发做 GRPO

这次运行的设置与第 9 阶段相同，只是从 6a 的模型出发。它做 60 次迭代，每次 8 道训练题，每道题采样 8 个回答。它训练 LoRA 适配器，即另外加上的小矩阵，不加 KL 惩罚。最后的数正确时奖励为 1，否则为 0。一次迭代用时的中位数是 3.6 分钟，第 9 阶段是 20 秒。这次运行与另外两次运行共用 GPU，所以从用时看不出工具的代价有多大。

![60 次迭代中留出题上的解题率、采样回答的正确率和每个回答的调用次数，并与第 9 阶段的运行比较](figures/tool-rl-curves.svg)

**训练奖励的上升与第 9 阶段一样。** 采样回答的正确率从前 20 次迭代的 32% 升到后 20 次的 51%。第 9 阶段是从 31% 升到 52%。两次运行每次迭代抽到的 8 道题都相同；题这么少，正确率在很大程度上取决于抽到了哪些题。

留出得分来自 200 道从不用来训练的题。第 9 阶段从 46.5% 升到 54%，这次运行从 47.5% 变到 43.5%。在 200 道题上，两种变化都可能是噪声。要靠测试集来判定：

![GRPO 前后 GSM8K 测试题的解题率，带工具与不带工具](figures/tool-rl-test.svg)

```
out/sft-gsm8k-tools-lora       37.5% ± 2.6%
out/grpo-gsm8k-tools           38.2% ± 2.6%
difference +0.8%, 95% interval -1.7% to +3.2%: within noise
```

**GRPO 没有让得分变化。** 两个起点模型相差 1 个百分点，分别是 36.6% 和 37.5%。第 9 阶段的模型提高了 5.9 个百分点，区间为 3.2 到 8.5；这个模型提高了 0.8 个百分点。GRPO 之后，不带工具的模型领先 4.3 个百分点，区间为 1.5 到 7.2。这次运行倒是改变了模型能解出哪些题：有 133 道题由错变对，123 道由对变错。第 9 阶段是 200 道和 122 道。

**计算器并没有提前修好 GRPO 会修好的错误。** 一种猜测是，第 9 阶段的 GRPO 教会了模型更仔细地计算，而带计算器的模型不需要这个。回答并不支持这种猜测。第 9 阶段的 GRPO 让 200 道题由错变对。其中 28 道，原来的回答写错了某个算式；另外 172 道里，`tools.written_calculations` 没有找到写错的算式。所以提高主要在于选对了要算什么，这是计算器帮不上忙的。带上工具后 GRPO 为什么提高得更少，两种运行各做一次，说明不了。

**模型学会了少调用。** 每道测试题的调用次数从 3.38 降到 3.11，有调用的题目从 98.6% 降到 97.3%。训练中，回答里模型自己写的部分也变短了，从前 20 次迭代的 173 个 token 降到后 20 次的 150 个。同样的题目，第 9 阶段是从 103 个到 99 个。它自己写出来的算式和以前一样准确：2,250 个中错 47 个，之前是 2,517 个中错 49 个。它仍然依赖工具。每次调用都失败时，它解出 9.7%，少 28.5 个百分点。

## 运行

第一条命令训练 6a 的模型，已经有了就可以跳过。最后一条还需要第 9 阶段的评估结果。

```sh
uv run scripts/finetune.py --task gsm8k-tools --lora 16 --accumulate 2   # 6a：会调用的模型
uv run scripts/grpo.py --task gsm8k-tools                                # 60 次迭代，与另外两次运行同时进行，5.8 小时
uv run scripts/evaluate_tools.py --model out/grpo-gsm8k-tools
uv run scripts/evaluate_tools.py --model out/grpo-gsm8k-tools --no-execute
uv run scripts/analyze_tools.py                                          # 逐题比较
```

## 练习

1. 在奖励里为每次调用扣一点代价。模型会少调用吗？它放弃的是哪些调用？
2. 不做 6a 的微调，从公开模型出发做 GRPO，把工具写进它的提示词。在 6a 中，标记按 Qwen 分词器的写法写出时，这个模型在 5.9% 的题目上调用。单靠强化学习能教会它调用吗？
3. 不用这些记号，连工具的 token 也一起训练。模型学会预测什么？调用失败时它会怎么做？
4. 训练时让计算器在十分之一的调用上失败。模型能学会从错误中恢复吗？
5. 只有当回答中写出的每个算式也都正确时（由 `tools.written_calculations` 检查），才为最后的数正确给奖励。这会改变模型调用的内容吗？

## 实践中

- **别的工具也是这样训练的。** Search-R1 在采样回答时运行搜索引擎，ReTool 运行执行代码的程序。奖励在最后给出，工具的输出不计入损失，和这里一样。
- **先学格式，再做强化学习。** 和这里一样，ReTool 的模型从微调中学到调用的格式。然后强化学习教它什么时候该调用、拿到结果后该做什么。
- **工具要并行运行。** 一个训练步要等每个回答的每次工具调用都完成。所以工具同时在许多沙箱里运行，沙箱是机器上隔离的地方。采样和训练也常常放在不同的机器上。
- **许多轮共用一个奖励。** 奖励评判的是整段对话，模型写出的每个 token 都分得同一个奖励。最终答案要走很多步才能得到时，也可以奖励单个步骤，由程序或模型来评判。

## 参考文献

- Shao 等（2024），《[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)》。即 GRPO。
- Schick 等（2023），《[Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)》。在结果有帮助的地方，把调用留在训练文本里。
- Yao 等（2022），《[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)》。推理、调用及其结果在一个回答里交替出现。
- Qian 等（2025），《[ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958)》。用强化学习训练工具调用，以及该奖励什么。
- Jin 等（2025），《[Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516)》。在采样回答时调用搜索引擎，它的结果不计入损失。
- Feng 等（2025），《[ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536)》。先在调用上微调，再在采样回答时运行代码，和这里一样。
