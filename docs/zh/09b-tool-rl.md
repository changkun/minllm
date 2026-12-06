# 9b. 带工具的强化学习

代码：[`minllm/tools.py`](../../minllm/tools.py)（`rollout`）、[`minllm/rl.py`](../../minllm/rl.py) · 脚本：[`scripts/grpo.py`](../../scripts/grpo.py)（`--task gsm8k-tools`） · 测试：[`tests/test_tools.py`](../../tests/test_tools.py)、[`tests/test_rl.py`](../../tests/test_rl.py) · 结果：[`runs/rlvr/`](../../runs/rlvr/)

这是[第 9 阶段](09-rlvr.md)的支线，不是流水线的一步。[6a](06a-tool-calling.md) 在 GSM8K 的解答上微调了 0.5B 模型，解答里的每次计算都换成了对计算器的一次调用。模型把调用的格式完全学会了，每道题调用 3.4 次，没有一次格式错误，解出的题却不比以前多：它错在打算算什么，而计算器会如实地照着算出来。微调让它看到调用该放在哪里，却没有告诉它一次调用有没有帮助。

第 9 阶段的 GRPO 能告诉模型这一点，办法是在最终答案正确时给奖励。这里在采样回答的同时执行调用，于是奖励评判的是整段对话：模型写了什么，向工具问了什么，拿到结果后又做了什么。如今的模型就是这样训练使用工具的。

## 一个回答分成几轮

采样得到的一个回答，不再是模型连续写出的一段文本。它是模型写到一次调用为止的一轮、工具带着结果的一轮、模型的下一轮，如此往复，直到模型不再调用、直接作答：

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

`tools.rollout` 一次采样一批这样的对话。每一遍为每段尚未结束的对话生成下一轮，对其中含有调用的对话执行调用，把结果写回去，再接着处理这些对话。它与 6a 用于评估的 `tools.run` 有两点不同：

- **采样得到的 id 原样保留。** `run` 把每一轮作为文本写进对话，到下一遍再把整段对话重新编码。重新编码的文本，不一定还原出采样时的 id：模型写成两个 token 的一个空格和一个词，重新编码后可能成为一个 token。策略梯度是模型所做之事的对数概率的梯度，所以必须在这些 id 上计算。`rollout` 把采样得到的 id 直接接在后面，只对工具的那一轮做编码。
- **每个 id 都带一个记号，说明它是不是模型写的。** 工具的结果和包在外面的对话格式由模型读取，但从不拿来训练：它们不是模型选的，在它们上面算梯度，会教模型去预测计算器的输出。`rl.batch` 取这些记号，把其余的目标设为 -100，第 6 阶段对提示词也是这样做的。

`test_rollout_keeps_the_sampled_ids` 对照 `tools.encode` 写出的对话检查这两点：id 相同，带模型记号的正是微调会学习的那些 token。

## 从 6a 的模型出发做 GRPO

这次运行就是第 9 阶段的那次运行，只是从 6a 的模型出发，而不是从第 6 阶段的模型出发：60 次迭代，每次 8 道训练题，每道题采样 8 个回答，用 LoRA 适配器，不加 KL 惩罚，最后的数正确时奖励为 1。每次 rollout 中都运行计算器。一次迭代用时的中位数是 3.6 分钟，第 9 阶段是 20 秒；但这次运行与另外两次运行共用 GPU，这个差距有多少来自执行工具的那几遍，有多少来自另外两次运行，它说明不了。

![60 次迭代中留出题上的解题率、采样回答的正确率和每个回答的调用次数，并与第 9 阶段的运行比较](figures/tool-rl-curves.svg)

**训练奖励的曲线就是第 9 阶段的那条。** 两次运行用同一个随机种子，每次迭代抽到的 8 道题相同，采样回答的正确率在两次运行中上升得一样：这次运行从前 20 次迭代的 32% 升到后 20 次的 51%，第 9 阶段从 31% 升到 52%。每次迭代 8 道题，这个正确率说明的更多是抽到了哪些题，而不是模型。200 道留出题把两次运行区分开来：第 9 阶段从 46.5% 升到 54%，这次运行从 47.5% 变到 43.5%。在 200 道题上，两种变化都可能是噪声。要靠测试集来判定：

![GRPO 前后 GSM8K 测试题的解题率，带工具与不带工具](figures/tool-rl-test.svg)

```
out/sft-gsm8k-tools-lora       37.5% ± 2.6%
out/grpo-gsm8k-tools           38.2% ± 2.6%
difference +0.8%, 95% interval -1.7% to +3.2%: within noise
```

**GRPO 没有让得分变化。** 两个起点模型相差 1 个百分点，分别是 36.6% 和 37.5%；同样的配方让第 9 阶段的模型提高 5.9 个百分点，区间为 3.2 到 8.5，让这个模型提高 0.8 个百分点。GRPO 之后，不带工具的模型领先 4.3 个百分点，区间为 1.5 到 7.2。这次运行倒是改变了模型能解出哪些题：有 133 道题由错变对，123 道由对变错；第 9 阶段是 200 道和 122 道。

**原因并不是计算器已经把第 9 阶段做的事做完了。** 一种猜测是，第 9 阶段的 GRPO 教会了模型更仔细地计算，而带计算器的模型不需要这个。回答表明并非如此。在第 9 阶段的 GRPO 由错变对的 200 道题中，有 28 道此前写错了某个算式，另外 172 道里，`tools.written_calculations` 没有找到写错的算式。它的提高主要在于算什么，也就是 6a 发现计算器修不好的那类错误。带上工具后，GRPO 修好的这类错误为什么更少，两种运行各做一次，说明不了。

**模型学到的是少调用。** 每道测试题的调用次数从 3.38 降到 3.11，有调用的题目从 98.6% 降到 97.3%。训练中，一个回答里模型自己写的部分，从前 20 次迭代的 173 个 token 降到后 20 次的 150 个；第 9 阶段对同样题目的回答则从 103 个变到 99 个。它仍然自己写出来的那些算式，和以前一样准确：2,250 个中错 47 个，之前是 2,517 个中错 49 个。它对工具的依赖也和以前一样：每次调用都失败时，它解出 9.7%，少 28.5 个百分点。

## 运行

```sh
uv run scripts/finetune.py --task gsm8k-tools --lora 16 --accumulate 2   # 6a：会调用的模型
uv run scripts/grpo.py --task gsm8k-tools                                # 60 次迭代，与另外两次运行同时进行，5.8 小时
uv run scripts/evaluate_tools.py --model out/grpo-gsm8k-tools
uv run scripts/evaluate_tools.py --model out/grpo-gsm8k-tools --no-execute
uv run scripts/analyze_tools.py                                          # 逐题比较
```

## 练习

1. 在奖励里为每次调用扣一点代价。模型会少调用吗？它放弃的是哪些调用？
2. 不做 6a 的微调，从公开模型出发做 GRPO，把工具写进它的提示词：说明里的标记按 Qwen 分词器的写法写出时，它在 5.9% 的题目上调用。单靠强化学习能教会它调用吗？
3. 不用这些记号，连工具的 token 也一起训练。模型学会预测什么？调用失败时它会怎么做？
4. 训练时让计算器在十分之一的调用上失败。模型能学会从错误中恢复吗？
5. 只有当回答中写出的每个算式也都正确时（由 `tools.written_calculations` 检查），才为最后的数正确给奖励。这会改变模型调用的内容吗？

## 实践中

- **智能体就是这样训练的。** 在 rollout 中运行搜索引擎、代码解释器、浏览器和命令行，奖励在最后给出，这些工具的输出用掩码排除在损失之外，和这里一样（Search-R1、ReTool）。执行工具的循环就是环境。
- **先学格式，再做强化学习。** 模型从微调中学到调用的格式，如 6a 所做；再从在此之上的强化学习中学到什么时候该调用、拿到结果后该做什么（ReTool）。
- **大规模的环境。** 一个训练步要等每次 rollout 的每次工具调用都完成，所以工具在许多沙箱里并行运行，采样和训练也常常放在不同的机器上。
- **许多轮共用一个奖励。** 奖励评判的是整段对话，每一轮的每个 token 都分得同一个奖励。在离最终答案很远的地方，会用针对单步的奖励，由验证器或模型给出。

## 参考文献

- Shao 等（2024），《[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)》。即 GRPO。
- Schick 等（2023），《[Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)》。在结果有帮助的地方，把调用留在训练文本里。
- Yao 等（2022），《[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)》。推理、调用及其结果在一个回答里交替出现。
- Qian 等（2025），《[ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958)》。用强化学习训练工具调用，以及该奖励什么。
- Jin 等（2025），《[Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516)》。在 rollout 中调用搜索引擎，它的结果用掩码排除在损失之外。
- Feng 等（2025），《[ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536)》。先在调用上微调，再在 rollout 中运行代码解释器，和这里一样。
