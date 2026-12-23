# 6a. 工具调用

代码：[`minllm/tools.py`](../../minllm/tools.py) · 脚本：[`scripts/finetune.py`](../../scripts/finetune.py)、[`scripts/evaluate_tools.py`](../../scripts/evaluate_tools.py)、[`scripts/analyze_tools.py`](../../scripts/analyze_tools.py) · 测试：[`tests/test_tools.py`](../../tests/test_tools.py) · 结果：[`runs/eval/`](../../runs/eval/)、[`runs/sft-gsm8k-tools-lora/`](../../runs/sft-gsm8k-tools-lora/)

这是[第 6 阶段](06-finetuning.md)的支线，不是流水线的一步。0.5B 模型算 48/2，和写其他文本一样，靠的是预测下一个 token，有时写出的数是错的。这里教它把计算交给计算器。到最后，它几乎每道题都调用计算器，而解出的题与不用计算器时差不多一样多。

调用工具的模型，写的仍然只是文本。一次调用，就是按它训练时见过的格式写出的一段文本。运行模型的程序读到调用，执行工具，再把结果写回对话，模型从那里接着往下写。要用好工具，模型需要这样的训练数据：调用和结果出现在它们有用的地方。所以工具调用就是微调，只是所用的对话有一种特定的样子。

这篇笔记用到第 6 阶段的微调和 LoRA，以及第 7 阶段的评估。[4a](04a-structured-output.md) 的约束解码只允许模型写出符合规定格式的 token。用它可以让每次调用都遵守工具的 schema，也就是对参数的描述，练习 3 会试一试。

## 调用就是文本

Qwen2.5 被训练成用一种固定的格式调用工具。这种格式写在它的对话模板里，对话模板是随模型公开的，规定怎样把一串消息变成文本。工具列在系统那一轮里，每个工具是一个函数，写明名字、说明，以及参数的 JSON schema：

```
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "calculate", "description": "Evaluate an arithmetic expression and return its value.", "parameters": {...}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
```

一次调用是 `<tool_call>` 与 `</tool_call>` 之间的一个 JSON 对象。在公开模型的词表里，这两个标记各自是单独的一个 token，`<|im_end|>` 也是这样。模型写出调用，就结束自己这一轮。运行模型的程序读取调用，执行函数，再把结果写进下一轮：以用户的角色，放在 `<tool_response>` 与 `</tool_response>` 之间。然后模型写它的下一轮。

`tools.system_prompt` 照模板一字不差地写出工具列表，有一个测试比较两者。函数 `tools.encode` 把对话转成 token，但只在助手的轮次中把这两个标记当作控制 token。在其他任何一方的文本里，它们仍是普通字符，理由与第 5 阶段对 `<|im_end|>` 所说的相同。Qwen 自己的分词器则不管标记出现在哪里，都把它们写成单个 token，系统那一轮的工具说明里也是如此。选项 `system_markers=True` 也这样写那一轮。普通的系统提示词占 16 个 token。列出这个工具后占 190 个，标记写成单个 token 时占 181 个。

## GSM8K 自带计算器

微调需要含有调用的对话，而 GSM8K 的解答几乎就是现成的。它的作者（Cobbe 等，2021）为计算器标注了每个解答中的每一次计算：

```
Natalia sold 48/2 = <<48/2=24>>24 clips in May.
Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.
#### 72
```

他们还在模型写解答时运行计算器：模型每写出 `<<48/2=`，计算器就接着写上 `24>>`。第 6 阶段去掉这些标注，在剩下的文本上训练。`tools.gsm8k_conversations` 则把每个标注变成一次调用。标注之前的文本属于助手，算式放进对 `calculate` 的调用。计算器的结果传回来，解答在下一轮接着写。

```
<|im_start|>assistant
Natalia sold 48/2 =
<tool_call>
{"name": "calculate", "arguments": {"expression": "48/2"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
24
</tool_response><|im_end|>
<|im_start|>assistant
24 clips in May.
Natalia sold 48+24 =
<tool_call>
{"name": "calculate", "arguments": {"expression": "48+24"}}
</tool_call><|im_end|>
...
```

7,473 个训练解答变成了含有 23,716 次调用的对话，平均每道题三次。计算器是 `tools.calculate`。它用 Python 的解析器读取数字、运算符和括号，此外什么也不求值。在 23,716 个标注过的算式上运行，它对每一个都给出标注的结果，精度与解答所写的一致。

训练沿用第 6 阶段的 LoRA 配方：秩 16，900 步，每步 8 道题，学习率相同，题目也相同。`finetune.py` 的任务 `gsm8k-tools` 保留的题目，与任务 `gsm8k` 保留的完全一样。所以两个模型只有一处不同：算术是模型自己写的，还是工具返回的。和第 6 阶段一样，只学习助手的轮次，其中的调用也要学。工具的结果是上下文，模型读它，但不学着写它。

## 循环

`tools.run` 分几轮回答一批题目。每一轮都用第 4 阶段的批量生成，为每段尚未结束的对话写出模型的下一段话。如果其中含有调用，调用的结果就以用户的身份传回来，对话也继续下去。不含调用的就是答案。如果一次调用不是带有名字和参数的 JSON 对象，它就是格式错误的调用。它得到的结果是一条错误信息，模型可以再试一次。

答案按第 7 阶段的办法打分，只看助手在调用之外写的内容：取 `####` 之后的数，没有的话就取最后一个数。

## 工具的价值

第一道测试题是 `"Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?"` 微调后的模型这样回答：

```
<|im_start|>assistant
First find the total number of eggs the ducks lay per day: 16 eggs/day * 3 eggs/day =
<tool_call>
{"name": "calculate", "arguments": {"expression": "16*3"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
48
</tool_response><|im_end|>
<|im_start|>assistant
48 eggs
Then find the total number of eggs she eats for breakfast: 3 eggs/day * 7 days =
<tool_call>
{"name": "calculate", "arguments": {"expression": "3*7"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
21
</tool_response><|im_end|>
<|im_start|>assistant
21 eggs
Then subtract the number of eggs she eats from the number of eggs she lays to find the number of eggs she sells: 48 eggs - 21 eggs =
<tool_call>
{"name": "calculate", "arguments": {"expression": "48-21"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
27
</tool_response><|im_end|>
<|im_start|>assistant
27 eggs
Then multiply the number of eggs she sells by the price per egg to find her earnings: 27 eggs * $2/egg = $
<tool_call>
{"name": "calculate", "arguments": {"expression": "27*2"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
54
</tool_response><|im_end|>
<|im_start|>assistant
54
#### 54<|im_end|>
```

每一步都是一次调用，每个结果都被读入并接着用了下去。答案却仍然是错的：每天卖出的是 16 - 3 - 4 = 9 个蛋，收入 $18。模型列错了算式，而这是计算器看不出来的。

![用和不用计算器时解出的 GSM8K 题](figures/tools-results.svg)

表中每行是一个模型在 1,319 道测试题上的结果。第一个数是它解出的比例，带 95% 区间，表示仅凭偶然，得分可能偏离多少。第二个数是它至少调用过一次计算器的题目所占的比例。

| 模型 | 解出的 GSM8K 题 | 有调用的题目 |
|---|---|---|
| 公开的 0.5B 模型（第 7 阶段） | 46.8% ± 2.7% | |
| 同上，告知有这个工具 | 41.5% ± 2.7% | 5.9% |
| 告知工具，标记逐字写出 | 40.2% ± 2.6% | 0.5% |
| 在解答上微调，LoRA（第 6 阶段） | 36.6% ± 2.6% | |
| 在带调用的解答上微调，LoRA | 37.5% ± 2.6% | 98.6% |
| 同上，每次调用都失败 | 10.4% ± 1.6% | 98.6% |

**公开模型很少使用工具。** 按它自己的对话模板和分词器的写法告诉它有计算器时，它在 5.9% 的题目上调用计算器。一共是 260 次调用，其中 16 次格式错误。其余的题，它照旧自己算。工具的说明照样让它付出了代价：它解出的题比不告诉它有工具时少 5.3 个百分点（95% 区间为 2.7 到 8.1）。说明里的标记怎样写，会改变它调用的频率。标记逐字写出时，它在 0.5% 的题目上调用，解出 40.2%，少 1.3 个百分点。这个差别在噪声之内（95% 区间为 -1.0 到 +3.6）。无论哪种写法，模型都会调用工具，却很少去调用。

**微调后的模型几乎每次都调用。** 它在 98.6% 的题目上调用计算器，每道题 3.4 次。4,464 次调用中没有一次格式错误，说明调用的格式它完全学会了。结果传回之后，在 4,464 次中有 4,429 次，模型的下一轮以这个结果开头。它读取工具给出的结果。

**解出的题和以前差不多一样多。** 第 6 阶段的模型在同样的题目上训练，算术都由它自己写出。与它相比，差别是 +0.8 个百分点，95% 区间为 -1.4 到 +3.3：在噪声之内。原因是，模型的错大多不在算术上。`scripts/count_calculations.py` 用计算器检查第 6 阶段的模型写出的每一个算式，例如 `"48-8+40 = 72"`。3,169 个算式中有 159 个是错的，分布在 1,319 个回答中的 132 个里。它答错的 836 个回答中，有 710 个没有任何算错的算式。它的错误答案大多来自列错了算式，而计算器会如实地把列错的算式算出来。在上面的对话里，模型把每天下的蛋数乘以早餐吃掉的蛋数，计算器把这个乘法算对了。

**调用失败，它也就失败。** 每次调用得到的都是一条错误信息时，同一个模型解出 10.4%。它仍然调用，每道题 4.1 次，得到错误后就自己写一个数。它这样写出的 2,441 个算式中，有 1,063 个是错的。在它的训练里，结果都来自工具，它从来不必自己计算。第 6 阶段的模型则必须自己算，它的算式中错的占 5.0%。所以这个模型依赖它的工具。工具不在时它退回到什么，取决于训练数据，练习 1 会试一试。

## 运行

```sh
uv run scripts/finetune.py --task gsm8k-tools --lora 16 --accumulate 2   # 86 分钟
uv run scripts/evaluate_tools.py --model out/sft-gsm8k-tools-lora        # 执行调用
uv run scripts/evaluate_tools.py --model out/sft-gsm8k-tools-lora --no-execute   # 每次调用都失败
uv run scripts/evaluate_tools.py --model qwen --max-new-tokens 512 --system-markers   # 公开模型，告知有这个工具
uv run scripts/evaluate_tools.py --model qwen --max-new-tokens 512       # 同上，说明里的标记逐字写出
uv run scripts/analyze_tools.py                                          # 逐题比较
```

## 练习

1. 在混合数据上训练：一半解答带调用，另一半像第 6 阶段那样把算术写出来。调用失败时，模型会退回到自己算吗？
2. 只把超过两位数的计算写成调用来训练。模型会学到什么时候值得调用吗？
3. 用 [4a](04a-structured-output.md) 约束每次调用：让 `<tool_call>` 与 `</tool_call>` 之间的 JSON 遵守工具的 schema。微调后的模型没有一次调用格式错误，而公开模型的 260 次调用中有 16 次格式错误。遵守 schema 之后，公开模型能解出更多的题吗？
4. 给模型第二个工具 `percent(part, whole)`，并改写训练数据，在标注计算百分比的地方改用它。模型会在两个工具之间做选择吗？
5. 在微调后的模型上运行第 9 阶段的 GRPO，在它为学习而写回答时执行其中的调用。强化学习能修好计算器修不好的问题吗？支线 [9b](09b-tool-rl.md) 做了这件事。

## 实践中

- **格式属于模型。** 每个模型系列都按自己的方式列出工具、写出调用，并在这种方式上训练，例如 Qwen 的 `<tool_call>` 标签。服务软件在这种格式与开发者接口的 `tools`、`tool_calls` 之间转换。如果给模型看的是另一个系列的格式，它可能调用得很差。
- **调用要从大量例子里学。** 对话模型的训练数据里有使用各种工具的对话，有的收集而来，有的生成而来。在这些对话里，调用出现在有用的地方，在没用的地方就不出现。Toolformer（Schick 等，2023）只在调用的结果让后面的文本更可能出现时，才把这次调用留在训练文本里。
- **调用常常由约束解码限制在 schema 之内**，就像 [4a](04a-structured-output.md) 那样，这样调用总能被解析。参数的含义仍然由模型决定。
- **循环就是应用程序。** 运行模型的程序执行调用。它还决定允许哪些工具，限制调用的次数，并把错误交还给模型。智能体（agent）框架就是这个循环，只是工具更多、对话更长。ReAct（Yao 等，2022）让推理、调用和结果交替出现，这里的对话也是如此。
- **带工具的强化学习**在执行了调用的完整对话上训练，按最终答案给予奖励。这样可以教模型什么时候该调用、拿到结果后该做什么。第 9 阶段的 GRPO 就是一种这样的方法，[9b](09b-tool-rl.md) 从这篇笔记的模型出发运行它。
- **代价。** 工具的说明出现在每个提示词里：在这里，它让系统提示词从 16 个 token 变成 190 个。含有调用的对话，训练起来也更久。同样是 900 步，这里用了 86 分钟，第 6 阶段用了 10 分钟，而且这里每个批要分成两部分，才能放进内存。

## 参考文献

- Cobbe 等（2021），《[Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)》。GSM8K：它的解答为计算器标注了每一次计算；论文还在采样时用计算器执行了这些计算。
- Schick 等（2023），《[Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)》。模型学会在什么地方插入对计算器和其他工具的调用，学习所用的文本只保留了有帮助的调用。
- Yao 等（2022），《[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)》。推理与行动及其观察结果交替出现，这就是智能体循环的形状。
- Qin 等（2023），《[ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](https://arxiv.org/abs/2307.16789)》。大规模生成的使用工具的训练数据，覆盖数千个真实的接口。
- Patil 等（2023），《[Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334)》。经过微调、能写出对许多接口的正确调用的模型，以及调用出错的频率。
- Qwen Team（2024），[Qwen2.5-0.5B-Instruct 的对话模板](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json)。模型训练时所用的工具列表、调用和结果的格式。
