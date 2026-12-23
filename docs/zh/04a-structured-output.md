# 4a. 结构化输出

代码：[`minllm/constrain.py`](../../minllm/constrain.py)、[`minllm/automaton.py`](../../minllm/automaton.py)、[`minllm/schema.py`](../../minllm/schema.py)、[`minllm/inference.py`](../../minllm/inference.py) · 脚本：[`scripts/evaluate_structured.py`](../../scripts/evaluate_structured.py)、[`scripts/bench_constrain.py`](../../scripts/bench_constrain.py) · 测试：[`tests/test_constrain.py`](../../tests/test_constrain.py)、[`tests/test_automaton.py`](../../tests/test_automaton.py)、[`tests/test_schema.py`](../../tests/test_schema.py) · 结果：[`runs/structured/`](../../runs/structured/)

这是[第 4 阶段](04-inference.md)的支线，不是流水线的一步。第 4 阶段从模型的整个预测中选出每个 token。读取回答的程序，需要的往往是格式固定的文本，比如每次都带有同样两个键的 JSON 对象。提示词只能提出要求，模型可能不照做。这篇笔记让格式一定成立，办法是对第 4 阶段的循环只做一处改动：选 token 之前，排除所有会让文本脱离格式的 token。

它能让 [6a](06a-tool-calling.md) 的工具调用（tool calling）遵守各自的格式。许多托管模型也提供同样的功能，名字叫“结构化输出”（structured output）。

## 只在提示词中要求是不够的

GSM8K 是一组小学数学应用题。把它的测试题交给第 5 阶段的 0.5B 模型，要求它用 JSON 对象给出每道题的答案：

```
Answer with a JSON object and nothing else, in this form:
{"reasoning": "<your work>", "answer": <number>}
```

在它的 1,319 个回答中，23.7% 是 JSON，18.4% 带有这两个键，值分别是字符串和数值。其余的回答大多没有尝试按格式写。它们以 `"To determine how much Janet makes..."` 开头，用普通文字解题，因为模型就是被训练成这样解数学题的。其中一些答对了，但把回答当作 JSON 读取的程序，从这些回答里什么也得不到。只算符合格式的回答，解出的题占 7.5%。同一个模型如果可以随意书写，最后以 `#### <number>` 结尾，能解出 46.8%（第 7 阶段）。

## 思路

每一步，模型都给每个 token 一个得分，第 4 阶段从中选出一个。要让回答保持在格式之内，循环必须在每一步知道接下来可以出现哪些 token。选择之前，它把其他所有 token 的得分设为负无穷。模型仍然按它自己的得分，在剩下的 token 中选择。

为此，第 4 阶段的生成循环 `inference.stream` 多了一个参数 `allow`。每一步之前，都用上一步选出的 token 调用它，它返回批中每一行允许哪些 token。其他 token 的概率都为零。生成的其余部分都保持原样。

剩下的事，是快速找出允许的 token。格式可能是“带一个字符串 `reasoning` 和一个数值 `answer` 的 JSON 对象”。词表有 151,665 个 token，其中许多都有好几个字符长。

## 把格式写成自动机

JSON schema 是对一个对象的描述：它有哪些键，每个键的值是什么类型。`schema.regex` 把它变成一个正则表达式，符合格式的文本都能匹配，其他文本都不能。对上面的格式，它写出下面的表达式。每个冒号和逗号后面有一个空格，对话模板（chat template）写 JSON 时也是这样：

```
\{"reasoning": "(CHARACTER)*", "answer": -?(0|[1-9][0-9]*)(\.[0-9]+)?\}
```

CHARACTER 是除引号和反斜杠以外的任意可打印字符，包括合法 UTF-8 中占多个字节的字符，也可以是 `\n` 这样的转义序列。

正则表达式可以变成确定性自动机（deterministic automaton，Rabin 与 Scott，1959）。它像一台机器，逐个字节地读文本，任何时候都处于有限个状态中的一个。它就是一张表，每个状态一行，每个字节一列。表中写着读入某个字节会到达哪个状态，或者在这里不允许这个字节。`automaton.Automaton` 按教科书上的办法，分两步构建这张表。第一步的自动机可以同时处于几个状态，表达式的每个部分对应它的一小块（Thompson，1968）。第二步的自动机，每个状态代表前一个自动机的一组状态。对上面的格式，这张表有 68 行。

这张表能回答两个问题，每个字节只需查一次。到目前为止的文本，还能不能成为符合格式的文本？只要其中每个字节都是允许的，就能。它是否已经完整？如果最后一个字节到达的状态标记为终点，也就是接受状态（accepting state），它就是完整的。

## 从字节到 token

模型写的不是一个个字节。它的 token 是文本片段，在 Qwen 的词表里，一个片段可以长达 128 个字节：`{"` 是一个 token，` reasoning` 也是。在某个状态下，如果一个 token 的所有字节都能依次读入，这个 token 就是允许的。它通向读完最后一个字节后的状态。

`constrain.Index` 对每个状态把这件事算一次，整个词表同时算：所有 token 一起按这张表转移，每次读入一个字节。（参加的有 151,936 个，模型给出多少个得分就有多少个。最后 271 个不代表任何文本，从不允许。）得到的结果是，对每个状态，每个 token 通向哪个状态。生成时，某个状态允许哪些 token，查表就知道。这样的掩码每个只做一次，保存在 GPU 上。这是 Outlines 的方法（Willard 与 Louf，2023）。

有两处细节做对了，格式才一定成立。

**控制 token 从来不是文本。** `<|im_end|>` 结束一轮对话。只有在文本已经完整的地方才允许它出现。所以回答不能停在格式中间，而必须停在格式的末尾。

**回答可能用完 token。** 写到一半就被长度上限截断的回答，不符合格式。所以索引还为每个状态算出，到达格式末尾最少需要多少个 token。只有选了某个 token 之后，剩下的 token 仍然够用，`constrain.Constraint` 才允许它。接近上限时，回答会被引向离它最近的结尾。这里必须数 token，因为字节数说明不了问题：上面那种格式最短的文本长 30 个字节，却只有 11 个 token。

`tests/test_constrain.py` 让一个从未训练过的模型在约束下作答，它选 token 几乎是随机的。测试检查每个回答都是符合 schema 的 JSON，无论温度多少，哪怕 token 上限只有格式最少所需的那么多。

## 约束对答案的影响

加上约束后，每个回答都符合格式：100%，而只在提示词中要求时是 18.4%。回答对不对，更多取决于格式，而不是约束。下面是四种格式，每种都在提示词中要求一次，再强制遵守一次：

![四种格式下符合格式的回答与答对的比例：在提示词中要求，与强制遵守格式](figures/structured-forms.svg)

每一行是一种格式。前两列的回答只在提示词中被要求按格式写，最后一列的回答被强制遵守格式：

| 回答的格式 | 在提示词中要求：符合格式 | 在提示词中要求：答对 | 强制遵守格式：答对 |
|---|---|---|---|
| JSON 对象：先推理，后答案 | 18.4% | 7.5% | 29.5% |
| JSON 对象：只有答案 | 97.6% | 7.6% | 7.6% |
| JSON 对象：先答案，后推理 | 66.3% | 4.7% | 7.5% |
| 自由文本，然后在最后一行用 JSON 给出答案 | 50.6% | 26.5% | 34.6% |
| 自由文本，然后是 `#### <number>`（第 7 阶段） | | 46.8% | |

题目只有这么多，所以答对的比例有误差：95% 区间向两侧各延伸 1.1 到 2.7 个百分点。

**只写答案就是猜。** `{"answer": 18}` 没有留下解题的余地。无论是在提示词中要求还是强制遵守，模型都解出 7.6%。这就是它不做任何推算时能答对的比例。

**先写答案也是猜。** 答案在推理之前时，推理在答案写好之后才出现，改变不了答案。强制按这个顺序写时，模型解出 7.5%，和完全不推理一样。模型按 schema 中键的顺序书写，所以把答案放在最前面的 schema，要的就是一个猜测。

**在字符串里推理会受限制。** 强制遵守第一种格式时，模型在 JSON 字符串里推理，解出 29.5%。这是只在提示词中要求时的四倍，因为现在每个回答都算数。但字符串里不能换行，只能写转义 `\n`，模型的推理也变短了：中位数为 108 个 token，而可以自由书写时约为它的两倍。

**先写自由文本、再填格式，结果最接近**：34.6%，仍比第 7 阶段少 12 个百分点。这里约束有它自己的代价。回答只能在它那行 JSON 之后立即停下，而模型常常想在别处停下。只在提示词中要求这种格式时，它有一半的回答以别的方式结束。有的把答案放在 `\boxed{}` 里，因为它被训练成这样给出答案。有的在 JSON 之后再加一句收尾的话，有的把 JSON 写在同一行的 `"The answer is:"` 后面。

不允许在那里停下，模型就接着写，开始重复自己，一直写到 512 个 token 的上限。快到上限时，约束让它立刻用一行 JSON 收尾。1,319 个回答中有 489 个是这样，而只在提示词中要求格式时是 88 个。这 489 个回答中，答对的占 4.9%。其余的回答中，答对的占 52.0%。

约束让格式一定成立，对内容不作任何保证。模型自己不会选的格式，会把它推向它写不好的文本。好用的格式留出推理的空间，把推理放在答案之前，并在模型自己会结束的地方结束。

## 代价

代价有两项：构建索引，每种格式一次；以及每一步找出允许的 token。

对先推理后答案的格式（68 个状态），构建索引要 1.1 秒。对只有答案的格式（20 个状态），要 0.1 秒。服务器会保留它见过的 schema 的索引。

`scripts/bench_constrain.py` 测量每一步的代价。它为 64 个提示词各写 256 个 token，一次加约束，一次不加。这个约束几乎允许所有 token，所以两种情况下模型做的工作相同。每种情况在新的进程中运行三次，取最快的一次：

```
free: 8.3s for 256 steps of 64, 1967 tokens per second
constrained: 8.5s for 256 steps of 64, 1917 tokens per second
slower by 3%; wrote runs/bench/constrain-mps.json
```

约束让速度慢了 3%。每一步，Python 都要查出每一行的状态，取出对应的掩码，再把这些掩码堆叠起来。每个状态的掩码只做一次，之后重复使用。

## 运行

```sh
uv run scripts/download_qwen.py                                         # 第 5 阶段的模型，如果还没有下载
uv run scripts/evaluate_structured.py --form thinking                   # 在提示词中要求
uv run scripts/evaluate_structured.py --form thinking --constrain       # 强制遵守格式
uv run scripts/evaluate_structured.py --form answer --constrain         # {"answer": <number>}，没有别的
uv run scripts/evaluate_structured.py --form answer-first --constrain   # 先答案，后推理
uv run scripts/evaluate_structured.py --form reason-then-answer --constrain   # 先写自由文本，再用 JSON 给出答案
uv run scripts/bench_constrain.py                                       # 约束的代价
```

每种格式，无论加不加 `--constrain`，都在 GSM8K 的 1,319 道测试题上运行，结果写到 `runs/structured/<form>-<asked|constrained>.json`。最后一条命令测量每一步的代价。

## 练习

1. 最后一种格式现在只能在最末尾停下。修改表达式，让它在任何只含这个 JSON 对象的一行之后都能停下。还有多少个回答会写到上限？得分是多少？
2. 把格式的说明除了放进用户的提示词，也放进系统提示词（system prompt）。要求得更强烈，能提高符合格式的回答所占的比例吗？
3. 除了转义 `\n`，也允许推理字符串里直接出现换行。回答会变长吗？得分会变高吗？
4. 在答案之前加一个键 `"steps": [...]`，它是一个字符串数组。分步推理比在一个字符串里推理效果更好吗？
5. 强制遵守第一种格式，以温度 1 采样。上面的运行总是取最可能的 token。现在答对的比例是多少？五个样本给出相同答案的情况有多常见？
6. 给 `constrain.Index` 计时，所用的 schema 带有一个含一百个名字的 `enum`。它的自动机有多少个状态？要用多长时间？

## 实践中

- **哪里有这个功能。** 托管模型把它叫作“JSON mode”或“structured outputs”，服务器 vLLM、SGLang 和 llama.cpp 把它叫作 `response_format` 或 guided decoding。其中开源的几个，做法和这篇笔记一样。先把 schema 或文法（grammar，一组说明文本怎样拼成的规则）变成自动机，再由自动机为每一步给出掩码。做这件事的库有 Outlines 和 XGrammar，llama.cpp 则有自己的文法格式 GBNF。
- **文法能表达的更多。** JSON 的对象里可以再套对象，层数不限，这样的文本无法用正则表达式描述。它需要规则可以引用自身的文法，还需要带栈的自动机，用栈记住哪些括号还没有关上。XGrammar 让它几乎和简单的情形一样快，因为大多数 token 不用查看栈就能判定。
- **掩码在模型运行时计算。** 服务系统可以在 GPU 计算得分的同时，在 CPU 上构建下一步的掩码。这样约束几乎不增加时间。
- **token 边界有影响。** 约束只能排除 token，剩下的 token 可能在模型本来不会切开的地方把文本切开。模型本来会写成一个 token 的词，这时只能拆成几个片段来写。它于是看到训练中很少见过的文本，表现变差。Beurer-Kellner 等测量了这种影响，并加以纠正。
- **选对格式，比强制格式更重要。** 哪个键在前、有没有推理的空间、模型能不能在它想结束的地方结束，上面表格中的差别就来自这几点。常见的做法是这里的最后一种格式：先自由推理，再填格式。另一种做法是调用模型两次，一次推理，一次填格式。

## 参考文献

- Thompson（1968），《[Programming Techniques: Regular expression search algorithm](https://doi.org/10.1145/363347.363387)》。把正则表达式编译成可以同时处于几个状态的自动机。
- Rabin 与 Scott（1959），《[Finite Automata and Their Decision Problems](https://doi.org/10.1147/rd.32.0114)》。把这样的自动机变成确定性自动机，它的状态是原自动机状态的集合。
- Willard 与 Louf（2023），《[Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)》。Outlines：用词表中的 token 为正则表达式的自动机建立索引，作为每一步的掩码。
- Geng 等（2023），《[Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning](https://arxiv.org/abs/2305.13971)》。用文法施加约束，文法能表达的超出了正则语言；用于输出有结构的任务。
- Beurer-Kellner、Fischer 与 Vechev（2024），《[Guiding LLMs The Right Way: Fast, Non-Invasive Constrained Generation](https://arxiv.org/abs/2403.06988)》。在 token 边界与格式不一致的地方，约束对模型的分布有什么影响。
- Dong 等（2024），《[XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100)》。快到足以用于服务的文法约束解码，vLLM 和 SGLang 都在用它。
- Tam 等（2024），《[Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models](https://arxiv.org/abs/2408.02442)》。推理在强制遵守格式时会变差；格式为推理留出空间时，变差得少一些。
- Gerganov 等，《[GBNF grammars in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)》。在广泛使用的本地运行环境中，用文法做约束解码。
- Bray（2017），《[RFC 8259: The JavaScript Object Notation (JSON) Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259)》。什么是 JSON 文本；`schema.py` 把它写成一个表达式。
- Yergeau（2003），《[RFC 3629: UTF-8, a transformation format of ISO 10646](https://www.rfc-editor.org/rfc/rfc3629)》。UTF-8 中格式正确的字节序列；字符串的表达式只允许这些序列，不允许其他的。
