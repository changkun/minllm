# 4a. 结构化输出

代码：[`minllm/constrain.py`](../../minllm/constrain.py)、[`minllm/automaton.py`](../../minllm/automaton.py)、[`minllm/schema.py`](../../minllm/schema.py)、[`minllm/inference.py`](../../minllm/inference.py) · 脚本：[`scripts/evaluate_structured.py`](../../scripts/evaluate_structured.py)、[`scripts/bench_constrain.py`](../../scripts/bench_constrain.py) · 测试：[`tests/test_constrain.py`](../../tests/test_constrain.py)、[`tests/test_automaton.py`](../../tests/test_automaton.py)、[`tests/test_schema.py`](../../tests/test_schema.py) · 结果：[`runs/structured/`](../../runs/structured/)

这是[第 4 阶段](04-inference.md)的支线，不是流水线的一步。第 4 阶段从模型的整个预测中选出每个 token。读取回答的程序往往需要的不只是一段概率高的文本，而是一段格式固定的文本，比如带有指定键的 JSON 对象，而且每次都要如此。在提示词里提出要求，只是请求。这篇笔记把它变成保证，办法是对第 4 阶段的循环只做一处改动：选 token 之前，排除所有会让文本脱离格式的 token。

它能让 [6a](06a-tool-calling.md) 的工具调用（tool calling）遵守各自的 schema；所有提供“结构化输出”（structured output）的开发者接口，底层做的也是这件事。

## 只在提示词中要求是不够的

让第 5 阶段的 0.5B 模型用 JSON 对象给出 GSM8K 测试题的答案：

```
Answer with a JSON object and nothing else, in this form:
{"reasoning": "<your work>", "answer": <number>}
```

在它的 1,319 个回答中，23.7% 是 JSON，18.4% 带有这两个键，值分别是字符串和数值。其余的回答大多没有尝试按格式写：它们以 `"To determine how much Janet makes..."` 开头，像模型被训练的那样用普通文字解数学题，其中一些答对了。把回答当作 JSON 读取的程序，从这些回答里什么也得不到。只从确实符合格式的回答中读取答案，解出的题占 7.5%；而同一个模型在可以随意书写、最后以 `#### <number>` 结尾时，能解出 46.8%（第 7 阶段）。

## 思路

每一步，模型都给每个 token 一个得分，第 4 阶段从中选出一个。要让回答保持在格式之内，只需在每一步知道接下来可以出现哪些 token，并在选择之前把其他所有 token 的得分设为负无穷。模型仍然按它自己的得分，在剩下的 token 中选择。

为此，`inference.stream` 多了一个参数 `allow`。每一步之前，都用上一步选出的 token 调用它，它为批中的每一行返回哪些 token 是允许的。它不允许的 token，概率为零。生成的其余部分都保持原样。

剩下的事，是快速回答这个问题。格式可能是“带一个字符串 `reasoning` 和一个数值 `answer` 的 JSON 对象”，而词表有 151,665 个 token，其中许多都有好几个字符长。

## 把格式写成自动机

这样一种格式的所有文本构成正则语言（regular language）：一个正则表达式就能描述它们全部。`schema.regex` 为 JSON schema 写出这个表达式。对上面的格式，采用对话模板（chat template）写 JSON 时的排版，即每个冒号和逗号后面加一个空格：

```
\{"reasoning": "(CHARACTER)*", "answer": -?(0|[1-9][0-9]*)(\.[0-9]+)?\}
```

其中 CHARACTER 是除引号和反斜杠以外的任意可打印字符、合法 UTF-8 中占多个字节的字符，或者 `\n` 这样的转义序列。

正则表达式可以编译成确定性自动机（deterministic automaton）。这种自动机（Rabin 与 Scott，1959）是一张表，每个状态一行，每个字节一列，表中写着读入某个字节会到达哪个状态，或者无处可去。`automaton.Automaton` 按教科书上的办法构建它。它先构建可以同时处于几个状态的自动机，表达式的每个部分对应这个自动机的一小部分（Thompson，1968）；再构建另一个自动机，它的每个状态都是前一个自动机的一组状态。对上面的格式，这张表有 68 行。

这张表能在常数时间内回答两个问题。到目前为止的文本，还能不能成为符合格式的文本？只要依次读入它的字节时每个字节都有去处，就能。它是否已经完整？如果它停在接受状态（accepting state）上，就是完整的。

## 从字节到 token

模型写的不是字节。它的 token 是文本片段，在 Qwen 的词表里，一个片段可以长达 128 个字节：`{"` 是一个 token，` reasoning` 也是。从自动机的某个状态出发，如果某个 token 的所有字节都能依次读入，这个 token 就是允许的，它通向读完最后一个字节后的状态。

`constrain.Index` 对每个状态把这件事算一次，整个词表同时算：全部 151,936 个 token 一起按这张表转移，每次读入一个字节。得到的结果是，对每个状态，每个 token 通向哪个状态。于是在生成时，某个状态下由允许的 token 构成的掩码只需查表得到，它只做一次，保存在 GPU 上。这是 Outlines 的方法（Willard 与 Louf，2023）。

有两处细节决定这个保证能否成立。

**控制 token 从来不是文本。** `<|im_end|>` 结束一轮对话。只有在文本已经完整的地方才允许它出现，所以回答不能停在格式中间，而必须停在格式的末尾。

**回答可能用完 token。** 到目前为止都符合格式、却被长度上限截断的回答，并不符合格式。所以索引还为每个状态算出到达格式末尾最少需要多少个 token；`constrain.Constraint` 只在选了某个 token 之后剩下的 token 仍然够用时，才允许这个 token。接近上限时，回答会被引向离它最近的结尾。按字节来算就会出错：上面那种格式最短的文本长 30 个字节，共 11 个 token。

`tests/test_constrain.py` 让从未训练过、几乎随机选 token 的模型在约束下作答，并检查每个回答都是符合 schema 的 JSON：无论温度多少都是如此，即使 token 上限只够格式最少所需的数目也是如此。

## 约束对答案的影响

加上约束后，每个回答都符合格式：100%，而只在提示词中要求时是 18.4%。回答对不对是另一回事，格式对它的影响比约束更大。下面是四种格式，每种都在提示词中要求一次，再强制遵守一次：

![四种格式下符合格式的回答与答对的比例：在提示词中要求，与强制遵守格式](figures/structured-forms.svg)

| 回答的格式 | 在提示词中要求：符合格式 | 在提示词中要求：答对 | 强制遵守格式：答对 |
|---|---|---|---|
| JSON 对象：先推理，后答案 | 18.4% | 7.5% | 29.5% |
| JSON 对象：只有答案 | 97.6% | 7.6% | 7.6% |
| JSON 对象：先答案，后推理 | 66.3% | 4.7% | 7.5% |
| 自由文本，然后在最后一行用 JSON 给出答案 | 50.6% | 26.5% | 34.6% |
| 自由文本，然后是 `#### <number>`（第 7 阶段） | | 46.8% | |

答对比例的区间向两侧各延伸 1.1 到 2.7 个百分点。

**只写答案就是猜。** `{"answer": 18}` 没有留下解题的余地，无论是在提示词中要求还是强制遵守，模型都解出 7.6%。这就是它不做任何推算时能答对的比例。

**先写答案也是猜。** 答案在推理之前时，推理在答案写好之后才出现，改变不了答案。强制按这个顺序写时，模型解出 7.5%，和完全不推理一样。schema 中键的顺序就是模型书写的顺序；要求先写答案的 schema，要的就是一个猜测。

**在字符串里推理会受限制。** 强制遵守第一种格式时，模型在 JSON 字符串里推理，解出 29.5%，是只在提示词中要求时的四倍，因为现在每个回答都算数。但字符串里不能换行，只能写转义 `\n`，模型的推理也写得很短：中位数为 108 个 token，而可以自由书写时约为它的两倍。

**先写自由文本、再填格式，结果最接近**：34.6%，仍比第 7 阶段少 12 个百分点。这里约束有它自己的代价。回答只能在它那行 JSON 之后立即停下，而模型常常想在别处停下。只在提示词中要求这种格式时，它有一半的回答以别的方式结束：把答案放在 `\boxed{}` 里（它被训练成这样给出答案），在 JSON 之后再加一句收尾的话，或者把 JSON 写在同一行的 `"The answer is:"` 后面。不允许停下，它就接着写，开始重复自己，一直写到 512 个 token 的上限；到了那里，约束迫使它匆忙写出一行 JSON。1,319 个回答中有 489 个是这样，而只在提示词中要求格式时是 88 个。这 489 个回答中，答对的占 4.9%；其余的回答中，答对的占 52.0%。

约束保证的是格式，对内容毫无保证。它只能在模型本来就会写的东西里取舍；模型自己不会选的格式，会把它推向它写不好的文本。行之有效的格式留出推理的空间，把推理放在答案之前，并在模型自己结束的地方结束。

## 代价

代价有两项：构建索引，每种格式一次；以及每一步做出判定。

构建索引时，对每个状态都让 151,936 个 token 按表走一遍。对先推理后答案的格式（68 个状态），这要 1.1 秒；对只有答案的格式（20 个状态），要 0.1 秒。服务器会保留它见过的 schema 的索引。

每一步的判定，是每行查一次表，再把预先做好的掩码堆叠起来。`scripts/bench_constrain.py` 测量了这一部分：64 个提示词，每个 256 步，分别加上和不加几乎允许所有 token 的约束，使模型在两种情况下做同样的工作；每种情况运行 3 次，每次都在新的进程中，取最快的一次：

```
free:         8.3s for 256 steps of 64, 1,967 tokens per second
constrained:  8.5s for 256 steps of 64, 1,917 tokens per second
```

约束让速度慢了 3%：每一步都要在 Python 中查出每一行的状态，并取出对应的掩码。掩码每个状态只做一次，保存在 GPU 上，所以没有哪一步需要构建掩码。

## 运行

```sh
uv run scripts/download_qwen.py                                         # 第 5 阶段的模型，如果还没有下载
uv run scripts/evaluate_structured.py --form thinking                   # 在提示词中要求
uv run scripts/evaluate_structured.py --form thinking --constrain       # 强制遵守格式
uv run scripts/evaluate_structured.py --form answer --constrain         # {"answer": <number>}，没有别的
uv run scripts/evaluate_structured.py --form answer-first --constrain   # 先答案，后推理
uv run scripts/evaluate_structured.py --form reason-then-answer --constrain   # 先写自由文本，再用 JSON 给出答案
```

每种格式，无论加不加 `--constrain`，都在 GSM8K 的 1,319 道测试题上运行，结果写到 `runs/structured/<form>-<asked|constrained>.json`。

## 练习

1. 修改表达式，让最后一种格式在任何只含这个 JSON 对象的一行之后都能停下，而不只是在最末尾。还有多少个回答会写到上限？得分是多少？
2. 把格式的说明除了放进用户的提示词，也放进系统提示词（system prompt）。要求得更强烈，能提高符合格式的回答所占的比例吗？
3. 允许推理字符串里直接出现换行，而不只是写成转义 `\n`。回答会变长吗？得分会变高吗？
4. 在答案之前加一个键 `"steps": [...]`，它是一个字符串数组。分步推理比在一个字符串里推理效果更好吗？
5. 强制遵守第一种格式，以温度 1 采样，而不用贪心解码。现在答对的比例是多少？五个样本给出相同答案的情况有多常见？
6. 给 `constrain.Index` 计时，所用的 schema 带有一个含一百个名字的 `enum`。它的自动机有多少个状态？要用多长时间？

## 实践中

- **每个开发者接口都有它。** 托管模型的开发者接口里的“JSON mode”和“structured outputs”，以及 vLLM、SGLang 和 llama.cpp 里的 `response_format` 和约束解码（guided decoding），做的都是这件事：把 schema 或文法（grammar）编译成自动机，再在每一步变成掩码。做这件事的库有 Outlines、XGrammar，以及 llama.cpp 的 GBNF 文法。
- **文法能表达的更多。** 对象可以任意深度嵌套的 JSON 不是正则语言，需要带递归的文法，也就是下推自动机。XGrammar 的工作，是让它和正则的情形一样快：大多数 token 不用查看栈就能判定。
- **掩码在模型运行时计算。** 服务系统在 GPU 计算 logit 的同时，在 CPU 上构建下一步的掩码，这样约束就没有可测出的代价。
- **token 边界很微妙。** 约束只能排除 token，剩下的 token 可能在模型本来不会切开的地方把文本切开：模型本来会写成一个 token 的词，只能拆成几个片段来写。模型于是看到它在训练中很少见过的文本，表现变差。Beurer-Kellner 等测量了这种影响，并加以纠正。
- **格式是提示词的一部分。** 哪个键在前、有没有推理的空间、模型能不能在它想结束的地方结束，这些都比保证本身更重要。常见的做法就是这里的最后一种格式：先自由推理，再填格式；或者调用模型两次。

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
