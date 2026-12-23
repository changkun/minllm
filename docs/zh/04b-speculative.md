# 4b. 投机解码

代码：[`minllm/speculative.py`](../../minllm/speculative.py) · 脚本：[`scripts/bench_speculative.py`](../../scripts/bench_speculative.py) · 测试：[`tests/test_speculative.py`](../../tests/test_speculative.py) · 结果：[`runs/bench/`](../../runs/bench/)

这是[第 4 阶段](04-inference.md)的支线，不是流水线的一步。第 4 阶段把读过的 token 的键和值存进 KV 缓存，不再重算；同时生成许多段文本时，它很快。但在 GPU 上一次只生成一段文本时，缓存毫无收益。模型对一个新 token 做一次前向计算，时间花在启动许多小操作和读取权重上，几乎没有花在计算上。对五个新 token 做一次前向计算，代价也差不多。

投机解码（speculative decoding）利用的正是这一点。廉价的草稿先猜出接下来的几个 token。模型用一次前向计算把它们全部检查一遍，保留它认同的，再加上一个自己的 token。草稿常常猜对时，一次前向计算就能得到好几个 token。草稿只决定写得多快，写出来的就是模型单独运行时会写的文本。不过在 GPU 上用 16 位浮点数时，舍入仍可能改变回答，下文会测量这一点。

## 起草、检查、保留

![一轮：草稿提出 k 个 token，模型用一次前向计算读入它们，保留认同的前缀](figures/speculative-round.svg)

草稿长度为 k 时，一轮是这样的：

1. 草稿一个接一个地提出 k 个 token：d1 到 dk。
2. 模型用一次前向计算读入文本和全部 k 个草稿 token。每个 token 都看不到它后面的 token，所以模型在每个位置上给出的分布，就是它本来在那里就会给出的：文本之后一个，d1 之后一个，d1 d2 之后一个，依此类推。一共是 k + 1 个分布。
3. 模型按顺序检查草稿。在它本来也会选同一个 token 的位置，这个 token 被保留。到了第一个它本来不会选的 token，草稿剩下的部分全部丢掉，在这个位置填上模型自己的 token。如果每个草稿 token 都被保留，最后一个分布还能白白多给出一个 token。

所以一轮的代价是模型的一次前向计算加上草稿的 k 步，产出 1 到 k + 1 个 token。两个模型都为所有保留下来的 token 维护 KV 缓存。被拒绝的 token 从缓存末尾截去（`KVCache.crop`），下一轮在原处覆盖写入。

贪心解码总是取最可能的 token，所以这时“本来会选”的意思就是：它是不是最可能的 token。无论草稿是什么，输出都逐个 token 地等于模型自己贪心解码的输出。`test_greedy_speculation_writes_what_the_model_writes` 在 CPU 上用 32 位浮点数，对两种草稿和几种 k 检查了这一点。

## 采样时保持分布不变

采样要难一些，因为模型的 token 是随机抽出来的。Leviathan 等（2022）与 Chen 等（2023）找到了一条规则，让结果的分布与模型自己采样的完全相同。草稿以概率 q(d) 抽出 token d，它被保留的概率是

    min(1, p(d) / q(d))

其中 p 是模型在这个位置上的分布。模型给一个 token 的概率至少与草稿给的一样大时，这个 token 总会被保留。模型给的概率只有草稿的一半时，它有一半的机会被保留。一个 token 被拒绝时，替代它的 token 从下面的分布中抽出：

    max(0, p - q), normalized

它是模型给每个 token 的概率比草稿多出来的部分，再按比例放大，使总和为 1。一个 token 可能以两种方式出现：作为草稿 token 被保留，或者作为替代被抽出。两种方式加起来，每个 token 的概率都恰好等于它在 p 下的概率。`accept` 就是这几行。`test_sampling_keeps_the_models_distribution` 采样 40,000 轮，检查第一个 token 的分布是否与 p 相符。

## 两种草稿

**更小的模型**，分词器相同。Qwen2.5 有几种大小，共用一个词表。所以第 5 阶段的 0.5B 模型可以为 [7b](07b-judge.md) 的 1.5B 模型起草，也可以为 Qwen2.5-7B-Instruct 起草，后者同样能载入这套模型代码。草稿模型必须比模型便宜得多，因为每一轮都要用掉它的 k 次前向计算。

**根本不用模型。** 回答常常重复它的提示词：解答会抄下题目里的数和名字，修改一个文件时，大部分内容照抄原文件。提示查找（prompt lookup，Saxena，2023）取文本末尾的几个 token，最多三个，在前文中找到它们最近一次出现的地方。那里接下来的内容，就作为草稿提出。它的代价只有查找本身，文本不重复时，它什么也不提出。这样的提议相当于把全部概率放在一个 token 上的 q，同一条规则照样适用。

## 在笔记本电脑上什么时候划算

每一对模型与草稿都在本书所用的这台笔记本电脑的 GPU 上测量，用 16 位浮点数，一次生成一个回答。1.5B 模型回答十道 GSM8K 小学数学题，最多生成 256 个新 token；7B 模型回答五道。[3a](03a-distillation.md) 的故事模型续写十个故事开头，最多生成 200 个 token，由 14M 模型为 42M 模型起草。每种情况运行三次，每次都在新的进程中，取最快的一次。

![四对模型与草稿：有草稿时的每秒 token 数与模型单独运行之比，随草稿长度变化](figures/speculative-speed.svg)

**在模型的前向计算慢的地方，它划算。** Qwen2.5-7B 单独运行时每秒写 16.9 个 token，每 59 毫秒一次前向计算。由 0.5B 模型起草，k = 6 时它每秒写 38.2 个，是原来的 2.26 倍。这时起草的 token 有 69% 被保留，模型的一次前向计算产出 5.07 个 token。换成 1.5B 的草稿模型，被保留的 token 更多（76%），加速却更少（1.76 倍），因为它自己的前向计算代价更高。

1.5B 模型单独运行时每秒写 51.4 个 token。0.5B 草稿模型在 k = 4 时有 80% 的 token 被保留，却只让它快到原来的 1.18 倍。故事模型用了草稿，在每个 k 上都更慢：k = 1 时是模型单独运行速度的 0.76，k = 4 时是 0.38。

![起草四个 token 的一轮的产出与代价，都以模型单独运行时的 token 计](figures/speculative-cost.svg)

**一轮的代价必须小于它的产出。** 图中的代价这样计：同样的时间里，模型单独运行能写多少个 token。对 7B 模型，起草四个 token 的一轮，用 0.5B 草稿模型（大小为它的十五分之一）代价是 1.87，用 1.5B 草稿模型是 2.47。对 1.5B 模型，用 0.5B 草稿模型（大小为它的三分之一）是 3.53。更小的草稿模型，只有比模型便宜得多时才划算。

对故事模型，一轮的代价是 9.19。在那里，一次前向计算只要约 2 毫秒。草稿提出的每个 token、模型检查的每个 token，还都是 Python 中的一步，要等 GPU 返回结果。这些步骤的代价，超过了省下的前向计算。

**提示查找几乎没有代价。** 不用运行模型，四个 token 的一轮，对 7B 模型的代价是 1.05 个 token，对 1.5B 模型是 1.11 个。它的 token 被保留得更少，分别为 20% 和 23%；在 GSM8K 上，一次前向计算产出 1.5 和 1.6 个 token。这足以让速度分别提高到 1.44 倍和 1.47 倍，对 1.5B 模型来说，它是最快的草稿。故事不重复它们的开头。提示查找的 token 在那里有 9% 被保留，一次前向计算产出 1.17 个 token，速度是模型单独运行时的 0.81。

**采样时被保留的更少，对 1.5B 模型明显如此。** 温度为 1、k = 4 时，1.5B 模型保留 0.5B 草稿模型 70% 的 token，贪心解码时是 80%。7B 模型保留 73%，贪心解码时是 74%；它采样的速度仍然是没有草稿时的 2.08 倍。

## 带草稿的回答为什么会不同

贪心解码时，带草稿的回答应当逐个 token 地等于模型自己的回答。在 GPU 上用 16 位浮点数时，并非全都如此。随情况不同，7B 模型的 5 个回答中有 0 到 2 个相同，1.5B 模型的 10 个中有 1 到 6 个，故事模型的 10 个中有 5 到 9 个。

无论草稿是什么，回答与模型自己的分开的位置都几乎相同。k = 4 时，7B 模型的五个回答，用 0.5B 草稿模型时在第 19、145、146、83 和 34 个 token 处分开，用 1.5B 草稿模型时也在同样的位置。用提示查找时，是第 24、145、146、83 和 34 个。所以原因在检查这一步。对几个 token 做一次前向计算时，16 位的数相加的顺序，可能与对一个 token 计算时不同，结果的最后几位也就不同。如果有两个 token 的概率几乎相等，这可能改变选择，从那里起，回答就各走各的路了。

在同一块 GPU 上用 32 位浮点数时，每个回答都与模型自己的相同。对 1.5B 模型，k = 4 时用任一种草稿，10 个回答全都相同。对故事模型，重新运行了五种情况，草稿长度为 1、4 和 8，每种的 10 个回答也全都相同。在 CPU 上用 16 位浮点数时，故事模型的回答也都与它自己的相同。[9c](09c-reasoning.md) 在批上得到同样的结果。只有运算相同，贪心解码的回答才会相同；而在 GPU 上，运算怎样进行，取决于有多少个 token 一起计算。

## 运行

故事模型就是 [3a](03a-distillation.md) 的那两个：`out/wide` 是它的教师模型，[2a](02a-moe.md) 也训练了这个模型；`out/base` 是第 3 阶段的模型。0.5B 模型是第 5 阶段的。前两条命令下载 [7b](07b-judge.md) 的 1.5B 模型和 7B 模型。

```sh
uv run python -c "from minllm import pretrained; pretrained.download('data/qwen2.5-1.5b-instruct', 'Qwen/Qwen2.5-1.5B-Instruct')"   # 3 GB
uv run python -c "from minllm import pretrained; pretrained.download('data/qwen2.5-7b-instruct', 'Qwen/Qwen2.5-7B-Instruct', shards=True)"   # 15 GB
uv run scripts/bench_speculative.py --target out/wide --draft out/base --max-new-tokens 200   # 3a 的故事模型
uv run scripts/bench_speculative.py --target data/qwen2.5-1.5b-instruct --draft qwen          # 1.5B 模型，由 0.5B 模型起草
MINLLM_MEMORY_FRACTION=0.7 uv run scripts/bench_speculative.py --target data/qwen2.5-7b-instruct --draft qwen --n 5 --ks 2,4,6
MINLLM_MEMORY_FRACTION=0.7 uv run scripts/bench_speculative.py --target data/qwen2.5-7b-instruct --draft data/qwen2.5-1.5b-instruct --n 5 --ks 2,4,6 \
    --out runs/bench/speculative-qwen2.5-7b-instruct-draft-1.5b-mps.json
uv run scripts/bench_speculative.py --target out/wide --draft out/base --max-new-tokens 200 --ks 1,4,8 --dtype float32 --repeats 1 \
    --out runs/bench/speculative-wide-mps-float32.json                                     # 同样的回答，用 32 位浮点数
MINLLM_DEVICE=cpu uv run scripts/bench_speculative.py --target out/wide --draft out/base --max-new-tokens 200 --ks 1,4,8 --dtype bfloat16 --repeats 1 \
    --out runs/bench/speculative-wide-cpu-bfloat16.json                                    # 以及在 CPU 上
uv run scripts/bench_speculative.py --target data/qwen2.5-1.5b-instruct --draft qwen --ks 4 --dtype float32 --repeats 1 \
    --out runs/bench/speculative-qwen2.5-1.5b-instruct-mps-float32.json
uv run scripts/analyze_speculative.py                                                     # 速度、一轮的代价，以及回答的比较
```

`MINLLM_MEMORY_FRACTION=0.7` 提高 GPU 可以使用的内存比例，7B 模型需要这么多。

7B 模型分为四个文件。如果用 32 位浮点数存放，它要占 30 GB，所以它从不以这种形式存放。载入程序先在不分配内存的情况下构建模型，再把公开的权重直接交给它。

## 练习

1. 测量温度为 0、0.7 和 1 时有多少草稿 token 被保留。为什么采样时保留得更少？
2. 让草稿长度自适应。某一轮的 token 全部被保留后，把它加长；某一轮的第一个 token 就被拒绝后，把它缩短。
3. 文本不重复时，提示查找什么也不提出。在它找得到匹配的地方用它，其余地方用 0.5B 草稿模型。
4. 成批地做投机解码：几个序列，每个序列保留的 token 数各不相同。这对填充有什么影响？对速度呢？
5. 在模型自己对 GSM8K 的回答上，从模型蒸馏出草稿模型（做法同 [3a](03a-distillation.md)）。保留下来的 token 占的比例会上升吗？

## 实践中

- **服务器都内置了它。** vLLM、SGLang、TensorRT-LLM 和 llama.cpp 都能做投机解码，草稿可以来自草稿模型、提示查找，或专门为此训练的额外输出层。
- **草稿建在模型内部。** Medusa（Cai 等，2024）增加几个输出层，每个预测更靠后的一个 token。EAGLE（Li 等，2024）增加一个小层，根据模型自己最后的隐藏状态起草，模型算得分用的就是这些数。这样不必载入第二个模型，草稿也能利用模型已经算出的东西。
- **批很大时，它的帮助变小。** 服务器把许多请求放进一个批，GPU 就一直忙于计算。这时多检查几个 token 要多花时间，草稿模型的前向计算也不再几乎免费。投机解码在批小的地方最有用：在笔记本电脑上，以及在请求很少的服务器上。
- **输出就是模型的输出。** 这条规则保持模型的分布不变，所以不需要重新衡量回答的质量。在 GPU 上用 16 位浮点数时，草稿对回答的影响和换一个批一样：差别出在最后几位上，以及两个 token 的概率几乎相等的地方。

## 参考文献

- Leviathan、Kalman 与 Matias（2022），《[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)》。以概率 min(1, p/q) 保留草稿 token、被拒绝时从剩下的概率中重新采样的规则，使输出的分布与模型自己的相同。
- Chen 等（2023），《[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)》。同一条规则，在同一时期被找到；在 70B 模型上用 4B 的草稿模型测量。
- Stern、Shazeer 与 Uszkoreit（2018），《[Blockwise Parallel Decoding for Deep Autoregressive Models](https://arxiv.org/abs/1811.03115)》。猜出几个 token，再用一次前向计算检查它们，用于贪心解码。
- Saxena（2023），《[Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding)》。草稿取自文本本身。
- Cai 等（2024），《[Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)》。用额外的输出头作草稿。
- Li 等（2024），《[EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)》。读取模型最后隐藏状态的草稿。
