# 2a. 混合专家

代码：[`minllm/model.py`](../../minllm/model.py)（`MoE`）、[`minllm/export.py`](../../minllm/export.py) · 脚本：[`scripts/train.py`](../../scripts/train.py)、[`scripts/bench_moe.py`](../../scripts/bench_moe.py)、[`scripts/analyze_moe.py`](../../scripts/analyze_moe.py) · 测试：[`tests/test_moe.py`](../../tests/test_moe.py) · 日志：[`runs/moe/`](../../runs/moe/)

第 2 阶段的模型是稠密（dense）的：每个权重都参与每个 token 的计算。许多最大的公开模型用的是另一种构造。Mixtral、DeepSeek-V3、Qwen3 中的大模型和 gpt-oss 都是混合专家（MoE）模型：它们拥有的参数比处理任何一个 token 时用到的多得多。

这是[第 2 阶段](02-model.md)的支线，不是流水线的一步。它替换块中的某个部分。为了看清这对训练、速度和导出有什么影响，它用到第 3 阶段的训练循环、第 4 阶段的采样器和第 10 阶段的导出，所以最好在读完那几篇之后再读。它只用从零训练的模型：公开的、经过预训练（pretraining）的混合专家模型，例如约有 70 亿参数的 OLMoE，太大了，没法在本书所用的这台笔记本电脑上训练。

## 思路

模型三分之二的参数在 MLP 中，稠密模型对每个 token 都要把它们全部运行一遍。混合专家在原来只有一个 MLP 的位置上放几个 MLP，也就是专家，再加上一个路由器（router），由它为每个 token 决定运行其中哪几个。

![一个 token 经过路由器和八个专家中的两个](figures/moe-block.svg)

块的参数随专家的数量增长，每个 token 的计算量却只随运行的专家数增长。这就是全部的取舍：模型可以知道得更多，却不必让每个 token 都为全部参数付出代价。

`n_experts` 大于零时，`model.py` 中的 `MoE` 取代 `MLP`。路由只有四行：

```python
probs = F.softmax(self.router(x), dim=-1)        # 每个专家一个概率
top, chosen = probs.topk(self.n_active)          # 这个 token 概率最高的几个专家
weights = top / top.sum(-1, keepdim=True)        # 它们的权重之和为 1
y = sum(weights[e] * experts[e](x) for e in chosen)
```

路由器是个线性层，把 token 的向量映射成每个专家的得分，在这里每个块的路由器共有 3,072 个数。它没有属于自己的监督信号，和其余部分一样从同一个损失中学习，途径是它给所选专家的权重。

这里比较三个模型：

| | 稠密 | 混合专家 | 稠密，宽 |
|---|---|---|---|
| 每个块中的 MLP | 宽度 1,024 | 8 个宽度为 512 的专家，激活 2 个 | 宽度 4,096 |
| 参数 | 14.2M | 42.5M | 42.5M |
| 一个 token 用到的参数 | 14.2M | 14.2M | 42.5M |

混合专家模型按第 3 阶段稠密模型处理每个 token 的成本来构造：两个宽度减半的专家。它的参数是稠密模型的三倍。公开的混合专家模型把这两个数都写在名字里，例如 Qwen3-235B-A22B：2350 亿参数，其中 220 亿激活。

宽模型是另一个参照，原因从代码中就能看出来。让每个专家都处理每个 token，再把每个结果乘以它的权重，混合专家就恰好是宽度为 4,096 的 MLP，只是它的隐藏单元分成八组：对每个 token，路由器关掉其中六组，并缩放另外两组。宽模型就是同一个 MLP，只是什么都不关。所以这个比较要回答两个问题：与稠密模型相比，多出来的参数带来了什么；与宽模型相比，关掉其中四分之三要付出什么代价。

## 把 token 分给专家

对单个 token 来说，“只运行被选中的专家”说起来很简单。但一个训练步有 16,384 个 token，每个 token 有自己的一对专家，组织这些工作有三种方式。

**每个专家处理全部 token。** 让八个专家处理所有 token，再乘以权重，而权重大多为零。这种方式精确、简单，却丢掉了本可以省下的计算：它的计算量就是宽模型的计算量。

**专家只处理分给自己的 token。** 对每个专家，收集路由给它的 token，让它处理这些 token，再把结果加回原来的位置。这种方式精确，计算量就是小模型的计算量。但一个专家分到多少 token，现在随批而变，所以循环中没有哪个张量的形状是事先知道的。

**每个专家处理固定数量的 token。** 给每个专家留出的位置，等于它平均应得的那份工作乘以一个因子，这个因子就是**容量因子**（capacity）。路由给某个专家的 token 多于它的位置时，它丢弃其中给它权重最小的那些；位置有富余的专家，用权重为零的 token 填满。形状又固定了。代价是有一部分路由过去的工作没有做。

`MoE.forward` 是一个循环，加一个设置：

```python
for i, expert in enumerate(self.experts):
    if self.capacity is None:
        rows = weights[:, i].nonzero().squeeze(-1)    # 恰好是路由给专家 i 的那些 token
        w = weights[rows, i]
    else:
        w, rows = weights[:, i].topk(room)            # 固定数量：给它权重最大的那些 token
    out = out.index_add(0, rows, w[:, None] * expert(x[rows]))
```

容量因子为 `n_experts / n_active`（这里是 4）时，每个专家都有容纳全部 token 的位置，这就是第一种方式。`test_forward_matches_the_formula` 把这个循环与对全部专家的直接求和相比较，`test_capacity_drops_the_overflow` 检查满了的专家丢弃哪些 token。

![稠密模型和混合专家模型在训练步和生成中的每秒 token 数](figures/moe-speed.svg)

| 64 × 256 个 token 的训练步 | 参数 | 每秒 token 数 |
|---|---|---|
| 稠密 | 14.2M | 121k |
| 稠密，宽 | 42.5M | 64k |
| 混合专家，专家只处理分给自己的 token | 42.5M | 28k |
| 混合专家，每个专家处理全部 token | 42.5M | 49k |
| 混合专家，容量因子 1.5 | 42.5M | 76k |
| 混合专家，容量因子 1 | 42.5M | 85k |

和第 3 阶段一样，所有模型都经过编译，并用 bfloat16 运行。`scripts/bench_moe.py` 把每种情况测三次，每次在单独的进程中，取最快的一次。测量期间这台笔记本电脑还在做别的事，同一种情况的单次测量结果相差 10% 到 20%。

**计算量最少的方式最慢。** 第 3 阶段发现，在这块 GPU 上，编译模型能让训练步快得多，因为编译把许多小操作融合成少数几个大操作。形状取决于数据时，这一点就落空了。每当有操作要找出某个专家分到的 token，编译器都只能在那里把训练步切开，因为它无法预知会有多少个 token，而它不会跨过切口做任何融合。剩下的是许多小片段，逐个运行它们的开销就成了训练步的主体。

**形状固定时，混合专家模型的训练速度是每秒 76k 个 token。** 这比参数相同的宽模型快，比每个 token 计算量相同的稠密模型慢了三分之一以上。即使容量因子为 1，专家做的工作量与稠密模型恰好相同，速度也少了 30%。路由有它自己的代价：给 16,384 个 token 打分、排序、收集再写回，都是稠密模型没有的操作。

混合专家省下了计算，却增加了分派工作。能不能省下时间，取决于这两者哪个更大。

容量因子有两个代价。第一个是被丢弃的工作：只要负载均匀，在下面的运行中，它占路由器要求完成的工作的 0.4%。第二个不那么明显。设了容量因子，token 之间就要争抢位置，于是模型为一个 token 算出的结果，取决于同一批中的其他 token，包括在它之后的 token。在训练中，这只是一点噪声。在生成中，这会是错的，还会破坏第 4 阶段的缓存，因为缓存依赖于一个 token 的结果永远不变。`test_causal_unless_tokens_compete_for_room` 展示了这种泄漏。所以 `train.py` 只在训练步中使用容量因子。评估时给每个 token 都留出位置，生成时让专家只处理分给自己的 token：两者都是精确的。

最早的大型混合专家模型 GShard 和 Switch Transformer，是在要求形状固定的框架中、用容量因子训练的。transformers 中 Mixtral 的参考实现，则让专家只处理分给自己的 token。

## 训练：负载均衡损失

下一个 token 预测的损失里，没有任何东西要求路由器用上所有专家，而且还存在相反方向的倾向。分到更多 token 的专家得到更多训练，变得更有用，于是分到更多 token。极端情况下，几个专家做了全部工作，其余专家只是存着、从不使用的参数。

通常的对策是在损失中加上第二项。对一个块和一个批，记 `share` 为每个专家分到的路由工作的比例，`probs` 为路由器给出的概率。Switch Transformer 的负载均衡损失（load-balancing loss）是

```python
balance = n_experts * (share * probs.mean(0)).sum()
```

每个专家分到的比例相同时，它等于 1；落在本来就忙的专家上的概率越多，它就越大。`share` 是计数，不带梯度。梯度经由 `probs` 传播，压低忙碌专家的概率。`test_balance_loss` 在手工构造的路由器上检查这两个值，`test_balance_loss_spreads_the_tokens` 沿梯度走二十步，观察偏向一边的路由器怎样变得均匀。

`train.py` 以 0.01 的权重加上这一项，日志里只记录交叉熵（cross-entropy），使混合专家模型的损失能和稠密模型的损失直接比较：

```python
_, loss = model(x, y)
objective = loss + 0.01 * model.balance_loss()
objective.backward()
```

下面两次运行只有这个权重不同：

```sh
uv run scripts/train.py --n-experts 8 --mlp-dim 512 --out out/moe
uv run scripts/train.py --n-experts 8 --mlp-dim 512 --balance 0 --out out/moe-no-balance
```

![训练过程中每个专家承担本块工作的比例，带与不带负载均衡损失](figures/moe-balance.svg)

带负载均衡损失时，在第 500 步之后记录的每一批中，64 个专家各自承担本块工作的 5% 到 24%。

不带它时，路由器在最初几百步内就选定了偏爱的专家，之后再也不改。到第 350 步，有 20 个专家承担的工作不到 1%，到训练结束时有 24 个。块 3 把每个 token 都送给同样的两个专家：它变成了稠密 MLP，旁边放着六个用不上的副本。只有第一个块自行保持分散。

| | 验证损失 | 承担不到 1% 的专家 | 被丢弃的路由工作 |
|---|---|---|---|
| 混合专家，带负载均衡损失 | 1.423 | 64 个中 0 个 | 0.4% |
| 混合专家，不带 | 1.453 | 64 个中 24 个 | 31% |
| 稠密，作参照 | 1.465 | | |

路由坍缩的混合专家模型，失去了多出来的参数带来的大部分收益。它还浪费了容量因子留出的位置：两个被要求承担全部工作的专家，各自只有一份半的位置，所以每个训练步都有 31% 的路由工作被丢弃。

负载均衡损失并不让模型在任何方面变得更好。它防止的是训练动态中的一种失败，而这篇笔记的其他结果都依赖于它。

## 比较

```sh
uv run scripts/train.py --mlp-dim 4096 --out out/wide                # 稠密的宽模型；混合专家模型就是上面的 out/moe
```

两者都训练第 3 阶段参考运行的 6,000 步，数据、批大小和学习率（learning rate）都相同。

![三个模型在同样步数中的验证损失，以及同样时间之后的验证损失](figures/moe-loss.svg)

| 6,000 步 | 参数 | 验证损失 | 分钟 | 每秒 token 数 |
|---|---|---|---|---|
| 稠密，第 3 阶段的运行 | 14.2M | 1.465 | 19.9 | 84k |
| 混合专家 | 42.5M，其中 14.2M 激活 | 1.423 | 30.5 | 57k |
| 稠密，宽 | 42.5M | 1.387 | 38.2 | 45k |

这些速度是整个训练循环的速度，比上面基准测试（benchmark）中单独的训练步慢，第 3 阶段也是如此。

**按步数比，多出来的参数有帮助，尽管一个 token 只用到其中三分之一。** 每次评估时，混合专家模型都领先于稠密模型，最终低 0.042。它每个 token 的计算量与稠密模型相同，多出来的是存放所学内容的地方。

**关掉专家是有代价的。** 宽模型的参数与混合专家模型相同，而且每个 token 都用到全部参数，最终又低了 0.036。宽模型相对稠密模型的收益，混合专家模型拿到了 54%。

**它多花的时间，也是宽模型多花时间的 58%。** 在这台笔记本电脑上，混合专家模型并不能绕开规模与速度之间的取舍。它是两个稠密模型之间的一个点，靠近连接这两点的直线。

**给同样的时间，最小的模型胜出。** 上表给每个模型同样的步数，不限时间。要给它们同样的时间，就让混合专家模型和宽模型再各训练一次，步数取稠密模型的 20 分钟内能走完的那么多，学习率调度也各自按这些步数安排：

```sh
uv run scripts/train.py --n-experts 8 --mlp-dim 512 --steps 3900 --out out/moe-20min
uv run scripts/train.py --mlp-dim 4096 --steps 3100 --out out/wide-20min
```

| 20 分钟 | 步数 | 分钟 | 验证损失 |
|---|---|---|---|
| 稠密，第 3 阶段的运行 | 6,000 | 19.9 | 1.465 |
| 混合专家 | 3,900 | 19.5 | 1.491 |
| 稠密，宽 | 3,100 | 20.3 | 1.496 |

第一张表的顺序倒了过来。时间用完时，三个模型都还在进步，所以多走几步比多一些参数更有价值，走了最多步的模型领先。混合专家模型和宽模型最终持平。第 3 阶段说过，速度就是模型质量；这里是从另一面看同一句话。

第二组运行是必要的。如果在长运行的第 20 分钟处读取损失，会得到 1.51 和 1.55，因为那时它们正处在按更多步数规划的学习率调度的中途。在给定预算下比较，需要专门按这个预算规划的运行。

混合专家模型写出的故事和稠密模型的差不多（`uv run scripts/sample.py --ckpt out/moe/ckpt.pt`）：

> Once upon a time, there was a little girl named Mia. She loved to bake with
> her mom. Every day, they would make a big, scary cake. Mia liked all the
> yummy things she made.
>
> One day, Mia and her mom decided to bake a big, yummy cake. They mixed all
> the ingredients together. They went to the kitchen and started to bake. The
> smell of the cake made Mia feel happy. […]

损失相差 0.04，读这些故事的人是察觉不到的。

## 生成

生成本该是混合专家最占优势的场合。每生成一个新 token，它只运行两个小专家，而宽模型运行的 MLP 是这两个专家加起来的四倍大。前面那张图下方的两部分，显示了实际发生的情况：

| 每秒 token 数，生成 200 个新 token | 生成一个序列 | 同时生成 64 个序列 |
|---|---|---|
| 稠密 | 487 | 15,400 |
| 稠密，宽 | 381 | 12,000 |
| 混合专家，专家只处理分给自己的 token | 65 | 2,900 |
| 混合专家，每个专家处理全部 token | 136 | 5,300 |

单独生成一个序列时，混合专家模型每秒写出 65 个 token，是参数相同的宽模型的六分之一。第 4 阶段找到了原因：处理单个 token 时，这块 GPU 的时间花在启动操作上，而不是花在操作内部的计算上。混合专家模型每个块的操作要多得多：一个遍历八个专家的循环，每个专家都要找出自己的 token、把它们收集起来、运行自己的三个矩阵，再把结果写回去。让八个专家都处理每个 token，比只运行被选中的两个快一倍，因为这样省掉了查找和收集，而计算本来就不是开销所在。

**省下的计算随模型增大而增长，分派工作却不会。** `bench_moe.py --scale` 把三个模型都加宽。生成一个序列时的结果如下：

| 宽度 | 稠密，宽 | 参数相同的混合专家 | 混合专家相对稠密 |
|---|---|---|---|
| ×1 | 42M：每秒 381 个 token | 65 | 17% |
| ×2 | 165M：205 | 61 | 30% |
| ×4 | 651M：78 | 54 | 68% |

混合专家模型有 651M 参数时，速度几乎和 42M 参数时一样快。它的时间花在分派工作上，而分派工作与专家有多宽无关。稠密模型的时间则已经花在计算上，宽度每翻一倍，它的速度大约降一半或更多。差距从六倍缩小到 1.5 倍。

公开的混合专家模型最多比这里最大的模型大一千倍，而且可以在核函数（kernel）上运行，这些核函数用一次分组操作完成分派工作。在那里，计算就是一切，只做其中一小部分计算，是别的办法都给不了的节省。

所以，这篇笔记的结果都出自同一个原因。在笔记本电脑上、42M 参数的规模下，混合专家模型每步学到的比计算量相同的稠密模型多，每分钟学到的却更少，生成也比与它总参数相同的稠密模型慢。它省下计算，增加分派工作，而在这个规模上，计算很便宜。

## 路由器做了什么

`scripts/analyze_moe.py` 让留出故事中的 102,400 个 token 通过训练好的混合专家模型，记录每个 token 被路由到哪里。

![每个块中每个专家承担的工作比例，以及 token 的首选专家能被猜中的频率](figures/moe-routing.svg)

在模型没见过的文本上，所有块中最忙的专家承担 22% 的工作，最闲的承担 8%。均匀分配时，每个专家应为 12.5%。

右图问的是，路由器依据什么来选。把权重较大的那个专家称为 token 的**首选专家**。

**第一个块是一张查找表。** 只知道是哪个 token，就能在 91% 的情况下说中它的首选专家。（规则是取每个 token 最常见的首选专家，在一半文本上拟合，在另一半上评分。）块 1 的路由器看到的几乎只有 token 的嵌入，它把词表切成了八份。从这八份里读不出什么含义：一个专家分到的是 *want*、*in*、*happy*、*park*、*she* 和 *bird*。

**后面的块看 token 在句子里起什么作用。** 在块 8 中，只看 token 本身，能在 55% 的情况下说中首选专家，其余取决于上下文。这些分组变得可以解读了。下面是块 8 的每个专家最稳定地分到的 token，只计出现至少 100 次的 token：

| 专家 | token |
|---|---|
| 1 | *named*、`"`、*were*、`,`、*very*、*was* |
| 2 | *thought*、*put*、*saw*、*loved*、*wanted*、*took*、*learned* |
| 3 | *an*、*had*、*have*、*is*、*did*、*be*、*are* |
| 4 | `?"`、*smiled*、`,"`、`!"`、`."`、*ran*、*looked* |
| 5 | 换行前的 `."` 和 `.`、`<\|endoftext\|>`、*upon*、*One*、*I* |
| 6 | *will*、*time*、*said*、*then*、*day*、*can* |
| 7 | *there*、*little*、*boy*、*girl*、*small*、*big* |
| 8 | *their*、*my*、*your*、*his*、*Once*、*new*、*her* |

专家 8 分到的是物主代词，专家 3 是助动词，专家 2 是表示思考和行动的动词，专家 4 是直接引语的结尾，专家 5 是句子和故事的结尾。专家 1 和 6 的分组较难概括。没有人定义过这些分组。它们是语法角色，也就是说，它们按接下来会出现哪类 token 来给 token 分类。Mixtral 的作者（Jiang 等，2024，arXiv:2401.04088）在大 1,000 倍的模型上报告了同样的现象：它的专家跟随的是句法，而不是主题。

**在一些块中，相邻的 token 共用一个专家。** 在块 6 和块 8 中，分别有 40% 和 31% 的 token 与前一个 token 的首选专家相同，而随机水平是 15%。在其他块中，两者没有关系。

## 导出：一个很小的 Mixtral

第 10 阶段把稠密模型导出成一个很小的 Llama。混合专家模型同样有对应的参考模型类。Mixtral 就是 Llama 的块，只是用路由器和专家代替了 MLP，这里用的路由规则也正是 Mixtral 的。`export.py` 把路由器以 `gate` 的名字写出，并把一个块中各个专家的矩阵按种类各堆叠成一个张量，transformers 5 就是这样存储它们的。

```sh
uv run scripts/export.py --model out/moe
uv run --with transformers scripts/check_export.py --model out/moe
```

```
tokenizer: identical ids on 3 texts
chat template: identical prompt
logits: largest difference 9.54e-06 over 102,400 values
generation: identical for 24 tokens: "The little girl was so excited. […]"
```

（输出保存在 `runs/export/check-moe.txt`。）

这是这篇笔记中最强的检查：把这个模型的权重交给独立的路由实现，它算出了同样的数。它的循环是上面三种方式中的第二种：专家只处理分给自己的 token。

这个导出没有在 MLX、vLLM 或 llama.cpp 中试过。

## 练习

1. 像 Switch Transformer 那样，只激活一个全宽度的专家来训练：`--n-experts 8 --n-active 1 --mlp-dim 1024`。每个 token 的计算量不变，参数又翻了一倍。损失比用两个半宽度的专家时更低吗？
2. 分别用 `--balance 0.1` 和 `--balance 0.001` 训练。`expert_share` 中的比例有多均匀？两者各对验证损失有什么影响？
3. 分别用 `--capacity 1` 和 `--capacity 4` 训练。比较速度、日志中的 `dropped` 列和验证损失。被丢弃的工作代价是什么？
4. 训练时，在 top-k 之前给路由器的得分加上噪声。不带负载均衡损失的运行，仍然会让一些专家闲着吗？
5. 像 DeepSeek 的模型那样，在两个经过路由的专家之外，给每个块再加一个每个 token 都用的专家。根据 `analyze_moe.py` 此时对路由专家的分析，这个共享专家接管了什么？
6. `lora.add` 按名字找到线性层并包装它们，在混合专家结构中一个也找不到：只有注意力得到适配器（adapter）。把它扩展到专家上，在第 6 阶段的指定词任务上微调 `out/moe`。专家上的适配器能看到足够多的 token 来学习吗？
7. 宽度那张表是生成的结果。运行 `bench_moe.py --scale 2 --batch-size 16 --only train`，看训练步的结果。六行之间的哪些比例变了，往哪个方向变？

## 实践中

大型公开混合专家模型沿用同样的设计，只是数字更大。Mixtral 8x7B 有 467 亿参数，每个 token 用到 129 亿，即每个块八个专家中的两个。DeepSeek-V3 有 6710 亿参数，用到 370 亿。gpt-oss-120b 有 1170 亿参数，用到 51 亿，即 128 个专家中的四个。趋势是专家多而小，激活的比例小。

到了那个规模，有这些变化：

- **省下的是计算，不是内存。** 无论来的是哪些 token，每个专家都必须载入。混合专家模型需要按总规模准备内存，给出的却是按激活规模计算的速度。所以按笔记本电脑设计的模型都是稠密模型；而在内存放得下 300 亿参数、算力却不够把它们全部运行的机器上，像 Qwen3-30B-A3B 这样的混合专家模型很有吸引力。
- **路由的变体。** DeepSeek 的模型加了一个每个 token 都用的共享专家，这样各个路由专家就不必都重新学一遍共同的部分；DeepSeek-V3 主要靠调整路由器得分上的偏置来均衡负载，这篇笔记用的则是损失中的一项。
- **核函数。** 有些训练框架按专家给 token 排序，用一次分组矩阵乘法（grouped matrix multiplication）运行所有专家，这样就有了上面第二种方式的计算量，却没有它的开销。跨机器时，专家分布在不同的 GPU 上，分到太多 token 的专家会拖住其他所有部分。在那里，均衡关系到吞吐量，而不只是关系到参数有没有用上。
- **服务。** vLLM、llama.cpp 和 MLX 都能运行公开的混合专家模型。人们在本地运行的经过量化（quantization）的文件，和它们的速度相比，体积很大，原因见第一点。

## 参考文献

- Jacobs、Jordan、Nowlan 与 Hinton（1991），《[Adaptive Mixtures of Local Experts](https://doi.org/10.1162/neco.1991.3.1.79)》，Neural Computation 3(1)。这个想法本身：几个网络，加上一个门控，由它学习对一个输入用其中哪一个网络。
- Shazeer 等（2017），《[Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)》。大型网络中的稀疏门控：对一个输入，只运行得分最高的几个专家，并用额外的损失保持负载均衡。
- Lepikhin 等（2020），《[GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)》。在 Transformer 中大规模使用混合专家，每个专家有容量上限，并用辅助损失（auxiliary loss）保持均衡。
- Fedus、Zoph 与 Shazeer（2021），《[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)》。Switch Transformer：每个 token 一个专家、容量因子，以及这篇笔记所用的负载均衡损失。
- Jiang 等（2024），《[Mixtral of Experts](https://arxiv.org/abs/2401.04088)》。Mixtral：每个 token 用八个专家中的两个；这篇笔记实现并据以导出的路由规则；以及专家跟随句法而不是主题的观察。
- Dai 等（2024），《[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)》。许多小专家，以及每个 token 都用的共享专家。
- DeepSeek-AI（2024），《[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)》。有 6710 亿参数、其中 370 亿激活的混合专家模型，靠路由器得分上的偏置而不是损失来均衡负载。
- Muennighoff 等（2024），《[OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060)》。一个小型公开混合专家模型，以及对设计选择的研究：用多少个专家、激活多少个、用哪种路由。
- Gale 等（2022），《[MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](https://arxiv.org/abs/2211.15841)》。块稀疏的核函数，让专家只处理分给自己的 token，不需要固定形状，也不丢弃任何工作。
