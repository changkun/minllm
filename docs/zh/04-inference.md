# 4. 推理

代码：[`minllm/inference.py`](../../minllm/inference.py)、[`minllm/model.py`](../../minllm/model.py) · 脚本：[`scripts/sample.py`](../../scripts/sample.py)、[`scripts/bench_inference.py`](../../scripts/bench_inference.py) · 测试：[`tests/test_inference.py`](../../tests/test_inference.py)

训练好的模型是一个函数：输入一段文本，给出下一个 token 的分布。要把它变成文本，需要一个循环：向模型要一个分布，从中选出一个 token，接到文本后面，再要下一个分布。这一阶段讲这个循环里的两个决定，一是怎样选，二是怎样避免重复计算，还讲怎样同时为许多段文本做这件事。这三件事后面都会再出现：强化学习（reinforcement learning）有很大一部分时间花在生成上。

## 选出下一个 token

模型的最后一层给每个 token 一个得分，也就是 logit。softmax 把它们变成概率，`sample` 再从这些概率中采样。在采样之前，有三个参数先调整分布的形状。

在进入 softmax 之前，logit 先要除以**温度**。温度低于 1 时，可能性大的 token 概率升高，可能性小的降低；高于 1 时，分布变得平坦；为 0 时，总是取最可能的那个 token。下面是第 3 阶段的模型在三种温度下的续写，提示词和随机种子都相同，不用 top-k（`sample.py --n 1 --top-k 0 --temperature t`，保存在 `runs/samples/` 中）：

| 温度 | `"Once upon a time"` 的续写 |
|---|---|
| 0 | “, there was a little girl named Lily. She loved to play with her toys and eat yummy food. One day, she found a big, red apple in her kitchen.” |
| 0.8 | “, there was a big, tough dog named Max. Max loved to play with his ball in the park. One day, while playing, Max saw a small hole in the ground.” |
| 1.5 | “, there were tw sailor young brothers who Lucy loved too childing in a circle office cat halveselly. She wanted to maketh display Some explore mysterious away, trying for adventures she was discovering.” |

温度为 0 时，模型写出它所知道的最典型的那一个故事，而且每次都写这一个。温度为 1.5 时，它会选中不该选的 token，不到一句话，文本就已经不成句子了。

**top-k** 在采样之前只保留最可能的 `k` 个 token，丢弃其余的。**top-p** 保留概率之和达到 `p` 的最小的一组最可能的 token。两者都截去由不太可能的 token 组成的长尾，在那里采错一次，就可能让文本走偏。top-p 会随情况调整：模型有把握时，这一组是一两个 token；有许多种续写都说得通时，这一组就很大。

## 缓存

第 2 阶段的采样器每生成一个新 token，都要在整段文本上运行一遍模型。结果是对的，但大部分计算都是重复的：注意力是因果的，在一个 token 后面接上新的 token，为它算出的任何东西都不会改变。

新 token 需要从前面的 token 那里得到的东西很少。在每个注意力层中，它的查询与前面各个 token 的键相比较，再对这些 token 的值取平均。除此之外，没有任何东西在位置之间传递。所以，只要每一层都留着它见过的 token 的键和值，新 token 就可以单独处理。

![生成第 8 个 token 时的注意力计算量：不用缓存与使用缓存](figures/inference-work.svg)

于是生成分成两步：

- **预填充。** 提示词像训练时那样，一次通过模型，每一层存下全部提示词 token 的键和值。
- **解码。** 每个新 token 单独通过模型。每一层都把它的键和值追加到缓存中，并在整个缓存上计算注意力。

模型要改的地方不多：`Attention.forward` 多了一个可选参数 `cache`，传入缓存时，它存下新的键和值，再把全部键和值读回来。有三处细节容易出错。

- **位置。** 单独解码的 token 并不在位置 0。它的旋转角度必须是它真实位置上的角度，所以 `Transformer.forward` 从缓存的长度处开始截取旋转表。
- **掩码。** 解码时，那一个新的查询可以关注缓存中的每一个键。这时如果向库要一个因果掩码，就会出错：对一个查询和许多个键，因果掩码只让第一个键可见。练习 1 会触发这个错误。
- **分配。** 缓存按最终的大小一次分配好，之后原地写入。如果靠拼接让它变长，每一步都要复制整个缓存。

`test_cache_gives_the_same_logits` 检查两种做法结果一致：先送入提示词，再经由缓存一次送入一个 token，得到的 logit 与对全文做一次前向计算得到的相同。

### 内存占用

缓存用内存换时间。每个序列的缓存要存下这么多个数：

```
layers × 2 (keys and values) × kv heads × head_dim × tokens
```

对这里的模型，上下文用满 256 个 token 时，缓存是 2 MB。对 Qwen2.5-0.5B，上下文用满 32,768 个 token、用 16 位浮点数时，每个序列要 403 MB。分组查询注意力的用处就在这里。缓存存的是分给各个查询头之前的 KV 头，Qwen 的 14 个查询头共用 2 个 KV 头，所以缓存是不共用时 2.8 GB 的 1/7。在服务器上，决定内存里能容纳多少个请求的，往往是缓存，而不是权重。

## 缓存什么时候划算

![三种设置下，使用缓存与不用缓存时生成所用的秒数](figures/inference-cache.svg)

| 255 个 token，14M 模型 | 不用缓存 | 使用缓存 | |
|---|---|---|---|
| GPU，1 个序列 | 0.54 秒 | 0.64 秒 | 没有加速 |
| GPU，64 个序列 | 25.6 秒 | 1.56 秒 | 加速 16× |
| CPU，1 个序列 | 2.54 秒 | 0.52 秒 | 加速 5× |
| CPU，64 个序列 | 73.5 秒 | 3.19 秒 | 加速 23× |

出人意料的是第一行。在 GPU 上生成单个序列时，缓存没有帮助：用了缓存反而多花 19% 的时间。可能的原因值得了解。这个模型的一次前向计算由几百个小操作组成，每个操作交给 GPU 执行都有一笔固定的开销，整次前向计算合计 2 到 2.5 ms，不论它处理的是 1 个 token 还是 255 个。耗时几乎不随长度变化，说明 GPU 很可能大部分时间在等待，不过这项测量没有测 GPU 有多忙。缓存省掉的是计算，而时间看来主要不是花在计算上。支线 [4b](04b-speculative.md) 利用了这段空闲：廉价的草稿模型（draft）先猜出几个 token，模型再用一次前向计算把它们全部检查一遍。

一旦计算的多少变得要紧，缓存就胜出，领先的倍数还随长度增长：在 GPU 上生成 64 个序列时是这样，在 CPU 上生成单个序列时就已经是这样。还要注意，生成单个序列时，使用缓存的 CPU 比 GPU 还略快一点。这只说明这台笔记本电脑上的这个 14M 模型；换了模型或机器，要重新测量。

更大的模型也是这样，只是分界点移动了：第 5 阶段在 0.5B 模型上重复这项测量，在那里，对单个序列，提示词为 32 个 token 时缓存没有帮助，为 512 个 token 时加速 2.6 倍。两者之间的长度没有测量。

## 同时生成多个序列

![每秒 token 数随批大小的变化](figures/inference-batch.svg)

出于同样的原因，往批里再加几个序列，几乎不增加代价：4 个序列的吞吐量是 1 个的 3.8 倍。从 1 个序列到 64 个，吞吐量增长到 32 倍：每个序列的速度约为原来的一半，但一共有 64 个。再往上，曲线变得平坦，到 1,024 个序列时达到每秒约 22,000 个 token。

这对为语言模型提供服务很重要；后面的阶段每一步生成几百个样本也不用等很久，原因就在这里。

批中的各行必须一样长，而提示词长短不一。`stream` 在较短的提示词左侧填充：

```
<pad> <pad> <pad> The   cat          ->  sat
Once  upon  a     time  ,            ->  there
```

填在左侧，是因为这样每一行都以它最后一个真实 token 结尾，最后一个位置就能一次为所有行预测下一个 token。掩码让真实 token 不去关注填充。填充把提示词推到靠后的位置上，这并无妨碍，原因在第 2 阶段讲过：旋转位置编码只看距离。`test_prompts_of_different_lengths` 检查同一个提示词单独生成和放在填充过的批里生成，输出相同；这项检查在 CPU 上用 32 位浮点数进行。在本书所用的这台笔记本电脑的 GPU 上用 16 位浮点数时，换一个批，或者对几个 token 做一次前向计算，都可能让一行里的求和按另一种顺序相加；在两个 token 接近平局的地方，这会改变贪心解码（greedy decoding）的回答：[9c](09c-reasoning.md) 和 [4b](04b-speculative.md) 测量了这种影响。

各行结束的时间也不同。每一行在自己的停止 token 处停下，这里是 `<|endoftext|>`；所有行都停下后，循环结束。

## 运行

```sh
uv run scripts/sample.py --n 1                        # 逐个 token 打印
uv run scripts/sample.py --temperature 0              # 最典型的故事
uv run scripts/sample.py --temperature 1 --top-p 0.9
uv run scripts/bench_inference.py                     # 上面的那些数
MINLLM_DEVICE=cpu uv run scripts/bench_inference.py
```

## 练习

1. 在 `Attention.forward` 中，只要 `mask` 是 `None` 就传入 `is_causal=True`，单个 token 也不例外。哪个测试会失败？打印一个解码步的注意力权重，看看新 token 还能看到什么。
2. 把 `LayerCache` 中预先分配的缓冲区换成 `torch.cat`。在修改前后，各测一次 64 个序列、每个 255 个 token 的生成。
3. 改为在右侧填充。要让输出仍然正确，需要改动什么？
4. 在 0.5、1.0 和 1.5 三种温度下各生成 50 个故事，数一数得到多少个不同的第一句。然后把温度固定为 1，改变 `--top-p`。
5. 64 个用户、每人有 4,096 个 token 的上下文时，Qwen2.5-0.5B 的缓存要占多少内存？把它与权重的大小比较。
6. 解码循环的时间花在开销上。给 2 层和 8 层的模型各测一次单个 token 的前向计算，算出开销有多少。

## 实践中

每个推理引擎都有这样的缓存。它们增加的是围绕缓存的调度和内存管理：

- **vLLM** 让一个批持续运行。新请求在两个解码步之间加入批，写完的请求离开，所以谁也不用等别人的文本结束：支线 [4c](04c-continuous-batching.md) 构建的就是这样的批。它的缓存按固定大小的内存块分配，就像虚拟内存的页，而不是为每个序列按完整长度分配一个缓冲区。
- **llama.cpp** 在 CPU 和 GPU（包括 Apple 的）上运行权重被压缩到每个几位的模型，常见的是约 4 位。**MLX** 是 Apple 的数组库，有自己的推理引擎。
- 它们都设法降低启动每个操作的代价：用编译过的代码、预先捕获的 GPU 计算图，或者把一整步一次交给 GPU。上面的测量中占主导地位的，是每个操作都有的开销，它们就是这样避开它的。vLLM 这样的服务器还会让批保持很大。

本仓库的最后一个阶段导出模型，并在 MLX 中运行它。

## 参考文献

- Fan、Lewis 与 Dauphin（2018），《[Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833)》。只从最可能的 k 个 token 中采样。
- Holtzman 等（2019），《[The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)》。核采样（nucleus sampling，又称 top-p），以及为什么最可能的文本重复而乏味。
- Yu 等（2022），《[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)》，OSDI。连续批处理（continuous batching）：请求在两个解码步之间加入和离开运行中的批。
- Kwon 等（2023），《[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)》。vLLM：KV 缓存按页分配，让许多长度未知的请求共用一块 GPU。
- Gerganov 等，[llama.cpp](https://github.com/ggml-org/llama.cpp)。用纯 C++ 在普通硬件上做推理，让在本地运行模型变得普遍。
- Apple，[MLX](https://github.com/ml-explore/mlx)。面向 Apple silicon 的数组框架，第 10 阶段用它运行本仓库的模型。
