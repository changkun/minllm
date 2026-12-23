# 2b. 延长上下文

代码：[`minllm/model.py`](../../minllm/model.py)（`rope_table`）、[`minllm/context.py`](../../minllm/context.py) · 脚本：[`scripts/long_context.py`](../../scripts/long_context.py)、[`scripts/train.py`](../../scripts/train.py)（`--init`、`--rope-scaling`） · 测试：[`tests/test_context.py`](../../tests/test_context.py) · 结果：[`runs/context/`](../../runs/context/)

模型一次能读的 token 数有限，这个范围叫*窗口*（window）。这里的模型都在 256 个 token 的窗口上训练。这篇笔记让其中一个读到 1,024 和 2,048 个 token，而不必从头再训练一遍。它的权重里没有任何东西依赖窗口长度。注意力可以接受任意多个 token；第 2 阶段的旋转表，也就是告诉模型每个 token 在哪里的那些角度，可以算到任意位置。然而一旦超出训练长度，模型就会失效。这篇笔记用测量说明原因，并比较拉伸旋转表的三种办法。公开模型也是这样延长的：大部分训练用短窗口，到后期才用更长的窗口。这是[第 2 阶段](02-model.md)的支线，不是流水线的一步。

## 模型与文本

TinyStories 是主线所用的儿童故事，它显示不出更长的上下文有什么用。一个故事约 200 个 token，同一窗口里排在它前面的故事与它毫不相干。第 3 阶段的故事模型也几乎不复用读过的内容。同一个段落隔 64 个 token 第二次出现时，模型在它上面的损失只低 0.33。（损失衡量模型预测下一个 token 有多差，越低越好。）

所以这篇笔记改用仓库里的另一个 14M 模型：[3b](03b-data.md) 在 Common Crawl 清洗后的网页上训练的那个模型。它的形状和训练循环与故事模型相同，分词器则是它自己的。网页很长。它的留出（held-out）文本是没有用来训练的文本，其中 71% 位于超过 1,024 个 token 的网页里，49% 位于超过 2,048 个 token 的网页里。而且这个模型会复用读过的内容：同一个段落隔 64 个 token 再出现时，它的损失低 1.22。

## 模型从未见过的角度

旋转位置编码把查询和键的每一对维度转过一个角度，角度随位置增大。每一对各有自己的转速：最前面的维度对每个 token 约转 1 弧度，最后面的约转它的万分之一。在 256 个 token 内，转得最快的维度对转了几十圈，它们能取到的每个角度模型都见过。转得最慢的维度对连一圈都没转完。过了第 256 个位置，它们会转到训练中从未出现过的角度。查询和键在这些角度上的得分从未经过训练，所以算出什么都有可能。

![旋转表的每个维度对在训练窗口内转过的圈数，以及每种方法对它们的改变](figures/context-pairs.svg)

有三种办法让模型只用到它见过的角度。下面的 *s* 表示窗口变长到几倍：

- **位置插值**（position interpolation；Chen 等，2023）把每个维度对的转速都放慢 s 倍，让 s 倍的训练长度落进见过的角度之内。但这样一来，每个 token 看起来都比实际近了 s 倍。快速维度对负责区分相邻的 token，它们会因此出错。
- **NTK 缩放**（bloc97，2023）调大 theta，也就是决定各个转速的那个常数，倍数为 s^(d/(d-2))，其中 d 是一个头的宽度。这样最慢的维度对转速放慢 s 倍，最快的不变，中间的按比例变化。
- **YaRN**（Peng 等，2023）对每个维度对分别处理。在训练窗口内转过许多圈的维度对保持不变，转不满一圈的做位置插值，介于两者之间的取中间的做法。它还把注意力得分乘以略大于 1 的数，因为得分要分摊到更多的 token 上。这样注意力会锐化一些。查询和键各自所乘的因子是 0.1 ln s + 1。

`rope_table` 按配置中的 `rope_scaling` 算出这三种拉伸，公式与 transformers 库相同。导出时，这项配置也以 transformers 读取的名称写入。

## 两种测量

`scripts/long_context.py` 选出 256 个长于 2,048 个 token 的留出网页，读入每个网页的前 2,048 个 token。然后它对每个位置的损失取平均。能应付长窗口的模型，损失沿着窗口保持平稳，或者随着读入更多网页内容而降低。

损失平稳并不说明模型用上了远处的内容：能预测下一个词的信息大多就在它附近。所以脚本还在一个网页里藏入一个 48 个 token 的段落，后面接上别的网页，再在 64 到 1,984 个 token 的距离上重复这个段落。第一份副本的作用这样计算：同样的 token 跟在*另一个*段落之后时的损失，减去第二份副本上的损失，共 64 对。这个数越大，第一份副本的帮助就越大。这是一次小型的“大海捞针”（needle in a haystack），也就是在长文本里藏一个事实的测试。研究者也用重复的文本来寻找*归纳头*（induction head；Olsson 等，2022）。这类注意力头找到当前文本在前文中出现的地方，复制当时紧跟其后的内容。

## 不经训练

![每种拉伸下长网页每个位置的损失，不训练与训练之后](figures/context-loss.svg)

不拉伸时，模型在训练过的 256 个 token 内损失保持平稳，位置 32 到 256 上为 3.20，一过 256 就立刻失效。位置 256 到 1,024 上的损失为 4.36。这比网页前 32 个 token 上的 3.62 还差，而在那里模型几乎没有任何依据。

拉伸 4 倍时，每种办法的表现各不相同：

- **位置插值**让损失一直平稳到 1,024，但平稳在 4.03，在前 256 个 token 内也一样差。每个相邻的 token 看起来都比实际近了四倍，模型再也分不清相邻的 token。
- **NTK 缩放**不动快速维度对，前 256 个 token 保持原样，为 3.22。中间的维度对要覆盖 1,024 个 token 还是转得太快，损失在约 600 个 token 处开始上升。
- **YaRN** 让损失平稳到约 1,024，位置 256 到 1,024 上为 3.18，过了 1,024 就失效。拉伸 8 倍时，它让损失平稳到 2,048，位置 1,024 到 2,048 上为 3.20，代价是前 256 个位置上的损失高了 0.09。

![之前见过的段落让损失降低多少，与到它的距离的关系](figures/context-passage.svg)

藏入的段落显示了每个模型能回溯多远。不拉伸时，64 个 token 之前出现过的段落让损失降低 1.22，512 个 token 之前的降低 0.29。拉伸 4 倍的 YaRN 在 512 个 token 之前找到它，损失降低 1.09。拉伸 8 倍的 YaRN 在 1,024 个 token 之前找到它，损失降低 0.92。两者都没有训练一步。位置插值在任何距离上都找不回多少，64 个 token 处为 0.35。

## 在 1,024 上训练 500 步之后

接着，拉伸 4 倍的三个模型各在 1,024 个 token 的窗口上训练 500 步。这共有 8.2M 个 token，是模型原先训练量的六分之一，每个模型用时 4.7 到 6.1 分钟。第四个模型也同样训练，它的旋转表不拉伸，直接往后计算。在第一步之前，YaRN 在 1,024 窗口上的损失为 3.25，NTK 缩放为 3.64，位置插值为 4.07，不拉伸的旋转表为 4.19。

500 步之后，四个模型的损失都平稳到 1,024。位置 256 到 1,024 上的损失在 3.09 到 3.12 之间，略低于它们在位置 32 到 256 上的 3.17 到 3.19。可见更远的文本有一点帮助。YaRN 最终最低，在 1,024 窗口上为 3.158，不拉伸的旋转表为 3.179。

它们的区别在于能回溯多远。512 个 token 之前出现过的段落，让 YaRN 的损失降低 1.01，位置插值降低 0.86，NTK 缩放降低 0.72，不拉伸、直接训练的模型降低 0.39。最后这个模型的损失过了 1,024 也保持平稳，位置 1,024 到 2,048 上为 3.17。拉伸过的模型在那里重新上升，拉伸 4 倍必然如此：NTK 缩放升到 3.40，YaRN 升到 4.19，位置插值升到 4.44。不拉伸的模型能保持平稳，是因为它很少用到远处的内容：1,536 个 token 之前出现过的段落，只让它的损失降低 0.03。

## 从一开始就用长窗口

另一种办法是从第一步起就在 1,024 的窗口上训练。`out/web-clean-1024` 就是这样在同样的 49M 个 token 上重新训练的 3b 模型。它共训练 3,000 步，每步 16 个 1,024 的窗口，而 3b 每步用 64 个 256 的窗口。这次运行用时 33.5 分钟。

它最终的损失比后期延长的模型高：在 1,024 窗口上为 3.240，YaRN 为 3.158；在位置 32 到 256 上为 3.28，YaRN 为 3.17。延长的模型还多读了 8.2M 个 token，多 17%。一开始就用长窗口，换来的是复制。64 个 token 之前出现过的段落，让这个模型的损失降低 2.01，YaRN 降低 1.55。512 个 token 之前的，为 1.09 对 1.01。从 768 个 token 起，拉伸过的模型回溯得更远。过了 1,024，两者都失效，这个模型的损失为 4.30。

所以，就这个模型和这些文本而言，先用短窗口、最后短暂拉伸，能达到更低的损失，用的 token 多 17%。从一开始就用长窗口，在短距离上复制得更好。

## 运行

要先有 [3b](03b-data.md) 的模型和文本，3b 的“运行”一节会做出它们。那 500 步约需 6 分钟，从头开始的 3,000 步约需 34 分钟。

```sh
uv run scripts/long_context.py --model out/web-clean                      # 旋转表直接往后计算
uv run scripts/long_context.py --model out/web-clean --scaling yarn:4     # 拉伸 4 倍，不训练
uv run scripts/train.py --init out/web-clean --data data/web/clean --tokenizer out/web/tokenizer.json \
    --seq-len 1024 --rope-scaling yarn:4 --steps 500 --batch-size 16 --lr 3e-4 --warmup 20 --eval-every 250 --out out/ctx-yarn
uv run scripts/long_context.py --model out/ctx-yarn
uv run scripts/train.py --data data/web/clean --tokenizer out/web/tokenizer.json \
    --seq-len 1024 --batch-size 16 --steps 3000 --out out/web-clean-1024              # 从一开始就用长窗口
uv run scripts/long_context.py --model out/web-clean-1024
uv run scripts/long_context.py --model out/base --data data/tinystories --tokenizer out/tokenizer.json \
    --length 256 --distances 64,128,192                                             # 故事模型，在它的窗口之内
```

其他几种拉伸是 `--scaling linear:4`（位置插值）、`ntk:4` 和 `yarn:8`。训练时，`--rope-scaling` 取同样的值。`--name` 把几个训练过的模型的结果分开保存。

## 练习

1. 把旋转表拉伸 8 倍，不训练，读 2,048 个 token。然后在 2,048 的窗口上训练 500 步。两种情况各自与在 1,024 上拉伸 4 倍的结果有多接近？
2. 像 Llama 3 那样把 theta 设为 500,000，在 256 个 token 上从零训练一个模型，再让它读到 256 之外。（在 `Config` 中设置 `rope_theta`：`train.py` 没有这个选项。）转得更慢的旋转表能不能在失效之前走得更远？在 256 个 token 的长度上它又付出什么代价？
3. 去掉 YaRN 对注意力的锐化（增益取 1），再测一次。不训练时和训练之后，锐化各带来了什么？
4. 把拉伸过的模型在 1,024 上分别训练 50、100、250 和 1,000 步。最少要多少步才够？
5. 保持每步的 token 数相同，给 256、512、1,024 和 2,048 个 token 的窗口各计时一个训练步。窗口从多长开始，注意力的开销超过模型的其余部分？

## 实践中

- **先用短窗口训练，后期再延长。** 公开模型的预训练大部分在几千个 token 的窗口上完成，这时注意力开销小。之后用更长的窗口在长文档上继续预训练一段时间。Llama 3 分几步从 8,192 个 token 延长到 128K（Grattafiori 等，2024）。Qwen2.5 从 4,096 延长到 32,768，其中较大的模型再用 YaRN 读得更远（Qwen，2024）。
- **一开始就用转得更慢的旋转表。** Llama 3 把 theta 设为 500,000，Qwen2.5 设为 1,000,000，这里是 10,000。它们的慢速维度对在训练窗口内几乎不转，给后来的拉伸留出了余地。
- **长上下文要在任务上衡量。** 长文档沿途的损失说明模型没有失效。模型能否在那里找到东西，则用在长文本里藏一个事实这类任务来衡量；这就是这篇笔记的段落测试，只是规模更大。
- **注意力的开销随窗口长度的平方增长。** 有两样东西使 100K 个 token 以上的窗口也能训练。一是 FlashAttention 这类 GPU 例程，它们从不存下整个注意力矩阵。二是把一个序列拆到多块 GPU 上。

## 参考文献

- Su 等（2021），《[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)》。即旋转位置编码。
- Chen 等（2023），《[Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)》。位置插值：把位置缩放到训练过的范围之内，之后再做短暂的微调。
- bloc97（2023），《[NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning](https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/)》。不缩放位置，而是调大 theta。
- Peng 等（2023），《[YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)》。对每个维度对分别插值，以及锐化后的注意力。
- Press、Smith 与 Lewis（2021），《[Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)》。模型为什么在训练长度之外失效，以及一种不会这样失效的位置编码。
- Olsson 等（2022），《[In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)》。这类头找到当前文本在前文中出现的地方，复制当时紧跟其后的内容；段落测试依靠的就是它们。
- Xiong 等（2023），《[Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039)》。在更长的窗口上继续预训练，以延长训练好的模型，以及这样的训练需要多少。
- Grattafiori 等（2024），《[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)》。theta 为 500,000；在预训练末尾分几步把上下文从 8K 延长到 128K 个 token。
- Qwen（2024），《[Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)》。第 5 阶段所用模型的上下文在预训练中延长到 32,768 个 token，再用 YaRN 读得更远。
