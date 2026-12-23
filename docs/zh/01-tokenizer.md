# 1. 分词器

代码：[`minllm/tokenizer.py`](../../minllm/tokenizer.py) · 脚本：[`scripts/train_tokenizer.py`](../../scripts/train_tokenizer.py) · 测试：[`tests/test_tokenizer.py`](../../tests/test_tokenizer.py)

语言模型用整数计算，用哪些整数由分词器（tokenizer）决定。它把文本切成一个个片段，即 token，给每个 token 一个编号，即 token id。用这里做出的分词器，`"Once upon a time"` 变成 429、439、258、398 这四个 id，每个词一个。它也能把 id 变回文本。后面的一切都沿用它的选择。所有 token 的集合叫词表（vocabulary），词表的大小决定模型第一层和最后一层的形状。每句话有多少个 token，决定模型一次能读多少文本，也决定一个训练步要花多少计算。

## 切分的取舍

把文本切成片段，最容易想到的办法有两种，两种都不好。

| 单位 | 词表大小 | 序列长度 | 问题 |
|---|---|---|---|
| 字节 | 256 | 每个字节 1 个 token | 序列很长，模型把容量花在拼写上 |
| 单词 | 无上限 | 每个单词 1 个 token | 训练中没见过的词都没有 id |

字节对编码（byte pair encoding，BPE）介于两者之间。常见的词成为一个 token，罕见的词拆成几个片段拼出来。片段最小是单个字节，所以任何字符串都有编码，也就没有“未知”token。

## 算法

先把文本看作 UTF-8 字节，于是初始词表就是 256 个字节值。然后重复下面三步：

1. 统计每一对相邻 token 出现的次数。
2. 给出现次数最多的那一对分配一个新 id。
3. 把文本中所有这样的一对都换成新 id。

每一轮给词表增加一个 token，并让文本变短。经过 `vocab_size - 256` 轮，训练就完成了。这时的分词器，就是一张记着哪些 token 对被合并过的列表，按学到的先后排列；其中每一条叫一条*合并规则*（merge）。算法的全部就是下面这几行：

```python
for new_id in range(256, vocab_size):
    pairs = Counter()
    for seq in seqs:                          # 语料，每段文本是一个 id 列表
        pairs.update(zip(seq, seq[1:]))
    best = max(pairs, key=pairs.get)
    seqs = [merge(seq, best, new_id) for seq in seqs]
    merges[best] = new_id
```

编码新文本时，按学到的先后顺序重放这些合并规则。解码则把每个 token 的字节依次拼接起来。

## 实际实现多做的三件事

**先切分，再合并。** 先用一个正则表达式把文本切成*文本块*（chunk）：单词、数字、连续的标点和空白。合并只在文本块内部进行。这样，token 就不可能是 `"e. T"` 这种东西：上一句的结尾粘着下一句的开头。`SPLIT_PATTERN` 中的模式就是 GPT-4 用的那一个。注意，单词带着它前面的空格：`" time"` 和 `"time"` 是不同的 token，前者常见得多。

**相同的文本块只数一次。** 上面的循环每学一条合并规则，都要把语料（corpus）从头读一遍。切分之后就不必了，因为互不相同的文本块并不多。这里的语料是 TinyStories，由 GPT-4 用幼儿的词汇写成的短故事。它的前 64 MB 有 1570 万个文本块，不同的只有 19,880 个。`Tokenizer.train` 把每个不同的文本块连同它的出现次数只存一份，并随时更新各个 token 对的计数。每学一条合并规则，它只处理含有被合并的那一对的文本块。读入 64 MB 文本并学到 3,837 条合并规则，用纯 Python 约需 5 秒。`test_train_matches_textbook` 检查它学到的合并规则与上面的循环完全相同。

**特殊 token（special token）。** `<|endoftext|>` 标出文档之间的边界。它不是通过合并学到的：训练之前先把它从文本中切出去，合并规则学完之后再给它一个 id。`encode` 把字符串 `<|endoftext|>` 映射到这个 id。`encode_ordinary` 则把它当作普通字符来读；对来自用户的文本，你要的就是后者，否则用户可以打出一个控制 token。两个对话标记 `<|im_start|>` 和 `<|im_end|>` 现在就预留下来，从微调（fine-tuning）阶段开始使用，这样词表永远不必改变。所以 4,096 个 token 的词表由三部分组成：256 个字节、3,837 条合并规则，以及这三个特殊 token。

## 运行

```sh
uv run scripts/download_data.py
uv run scripts/train_tokenizer.py
```

输出如下，关于合并规则的行大多略去：

```
merge   256/3837: b' Sue' (30081 occurrences)
merge  1024/3837: b' draw' (3758 occurrences)
merge  2816/3837: b' spaghetti' (590 occurrences)
merge  3584/3837: b' Poppy' (406 occurrences)
learned 3837 merges in 4.9s
saved out/tokenizer.json, vocabulary size 4096
compression on held-out stories: 4.04 bytes per token
Once |  upon |  a |  time | , |  there |  was |  a |  little |  girl |  named |  Lily | .
To | ken | iz | ation |  of |  un | f | am | il | i | ar |  words | : |   | x | y | l | oph | one | , |   | 2 | 0 | 2 | 6 | .
```

留意：

- 最早学到的合并规则是字母对（`" t"`、`"he"`、`" a"`），`" the"` 是第 7 条合并规则。靠后的合并规则是出现几百次的整词。
- 在与训练语料相似的故事里，一个词大约是一个 token，一个 token 平均覆盖 4.04 个字节。模型读到的序列，长度是字节序列的四分之一。
- 语料从没用过的词会碎成小片段。分词器是照着它的语料拟合出来的，将来的模型也一样。这个分词器擅长儿童故事，对其他一切都不擅长。

`out/tokenizer.json` 可以直接阅读：它是一个 id 对的列表，第 `i` 项是变成 token `256 + i` 的那一对。

## 选择词表大小

词表越大，序列越短，但每个 token 在训练中出现得也越少。模型的嵌入表（embedding table）也会变大：它为每个 token 存一行 `dim` 个数。

![六种词表大小下，每个 token 的字节数与最后学到的 token 的出现次数](figures/tokenizer-vocab.svg)

左图是词表变大的收益。token 起初很快变长，随后收益趋于平缓：4,096 个 token 时每个 token 4.04 个字节，词表大到四倍时也只有 4.20。右图是代价。词表为 4,096 时，最后学到的那个 token 在 64 MB 训练文本中用到 358 次。词表为 16,384 时只用到 3 次，而模型无法从 3 个例子中学到一个 token 的意思。（`scripts/bench_tokenizer.py` 测量这两项。）

TinyStories 用到的词汇范围很小：词表为 4,096 时，在分词器没有训练过的留出（held-out）故事中，97% 的词都是单个 token。于是在下一阶段的模型中，嵌入表占 14.2M 参数中的 1.6M（M 表示百万）。如果换成 GPT-2 的词表（50,257 个 token），嵌入表就会有 19M 参数，比模型的其余部分加起来还多。

词表还能让每个 token 用 16 位存下，编码后的语料在磁盘上就是这样存储的。

## 练习

1. 用 `--vocab-size 512 --out out/tokenizer-512.json` 训练一次，再用 `--vocab-size 16384 --out out/tokenizer-16384.json` 训练一次。（不加 `--out`，它们会覆盖后面各阶段要用的分词器。）每个 token 的字节数怎样变化？`scripts/bench_tokenizer.py` 会打印每种情况下最后学到的 token 用到多少次。这说明最后那些 token 能学得多好？
2. 把 `SPLIT_PATTERN` 换成 `r"(?s).+"`，让整段文本成为一个文本块。在 Python 中，对 `data/tinystories/train.txt` 的前 50,000 个字符调用 `Tokenizer.train`，词表大小取 512。看看学到的合并规则：现在哪些 token 跨越了词边界？为什么训练慢了这么多？
3. 分别用 `encode` 和 `encode_ordinary` 编码 `"hello<|endoftext|>"`。
4. 找一个字符串，使 `decode(encode(s)) == s` 成立，但把 id 列表分成两半分别解码，得到的不是 `s` 的两半。

## 实践中

生产环境中的算法相同，只是为了速度用 Rust 或 C++ 实现。OpenAI 的 `tiktoken` 和 Hugging Face 的 `tokenizers`，实现的就是这里讲的字节级 BPE。GPT-4、Llama 3 和 Qwen 都用它，词表有 10 万到 15 万个 token，在多种语言的网络规模文本上训练。Llama 2 和 Gemma 用 SentencePiece，它合并的是 Unicode 字符而不是字节，对没见过的字符还需要回退办法。

模型和它的分词器不可分割。用一个词表训练出的权重，换一个词表就没有意义；所以后面载入公开模型时，第一步就是把它的合并规则载入这个类。

## 参考文献

- Gage（1994），《A New Algorithm for Data Compression》，The C Users Journal 12(2)。作为压缩方法的字节对编码：用一个新字节代替出现最多的那一对字节，然后重复。
- Sennrich、Haddow 与 Birch（2015），《[Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)》。把字节对编码变成分词器：从语料中学到的合并规则给出一个由词的片段组成的词表，于是没有哪个词是未知的。
- Radford 等（2019），《[Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)》，OpenAI。即 GPT-2。它的分词器在原始字节上运行 BPE，这就是这一阶段的方案。
- Kudo 与 Richardson（2018），《[SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://arxiv.org/abs/1808.06226)》。SentencePiece 是另一类广泛使用的子词（subword）分词器，直接在原始句子上训练，不先把句子切成词。
- Karpathy，[minbpe](https://github.com/karpathy/minbpe)。一个为阅读而写的最小 BPE 分词器，这一阶段的结构以它为范本。
- OpenAI，[tiktoken](https://github.com/openai/tiktoken)。GPT 系列模型的分词器库。这里把文本切成文本块的模式，就是它的 GPT-4 编码所用的模式。
