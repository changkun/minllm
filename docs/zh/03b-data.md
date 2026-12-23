# 3b. 清洗网页数据

代码：[`minllm/prepare.py`](../../minllm/prepare.py) · 脚本：[`scripts/prepare_data.py`](../../scripts/prepare_data.py)、[`scripts/cross_loss.py`](../../scripts/cross_loss.py) · 测试：[`tests/test_prepare.py`](../../tests/test_prepare.py) · 日志：[`runs/data/`](../../runs/data/)

这是[第 3 阶段](03-pretraining.md)的支线，不是流水线的一步。第 3 阶段在 TinyStories 上训练，这份语料写出来就是干净的：每个文件都是英文，每一行都是句子，没有哪个故事出现两次。网上的文本不是这样。一个页面大部分是菜单和按钮，许多页面用的是别的语言，同样的文本还会一再出现。预训练的很大一部分工作，就是把爬虫收集来的东西变成值得训练的文本。

这篇笔记在 200,000 个页面上做这件事。它们是 Common Crawl 的八个文件；Common Crawl 收集各处的网页，并公开发布。清洗之后，文本大约剩下十分之一。然后在这十分之一上训练一个模型，在未经清洗的文本上也训练一个，比较两者。第 1 阶段和第 3 阶段的代码原样使用：用第 1 阶段的脚本训练一个新的分词器，再用第 3 阶段的循环训练模型。

## 爬取的数据是什么样子

收集一轮网页叫一次爬取。Common Crawl 把一次爬取分成许多文件发布，每个文件约 25,000 个页面。其中一种格式叫 WET，已经去掉了 HTML：每个页面有几行头信息，然后是浏览器会显示的文本，一行一行排下来。下面是第一个文件中一个页面的开头，这是一场滑雪、自行车和划艇比赛的报名页：

```
3P Salida Pole Pedal Paddle - Get Multi-Disciplinated - Registration/Schedule
Home
2024 Salida Pole Pedal Paddle Sponsors
Maps
Registration/Schedule
Rules/Regulations
Results
2024 Salida 3P Results
2023 Salida 3P Results
...
```

这样的行还有十四行，然后才出现第一个句子 `"Participation is capped at 200 registrants."`。页面的文本，大部分是围在内容四周的东西：菜单、按钮、指向其他页面的链接、页脚。再看同一个文件里的其他页面。有一页是商店的商品列表。有一页是西班牙语的图书馆目录，爬取时被当成了英文。还有一页来自一所舞蹈学校的网站，它被人接管，拿来给赌博做广告。

`prepare.pages` 读取这样的文件。之后的各步都是规则，几乎全部来自已经发表的工作。C4 是 T5 论文的语料（Raffel 等，2019），MassiveText 是模型 Gopher 的语料（Rae 等，2021），FineWeb 则是一份单独发布的语料（Penedo 等，2024）。

## 规则

**1. 语言。** 爬取数据为每个页面列出了检测到的语言。只有第一语言是英文的页面才进入下一步，按页面数算和按文本量算，都是 44%。

**2. 正文行。** 一行至少有五个词，并以句号、问号、感叹号或右引号结尾，`prepare.prose` 才保留它。这条规则来自 C4，菜单就是靠它去掉的：菜单项很短，结尾没有标点。这条规则很粗糙。在那场比赛的页面上，它保留了八个句子，去掉了 23 行菜单。说明参赛费用的两行也一起去掉了，因为价目表的结尾没有句号。在别的页面上，它会保留关于 Cookie 的提示，因为那是完整的句子。英文文本经过这一步，剩下 31%。

**3. 页面规则。** 对页面剩下的正文，`prepare.verdict` 按下表的顺序检查五条规则，遇到第一条不满足的，就删去这个页面。这些规则来自 MassiveText。只有关于普通 ASCII 字母（不带重音符号的 A 到 Z）的检查，是这里加上的。

| 删去的原因 | 条件 | 页面数 |
|---|---|---|
| 太短 | 正文不到 50 个词 | 32,379 |
| 不是英文 | *the*、*be*、*to*、*of*、*and*、*that*、*have*、*with* 这几个词中出现的不到 2 个，或者超过十分之一的字母不是普通的 ASCII 字母（带重音符号的字母也算在内） | 1,172 |
| 不像文字 | 含有字母的词不到 80%，或者平均词长不在 3 到 10 之间 | 624 |
| 符号过多 | 每十个词中，`#` 或 `...` 多于一个 | 90 |
| 自身重复 | 超过 30% 的行在页面中出现不止一次 | 2,554 |

被删去的页面，大多是因为太短：经过行规则之后，商品页面或链接页面已经没有正文了。表中第二条规则去掉的，是被爬取数据标成英文、其实是别的语言的页面。

**4. 地址。** `prepare.scrub` 像 FineWeb 那样，把电子邮件地址和 IP 地址换成占位符，这样模型就不会把它们背下来。这份样本中共有 3,575 个。

**5. 重复内容。** 分三种，每种各需一种方法。

- *同一个页面出现两次。* `prepare.digest` 为页面的文本计算哈希，也就是一个很短的数，文本相同，数就相同。大小写和空白忽略不计。有 1,480 个页面与它之前的某个页面完全重复。
- *几乎相同的页面。* 两个页面只差一个日期或一个名字，哈希值就不同了。所以 `prepare.MinHash` 另给每个页面一个签名（signature），由 128 个数组成。看两个签名中有多大比例的数相同，就能估计两个页面有多大比例的五词串（连续的五个词）相同。51,052 个签名两两比较，要比较 13 亿次。因此 `prepare.near_duplicates` 把每个签名切成 16 段（band），只比较至少有一整段完全一致的页面。相似度为 80% 的两个页面，有 95% 的概率满足这个条件。有 1,149 个页面是近似重复。
- *许多页面上的同一行。* 两个页面可能只有最后一句关于 Cookie 的话相同，这时谁也不是谁的副本。`prepare.repeated_lines` 找出超过两个页面共有的行，这里有 8,252 行。这些行从所有页面中删去，删完后不到 50 个词的页面也一并去掉。`"Save my name, email, and website in this browser for the next time I comment."` 出现在 49,903 个页面中的 1,965 个上，`"Choosing a selection results in a full page refresh."` 出现在 1,503 个上。

![每一步之后剩下的字符数](figures/data-funnel.svg)

每一步之后剩下多少：

| 步骤 | 页面数 | 字符数 | 占爬取数据的比例 |
|---|---|---|---|
| 爬取数据的 8 个文件 | 201,520 | 1,434M | 100% |
| 标为英文的页面 | 89,351 | 630M | 43.9% |
| 其中的正文行 | 89,351 | 196M | 13.7% |
| 通过规则的页面 | 52,532 | 170M | 11.9% |
| 去掉完全重复 | 51,052 | 167M | 11.7% |
| 去掉近似重复 | 49,903 | 163M | 11.4% |
| 去掉页面间共有的行 | 47,386 | 154M | 10.7% |

爬取的数据剩下十分之一。几乎全部削减都出自两步：选语言，以及行规则；单是行规则就删去了英文文本的三分之二。重复内容占规则放行部分的 10%。这份样本只是 90,000 个文件中的八个。在整次爬取中，这个比例应当更大，因为页面越多，一个页面的副本就越可能也在其中。

## 清洗有用吗

上面的规则听起来都有道理，但这并不说明它们有用。FineWeb 挑选过滤规则的办法是：在每条规则过滤后剩下的文本上训练模型，再比较这些模型。这里也可以这样做，用时半小时。

用来比较的是三个版本的文本，都出自同样的八个文件：

| 版本 | 内容 | token 数 |
|---|---|---|
| 原始页面 | 所有标为英文的页面，保持提取出来时的样子 | 249.0M |
| 按规则清洗的文本 | 正文行、通过规则的页面，地址已替换 | 53.9M |
| 同上，再去重 | 同样的文本，去掉全部三种重复内容 | 49.3M |

三个版本共用一个 4,096 个 token 的分词器，由第 1 阶段的代码在原始页面上训练。第 3 阶段的 14M 模型在每个版本上各训练 3,000 步，即 4900 万个 token，用时 10 分钟。去重后的文本正好读一遍，原始页面读了五分之一。

然后用三种留出文本衡量每个模型，也就是哪个模型都没有用来训练的文本：第九个文件的页面，保持爬取时的原样；同样的页面，经过清洗；以及 TinyStories 的验证集故事，它们是平实的英文，不来自网页。

![三个模型在三种留出文本上的损失](figures/data-loss.svg)

每一行是一个模型，每一列是衡量它所用的一种文本：

| 训练数据 | 留出页面，爬取原样 | 留出正文 | 儿童故事 |
|---|---|---|---|
| 原始页面 | 2.67 | 3.52 | 3.35 |
| 按规则清洗的文本 | 4.37 | 3.32 | 3.06 |
| 同上，再去重 | 4.24 | 3.30 | 3.03 |

**在原始页面上，用原始页面训练的模型最好。** 它的预测远比另外两个准，因为原始页面的大部分是菜单，而它学会了菜单。让模型续写 `"Once upon a time"`，训练 3,000 步之后，其中两个写出的是：

> **原始页面：** Once upon a time with this book, we'll get the help of the news,
> tips and feedback Skip to content Home About Us Our Team Contact Us
> Privacy Policy Terms and Conditions About Us Our Team Our Team Our Team
> Contact Us Privacy Policy Copyright © […]

> **去重后的文本：** Once upon a time, this is a chance to play the game. It’s an
> important aspect, that’s why it’s all, when you build a new sound, we have
> seen the ultimate goals. When you buy a pair, you’re using an online
> gaming platform that is the most effective way to play the game.

**在真正想要的文本上，清洗让损失降低 0.2 到 0.3。** 在留出正文上，用原始页面训练的模型损失为 3.52，另外两个为 3.32 和 3.30。故事不属于任何版本，在故事上是 3.35 对 3.06 和 3.03。用原始页面训练的模型读过的 token 和另外两个一样多，但其中大部分花在了不是句子的行上。

**在这里，去掉重复内容带来的收益很小**：在正文上是 0.02，在故事上是 0.035。每个数只来自一次运行，这么小的差别可能只是偶然。重复内容占文本的十分之一。如果留出文本仍保留着页面间共有的行，只按规则清洗的那个模型反而更好，3.21 对 3.27：它学会了那些 Cookie 提示。

**损失只有在同一份文本上才能比较。** 表中最低的数 2.67，属于会写菜单的那个模型。每次运行在训练时，也会在自己那种留出文本上测量损失。按这个数，原始页面的那次运行从第一次评估到最后一次都领先。单看这个数，原始页面会显得是最好的数据，其实只是菜单很容易预测。所以表格要有三列：第一列是网页原样的文本，另外两列是模型真正要用在上面的文本。

## 运行

```sh
uv run scripts/prepare_data.py                 # 下载爬取数据的 9 个文件，700 MB，并写出 data/web/
uv run scripts/train_tokenizer.py --data data/web/raw --out out/web/tokenizer.json
for v in raw rules clean; do
  uv run scripts/encode_data.py --data data/web/$v --tokenizer out/web/tokenizer.json
  uv run scripts/train.py --data data/web/$v --tokenizer out/web/tokenizer.json --out out/web-$v --steps 3000
done
mkdir -p data/web/stories && cp data/tinystories/valid.txt data/web/stories/   # 故事，供网页分词器编码
uv run scripts/encode_data.py --data data/web/stories --tokenizer out/web/tokenizer.json --splits valid
uv run scripts/cross_loss.py --models out/web-raw out/web-rules out/web-clean \
    --data data/web/raw data/web/rules data/web/clean data/web/stories \
    --tokenizer out/web/tokenizer.json --out runs/data/cross.json
```

每次训练用时 10 分钟。每次训练都把日志写到自己的 `out/` 目录下，三份日志已复制到 `runs/data/` 中。

## 练习

1. 把行规则放宽到三个词，或者去掉关于最后一个字符的那条规则。会多回来多少文本，是什么样的文本？在它上面训练的模型，在留出正文上会差多少？
2. 打印 `near_duplicates` 在阈值 0.8 下归为一对的二十对页面，再打印二十对在 0.6 下归为一对、在 0.8 下不归为一对的页面。你会把阈值设在哪里？
3. 分别在 16 个文件和 4 个文件上做数据准备。重复内容所占的比例怎样随样本大小变化？
4. 用在去重后的文本上训练的模型，给每个去重后的页面打分。读一读它认为最怪异的 50 个页面和最寻常的 50 个页面。CCNet 就按这样的分数过滤。你会切掉哪一端？
5. 把去重后的文本和 TinyStories 各取一半混合起来训练。与这篇笔记的模型和第 3 阶段的模型相比，每种留出损失怎样变化？
6. 改在去重后的文本上训练分词器，而不是在原始页面上。3,837 条合并规则中有多少条变了？在去重后的文本上训练的模型得到了多少收益？分词器不同时，要比较每字节比特数（bits per byte），即用损失除以一个 token 平均代表的字节数，`cross_loss.py` 会打印它。
7. 规则扔掉了那场比赛的价目表。写一条规则：一行的上下行都被保留时，这一行也保留。它还会放进来什么？

## 实践中

- **从 HTML 开始。** 这里用 WET 文件是为了方便。FineWeb 自己提取文本，用的工具 trafilatura 根据页面的结构找出主要内容。它也检验过 C4 关于行尾的规则：单独使用时，这一条的帮助比 C4 的其他规则都大，但删去了约 30% 的文本。FineWeb 改为删去整个页面，条件是页面上几乎没有哪一行以标点结尾。
- **用分类器判断语言和质量。** 分类器是把文本分成几类的小模型。判断语言常用 fastText，它足够确定时才保留页面；这篇笔记则直接采用了爬取数据自带的标签。判断质量时，许多数据管道还会加上在好文本和坏文本的样例上训练的分类器，或者语言模型给出的分数。
- **过滤规则用训练来检验。** 过滤规则有没有帮助，要测量才知道，许多听起来合理的规则并没有帮助。FineWeb 检验了自己设计的 16 条，只留下三条。FineWeb 和 DataComp-LM 固定模型和训练，只改变数据，上面的表格就是在小规模上这样做的。
- **找重复内容是代价最高的一步。** 规则一次只看一个页面，可以在数千个文件上并行运行。找重复内容则要把每个页面和其他所有页面比较，所以要借助签名和分段来做。该去掉多少，还没有定论。FineWeb 在所有各次爬取之间一次性去重时，模型几乎没有因此变好；只在每次爬取内部去重时，模型明显变好。
- **语料是混合而成的。** 网页文本是来源之一，与之并列的还有书籍、代码、论文和对话。每种来源放多少，要经过选择，The Pile 就是这样做的。一种来源还带着它的许可证和作者的意愿。例如，网站如果在 `robots.txt` 文件中要求不被爬取，Common Crawl 就会跳过它。
- **数量级。** 这篇笔记从 14 亿个字符中留下了 1.54 亿个。Common Crawl 的一次爬取有 90,000 个这样的文件，由多次爬取做成的语料以万亿个 token 计。规则是同一类的。

## 参考文献

- Raffel 等（2019），《[Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)》。T5，以及随它发布的 C4：用针对行和页面的规则清洗过的 Common Crawl。
- Rae 等（2021），《[Scaling Language Models: Methods, Analysis & Insights from Training Gopher](https://arxiv.org/abs/2112.11446)》。MassiveText：这里用到的页面统计量，以及去掉完全重复和近似重复的做法。
- Penedo 等（2024），《[The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)》。一条从 Common Crawl 出发的数据管道，它的过滤规则是靠在输出上训练模型挑选出来的。
- Broder（1997），《[On the resemblance and containment of documents](https://doi.org/10.1109/SEQUEN.1997.666900)》。MinHash：用小签名估计两份文档的相似度。
- Wenzek 等（2019），《[CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/abs/1911.00359)》。在 Common Crawl 上去重、识别语言，并按语言模型的困惑度过滤。
- Lee 等（2021），《[Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)》。常用语料中有多少是近似重复，以及去掉它们会带来什么变化。
- Gao 等（2020），《[The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027)》。由 22 种来源混合而成的语料，每种来源的比重都经过选择。
- Soldaini 等（2024），《[Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research](https://arxiv.org/abs/2402.00159)》。一条有文档说明的数据管道及其工具，记录了每一步删去了什么。
- Li 等（2024），《[DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794)》。数据筛选（data curation）的基准：模型和训练固定，只改变数据。
- [Common Crawl](https://commoncrawl.org/)。对网络的公开爬取，这些语料和这篇笔记的样本都从它出发。
