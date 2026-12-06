# 3b. 清洗网页数据

代码：[`minllm/prepare.py`](../../minllm/prepare.py) · 脚本：[`scripts/prepare_data.py`](../../scripts/prepare_data.py)、[`scripts/cross_loss.py`](../../scripts/cross_loss.py) · 测试：[`tests/test_prepare.py`](../../tests/test_prepare.py) · 日志：[`runs/data/`](../../runs/data/)

这是[第 3 阶段](03-pretraining.md)的支线，不是流水线的一步。第 3 阶段在 TinyStories 上训练，这份语料写出来就是干净的：每个文件都是英文，每一行都是句子，没有哪个故事出现两次。用网上的文本训练模型的人，谁也不是从这样的起点出发的。按做这项工作的人自己的说法，预训练的大部分工作在于把爬虫收集来的东西变成值得训练的文本。

这篇笔记在真实数据的一小部分上做这件事：Common Crawl（对网络的公开爬取）的八个文件，共 200,000 个页面。它原样使用第 1 阶段和第 3 阶段的代码，只是换了文本：用第 1 阶段的脚本训练一个新的分词器，再用第 3 阶段的训练循环训练模型。

## 爬取的数据是什么样子

Common Crawl 把一次爬取分成许多文件发布，每个文件约 25,000 个页面。其中一种格式叫 WET，已经去掉了 HTML：每个页面有几行头信息，然后是浏览器会显示的文本，一行一行排下来。下面是第一个文件中一个页面的开头，这是一场滑雪、自行车和划艇比赛的报名页：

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

这样的行还有十四行，然后才出现第一个句子 `"Participation is capped at 200 registrants."`。页面的文本，大部分是围在内容四周的东西：菜单、按钮、指向其他页面的链接、页脚。同一个文件里的其他页面，有一家商店的商品列表，有一份被爬取数据当成英文的西班牙语图书馆目录，还有一所舞蹈学校的网站，被人接管后拿来给赌博做广告。

`prepare.pages` 读取这样的文件。之后的各步都是规则，每条规则都见于已经发表的数据管道：T5 论文的语料 C4（Raffel 等，2019），Gopher 的语料 MassiveText（Rae 等，2021），以及 FineWeb（Penedo 等，2024）。

## 规则

**1. 语言。** 爬取数据为每个页面列出了检测到的语言。只有第一语言是英文的页面才进入下一步，按页面数算和按文本量算，都是 44%。

**2. 正文行。** 一行至少有五个词，并以句号、问号、感叹号或右引号结尾，`prepare.prose` 才保留它。这是 C4 的规则，菜单就是靠它去掉的：菜单项很短，结尾什么标点也没有。这条规则很粗糙。在那场比赛的页面上，它保留了八个句子，去掉了 23 行菜单，同时也去掉了说明参赛费用的两行，因为价目表的结尾没有句号。它保留了 Cookie 提示，因为它是合格的句子。英文文本经过这一步，剩下 31%。

**3. 页面规则。** 页面的正文只要不满足下面任何一条，`prepare.verdict` 就删去这个页面。这些规则来自 MassiveText，按下表的顺序检查：

| 删去的原因 | 条件 | 页面数 |
|---|---|---|
| 太短 | 正文不到 50 个词 | 32,379 |
| 不是英文 | *the*、*be*、*to*、*of*、*and*、*that*、*have*、*with* 这几个词中出现的不到 2 个，或者超过十分之一的字母不是普通的 ASCII 字母（带重音符号的字母也算在内） | 1,172 |
| 不像文字 | 含有字母的词不到 80%，或者平均词长不在 3 到 10 之间 | 624 |
| 符号过多 | 每十个词中，`#` 或 `...` 多于一个 | 90 |
| 自身重复 | 超过 30% 的行在页面中出现不止一次 | 2,554 |

被删去的页面，大多是因为太短：经过行规则之后，商品页面或链接页面已经没有正文了。表中第二条规则抓住的，是爬取数据的语言标签漏掉的页面。

**4. 地址。** `prepare.scrub` 像 FineWeb 那样，把电子邮件地址和 IP 地址换成占位符，这样模型就学不会背出它们。这份样本中共有 3,575 个。

**5. 重复内容。** 分三种，每种各需一种方法。

- *同一个页面出现两次。* `prepare.digest` 对页面的文本计算哈希，计算前忽略大小写和空白。有 1,480 个页面与它之前的某个页面完全重复。
- *几乎相同的页面。* 两个页面只差一个日期或一个名字，哈希值就不同了。`prepare.MinHash` 给每个页面一个由 128 个数组成的签名（signature），使两个签名中取值相同的数所占的比例，能够估计两个页面共有的五词串（five-word runs，即 shingles）所占的比例。51,052 个签名两两比较，要比较 13 亿次。`prepare.near_duplicates` 把每个签名切成 16 段（band），只比较至少有一整段完全一致的页面；相似度为 80% 的两个页面，有 95% 的概率满足这一条件。有 1,149 个页面是近似重复。
- *许多页面上的同一行。* 两个页面都以同一句关于 Cookie 的话结尾，并不因此就算作重复。`prepare.repeated_lines` 找出超过两个页面共有的行，这里有 8,252 行，并把它们从所有页面中删去。`"Save my name, email, and website in this browser for the next time I comment."` 出现在 49,903 个页面中的 1,965 个上，`"Choosing a selection results in a full page refresh."` 出现在 1,503 个上。

![每一步之后剩下的字符数](figures/data-funnel.svg)

| 步骤 | 页面数 | 字符数 | 占爬取数据的比例 |
|---|---|---|---|
| 爬取数据的 8 个文件 | 201,520 | 1,434M | 100% |
| 标为英文的页面 | 89,351 | 630M | 43.9% |
| 其中的正文行 | 89,351 | 196M | 13.7% |
| 通过规则的页面 | 52,532 | 170M | 11.9% |
| 去掉完全重复 | 51,052 | 167M | 11.7% |
| 去掉近似重复 | 49,903 | 163M | 11.4% |
| 去掉页面间共有的行 | 47,386 | 154M | 10.7% |

爬取的数据剩下十分之一。几乎全部削减都出自两步：语言，以及行规则；单是行规则就删去了英文文本的三分之二。重复内容占规则放行部分的 10%，而样本取自 90,000 个文件中的八个。在整次爬取的规模上，这个比例要大得多，因为样本越大，页面的副本落在样本里的可能性就越大。

## 清洗有用吗

上面的规则听起来都有道理，但有道理不等于测量过。FineWeb 决定保留还是去掉每个过滤规则，办法是在过滤后剩下的文本上训练一个模型，再考察这个模型。这里也可以这样做，用时半小时。

从同样的八个文件得到三个版本的文本：

| 版本 | 内容 | token 数 |
|---|---|---|
| 原始页面 | 所有标为英文的页面，保持提取出来时的样子 | 249.0M |
| 按规则清洗的文本 | 正文行、通过规则的页面，地址已替换 | 53.9M |
| 同上，再去重 | 同样的文本，去掉全部三种重复内容 | 49.3M |

三个版本共用一个 4,096 个 token 的分词器，由第 1 阶段的代码在原始页面上训练。第 3 阶段的 14M 模型在每个版本上各训练 3,000 步，即 4900 万个 token，用时 10 分钟：去重后的文本恰好读一遍，原始页面读了五分之一。然后在三种留出文本上衡量每个模型：第九个文件的页面，保持爬取时的原样；同样的页面，经过清洗；以及 TinyStories 的验证集故事，它们是平实的英文，三个模型都没有见过。

![三个模型在三种留出文本上的损失](figures/data-loss.svg)

| 训练数据 | 留出页面，爬取原样 | 留出正文 | 儿童故事 |
|---|---|---|---|
| 原始页面 | 2.67 | 3.52 | 3.35 |
| 按规则清洗的文本 | 4.37 | 3.32 | 3.06 |
| 同上，再去重 | 4.24 | 3.30 | 3.03 |

**每个模型都最擅长它训练过的那种文本。** 用原始页面训练的模型预测原始页面，远比另外两个好，因为原始页面的大部分是菜单，而它学会了菜单。让它们续写 `"Once upon a time"`，训练 3,000 步之后，三个模型写出的是：

> **原始页面：** Once upon a time with this book, we'll get the help of the news,
> tips and feedback Skip to content Home About Us Our Team Contact Us
> Privacy Policy Terms and Conditions About Us Our Team Our Team Our Team
> Contact Us Privacy Policy Copyright © […]

> **去重后的文本：** Once upon a time, this is a chance to play the game. It’s an
> important aspect, that’s why it’s all, when you build a new sound, we have
> seen the ultimate goals. When you buy a pair, you’re using an online
> gaming platform that is the most effective way to play the game.

**在真正想要的文本上，清洗让损失降低 0.2 到 0.3。** 在留出正文上，用原始页面训练的模型损失为 3.52，在清洗过的两种文本上训练的模型为 3.32 和 3.30。在不属于任何版本的故事上，是 3.35 对 3.06 和 3.03。用原始页面训练的模型读过的 token 和另外两个一样多，而其中大部分花在了不是句子的行上。

**在这里，去掉重复内容带来的收益很小**：在正文上是 0.02，在故事上约 0.03，各来自一次运行，这样的差别处在一次运行能说明的边缘。重复内容占文本的十分之一。在仍保留着页面间共有行的留出文本上，用按规则清洗的文本训练的模型更好，3.21 对 3.27：它学会了那些 Cookie 提示。

**损失只有在同一份文本上才能比较。** 表中最低的数 2.67，属于会写菜单的那个模型。每次运行在训练时都在自己那种留出文本上监测损失，按这个数，原始页面的那次运行从第一次评估到最后一次都领先。单看这个数，原始页面会显得是最好的数据。菜单很容易预测。表格有三列，原因全在这里：第一列衡量的是网页本来的样子，另外两列衡量的是模型要拿来做的事。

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
4. 用在去重后的文本上训练的模型，给每个去重后的页面打分，读一读它认为最怪异的 50 个页面和最寻常的 50 个页面。CCNet 就按这样的分数过滤。你会切掉哪一端？
5. 把去重后的文本和 TinyStories 各取一半混合起来训练。与这篇笔记的模型和第 3 阶段的模型相比，每种留出损失怎样变化？
6. 改在去重后的文本上训练分词器，而不是在原始页面上。3,837 条合并规则中有多少条变了？用 `cross_loss.py` 以每字节比特数（bits per byte）衡量，在去重后的文本上训练的模型得到了多少收益？
7. 规则扔掉了那场比赛的价目表。写一条规则：一行的上下行都被保留时，这一行也保留。它还会放进来什么？

## 实践中

- **从 HTML 开始。** 这里用的 WET 文件是为了方便。讲究的数据管道从原始页面自己提取文本，所用的工具根据页面的结构找出主要内容（FineWeb 用 trafilatura），因此远没有那么需要关于行尾的规则。
- **语言和质量由分类器判断。** 语言由一个训练过的小模型（fastText）识别，并对它的信心（confidence）设一个阈值；这篇笔记则直接采用了爬取数据自带的标签。判断质量的规则正在让位于两种做法：在好文本和坏文本的样例上训练的分类器，以及语言模型给出的分数。
- **每个过滤规则都用训练来检验。** 过滤规则有没有帮助，是要靠实验回答的问题，有几条听起来合理的规则，后来发现有害。FineWeb 和 DataComp-LM 固定模型和训练，只改变数据，上面的表格就是在小规模上这样做的。
- **找重复内容是代价最高的一步。** 规则一次只看一个页面，可以在数千个文件上并行运行。找重复内容则要把每个页面和其他所有页面比较，所以要借助签名和分段来做，按每次爬取或每组网站分别进行。该去掉多少，本身也有争议：FineWeb 发现，在所有各次爬取之间一次性去重，让它的模型变差了。
- **语料是混合而成的。** 网页文本是来源之一，与之并列的还有书籍、代码、论文和对话；每种来源占多大比重，即数据配比（mixture），要经过选择，The Pile 就是这样做的。一种来源还带着它的许可证和作者的意愿，爬取时会遵守网站提出的不被爬取的要求。
- **数量级。** 这篇笔记从 14 亿个字符中留下了 1.54 亿个。Common Crawl 的一次爬取有 90,000 个这样的文件，由它做成的语料以万亿个 token 计。规则是一样的。

## 参考文献

- Raffel 等（2019），《[Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)》。T5，以及随它发布的 C4：用针对行和页面的规则清洗过的 Common Crawl。
- Rae 等（2021），《[Scaling Language Models: Methods, Analysis & Insights from Training Gopher](https://arxiv.org/abs/2112.11446)》。MassiveText：这里用到的页面统计量，以及去掉完全重复和近似重复的做法。
- Penedo 等（2024），《[The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)》。一条从 Common Crawl 出发的数据管道，其中每个过滤规则的去留，都靠在它的输出上训练模型来决定。
- Broder（1997），《[On the resemblance and containment of documents](https://doi.org/10.1109/SEQUEN.1997.666900)》。MinHash：用小签名估计两份文档的相似度。
- Wenzek 等（2019），《[CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/abs/1911.00359)》。在 Common Crawl 上去重、识别语言，并按语言模型的困惑度过滤。
- Lee 等（2021），《[Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)》。常用语料中有多少是近似重复，以及去掉它们会带来什么变化。
- Gao 等（2020），《[The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027)》。由 22 种来源混合而成的语料，每种来源的比重都经过选择。
- Soldaini 等（2024），《[Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research](https://arxiv.org/abs/2402.00159)》。一条有文档说明的数据管道及其工具，记录了每一步删去了什么。
- Li 等（2024），《[DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794)》。数据筛选（data curation）的基准：模型和训练固定，只改变数据。
- [Common Crawl](https://commoncrawl.org/)。对网络的公开爬取，这些语料和这篇笔记的样本都从它出发。
