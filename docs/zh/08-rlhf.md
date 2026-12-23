# 8. RLHF

代码：[`minllm/preferences.py`](../../minllm/preferences.py)、[`minllm/reward.py`](../../minllm/reward.py)、[`minllm/rl.py`](../../minllm/rl.py) · 脚本：[`make_preferences.py`](../../scripts/make_preferences.py)、[`label_preferences.py`](../../scripts/label_preferences.py)、[`train_reward.py`](../../scripts/train_reward.py)、[`best_of_n.py`](../../scripts/best_of_n.py)、[`ppo.py`](../../scripts/ppo.py)、[`dpo.py`](../../scripts/dpo.py) · 测试：[`tests/test_preferences.py`](../../tests/test_preferences.py)、[`tests/test_rl.py`](../../tests/test_rl.py)

微调需要带标准答案的样本。可是人们想从模型那里得到的东西，很多都没有能写下来的标准答案。两个故事中哪个更好？哪个回答更有帮助？好在哪里，人们很难说清。但给他们看两个候选，他们能分辨出自己更喜欢哪一个。

基于人类反馈的强化学习（reinforcement learning from human feedback，RLHF）就建立在这一点上。它收集比较结果，拟合一个模型来刻画标注员偏好什么，再以这个模型为准改进语言模型。最早得到广泛使用的那批对话模型，就是这样训练的。在这里，14M 故事模型写的故事会变得合乎一位标注员的口味；其中有一次运行，让人看到一味追求分数会怎样。这篇笔记的顺序沿用 Nathan Lambert 的《[RLHF Book](https://rlhfbook.com/)》，那本书对每一步都有详尽的论述。

在一台笔记本电脑上，没有哪一步超过 7 分钟。

![RLHF 的流程：比较、奖励模型，以及得到更好的故事的三种方法](figures/rlhf-pipeline.svg)

## 偏好，以及代替人的标注员

RLHF 的数据是一串比较：一个提示词、两个回答，以及标注员更喜欢哪一个。

本仓库没法雇用标注员，于是由 `minllm/preferences.py` 扮演一个。它有一种**口味**，即给故事打分的函数。它按两个故事的得分来比较它们，而且和人一样，并不总是作出同样的决定：

```python
p(prefers a over b) = sigmoid((taste(a) - taste(b)) / noise)
```

其中的 sigmoid 函数把任何数变成 0 到 1 之间的概率。口味相差很大时，选择几乎是确定的；相差很小时，选择就接近抛硬币。这就是描述一次比较的 Bradley-Terry 模型。模拟标注员喜欢结局圆满、有人物说话、篇幅短的故事，不喜欢阴郁的和没写完的故事。

口味对训练的每一步都是隐藏的，我们却知道它。模拟标注员的用处正在于此。如果是真人标注员，有两个问题永远无法完全查清。奖励模型学到的是他们的偏好，还是某种与之相关的东西？正在训练的模型，也就是策略（policy），变好了是按他们的标准，还是只按奖励模型的标准？在这里两者都能测量，下面的结果就是这样做的。

`scripts/label_preferences.py` 则改为问你：它显示两个故事，等你按一个键。它写出的文件格式相同，这一阶段的其余部分不加改动就能在它上面运行。

```sh
uv run scripts/make_preferences.py     # 来自模拟标注员的 4,000 次比较
```

```
4000 comparisons written to data/preferences
mean taste of a story: +0.227; the annotator picked the story of higher taste in 82.4% of comparisons
```

提示词来自指定词任务，故事由第 6 阶段微调后的模型写出，每个提示词两个。在 18% 的比较中，标注员选中的是按它自己的口味更不喜欢的那个故事。真实的比较也有噪声：为 InstructGPT 制作训练数据的那些人，彼此之间大约有 73% 的时候一致（Ouyang 等，2022）。

## 奖励模型

一次比较只说明两个回答中哪个更好。训练则需要给任何回答打分，包括没有人比较过的回答。奖励模型从比较中学会给出这样的分数。

它就是第 2 阶段的 Transformer，只换了最后一层。它读入对话，取最后一个 token 的向量，把它映射成一个数，也就是奖励。它从微调后的故事模型的权重出发，这个模型已经知道故事是什么样的。`RewardModel` 一共十几行。

损失还是 Bradley-Terry 模型。如果标注员更喜欢回答 `a` 而不是 `b`，奖励模型就应当给 `a` 更高的奖励：

```python
loss = -log(sigmoid(reward(a) - reward(b)))
```

进入损失的只有奖励之差，所以单独一个奖励没有意义。奖励为 3 的回答比奖励为 2 的好，但两个都不一定算好。

```sh
uv run scripts/train_reward.py
```

```
before: loss 0.6931, which is ln 2: every comparison a coin toss
epoch 1: held-out loss 0.4917, agrees with the annotator 76.4%, with their taste 83.5%
epoch 2: held-out loss 0.4862, agrees with the annotator 77.4%, with their taste 83.5%
epoch 3: held-out loss 0.6508, agrees with the annotator 74.6%, with their taste 81.3%
epoch 4: held-out loss 0.9170, agrees with the annotator 73.8%, with their taste 79.1%
keeping epoch 2
```

（同一条命令后来又运行了一次，写出的各行与上面相同；那次运行训练了四遍（epoch），各遍的结果保存在 `runs/rlhf/reward-epochs.json` 中。）

![留出故事的奖励与隐藏的口味，以及与口味一致的比例随比较次数的变化](figures/rlhf-reward.svg)

在 500 次留出比较上，奖励模型有 77% 的时候与标注员的选择一致。标注员与它自己的口味也只有 82% 的时候一致，而这种噪声没有模型能预测。与口味本身相比，奖励模型在 84% 的故事对上是对的。所以，它从 3,500 个带噪声的选择中，学到了一个从未给它看过的函数的大部分。

从图和输出中还能看出两点。右图的曲线还没有变平：250 次比较得到 68%，1,000 次得到 75%，3,500 次得到 84%，比较再多，一致的比例大概还会更高。而且奖励模型很快就开始死记训练用的比较，这叫过拟合（overfitting）。在这些比较上训练第三遍，留出损失从 0.49 升到 0.65，第四遍升到 0.92。所以 `train_reward.py` 保留最好的那一遍的权重。用来选这一遍的比较，就是上面那些数所依据的比较，这让那些数看起来略好一些。

## 得到更好的故事的三种方法

### 拒绝采样

最简单的方法不需要训练：写几个故事，让奖励模型给它们打分，留下最好的那个。这叫拒绝采样（rejection sampling），也叫 best of n。

```sh
uv run scripts/best_of_n.py
```

![留下的故事的平均口味，按每个提示词写的故事数](figures/rlhf-best-of-n.svg)

每行是每个提示词写出的故事数，以及留下的故事的平均口味：

| 写出的故事数 | 奖励模型来挑 | 标注员来挑 |
|---|---|---|
| 1 | +0.23 | +0.23 |
| 2 | +0.60 | +0.65 |
| 4 | +0.86 | +0.94 |
| 8 | +1.08 | +1.19 |
| 16 | +1.21 | +1.32 |

微调后的模型在这里一共写了 4,800 个故事，平均口味为 +0.22；只取每个提示词的第一个故事，为 +0.23，也就是表的第一行。奖励模型从 8 个故事中挑出的那个，口味为 +1.08。标注员按自己的口味在同样 8 个中挑，会得到 +1.19。所以，能得到的提高，奖励模型拿到了大部分。

代价在第一列：要得到 +1.08 的口味，每用上 1 个故事，就要写出 8 个。

### 策略梯度

拒绝采样每处理一个请求都要付出这份代价。另一种办法是改变模型，让它第一次就写出更好的故事。最直接的做法是在被选中的故事上微调，支线 [9a](09a-self-training.md) 就是这样做的，由程序来当裁判。这一阶段接着讲策略梯度（policy gradient）。

用强化学习的话说，语言模型是一个**策略**：已有的文本是状态，下一个 token 是动作。`minllm/rl.py` 里是这个循环。模型写故事，故事得到分数，然后提高得分高的故事中各个 token 的概率：

```python
loss = -mean(advantage * log p(token))
```

一个故事的**优势**（advantage）是它的奖励减去这一批的平均奖励。比平常好的故事为正，其余为负。代码还把它除以这一批的标准差，这样一步的大小就与奖励的尺度无关。这个损失的梯度就是策略梯度，它的这种最朴素的形式叫作 REINFORCE。

REINFORCE 对每批故事只走一步，而写故事是代价高的部分。近端策略优化（proximal policy optimization，PPO）会走好几步。第一步之后，这些故事就不再出自当前的模型。PPO 用每个 token 的新旧概率之比来纠正这一点。它还对这个比率做裁剪，也就是把超出一定范围的值截掉，使一批数据不能把模型推得太远：

```python
ratio = exp(log p(token) - log p_old(token))
loss = -mean(min(ratio * advantage, clip(ratio, 0.8, 1.2) * advantage))
```

`test_ppo_clipping_and_kl` 检查这两个性质：第一步的梯度与 REINFORCE 的相同；一个 token 的比率已经越过裁剪的界限时，它就不会再被往前推。

损失中还要加一项。奖励模型是在几千次比较上训练的小网络，在一些地方是错的。对策略的优化足够强，它就会找到这些地方。所以要把策略拴在起点模型附近。办法是在损失里对两者之间的 KL 散度加一项惩罚；KL 散度衡量的是，两个模型给下一个 token 的概率相差多少：

```python
loss = policy_loss + kl_coef * KL(policy || starting model)
```

```sh
uv run scripts/ppo.py                                # 带惩罚
uv run scripts/ppo.py --kl 0 --out out/ppo-no-kl     # 不带惩罚
```

每次运行有 60 次迭代，每次 128 个故事，每批训练三遍，用时 7 分钟。

![带与不带 KL 惩罚时，训练过程中的奖励、口味、KL 散度与故事长度](figures/rlhf-ppo.svg)

带惩罚时，奖励上升，标注员的口味也随之上升，从 +0.21 升到 +1.27。这比从 16 个故事中留下最好的还要好，而这个模型只写一个故事。训练从未看到口味。口味之所以上升，是因为奖励模型把它学得足够好，足以代替它。

不带惩罚时，在运行的大部分时间里，奖励和口味都再高一点。只看奖励的曲线，会认为这是更好的一次运行。其他几个面板给出的结论却相反。到最后，策略离出发点的距离达到了带惩罚时的 6 倍，而且还在远离；它的故事也更短，而口味奖励短故事。这对故事造成了什么影响，这篇笔记的最后一节来测量。

PPO 通常还要训练第二个网络，即价值函数（value function）。它从每个状态预测之后还会得到多少奖励，用这个预测代替批内平均。奖励在不同时刻到来时，这一点很重要。这里每个故事只在结尾得到一个奖励，用批内平均就够了。《RLHF Book》讲策略梯度的那一章给出了完整的形式。

### 直接偏好优化

直接偏好优化（direct preference optimization，DPO）跳过奖励模型，也不采样。它直接在比较上训练策略。与起点模型相比，被偏好的回答增加的概率，应当比另一个回答增加得多：

```python
gain(reply) = log p(reply) - log p_start(reply)
loss = -log(sigmoid(beta * (gain(preferred) - gain(other))))
```

起点模型在这里的作用，与它在 PPO 的惩罚项中相同。DPO 就是换了一个损失的微调循环，在 3,500 次比较上训练一遍要 1.3 分钟。

```sh
uv run scripts/dpo.py
```

```
step    1 | loss 0.6931 | preferred reply gained more in 50% of pairs
step  100 | loss 0.6154 | preferred reply gained more in 69% of pairs
```

这里的输出有删节：脚本还会打印两个回答各增加了多少。训练后的模型写出的故事，口味为 +1.06。

## 选哪一种

口味并不是结果的全部。`scripts/analyze_stories.py` 在每个模型采样的 1,000 个故事上又测量了三项。第一项是故事是否还用上了指定词。第二项是故事彼此有多不同。第三项是它们的**怪异度**，即第 3 阶段的预训练故事模型给它们的损失。那个模型没有参与这里的任何训练，所以读起来已经不像故事的故事，在它那里损失就高。

```sh
for m in sft-words ppo ppo-no-kl dpo; do uv run scripts/evaluate.py --model out/$m --task taste --temperature 1; done   # 每个模型 1,000 个故事
uv run scripts/analyze_stories.py
```

![每个模型的故事的口味、指定词使用率与怪异度](figures/rlhf-comparison.svg)

每行是一个模型。最后一列是以该模型最常见的前六个词开头的故事所占的比例，所以数越小，故事越多样。

| | 口味 | 指定词使用率 | 怪异度 | 开头六个词相同的故事 |
|---|---|---|---|---|
| 微调后的起点模型 | +0.21 | 25% | 1.55 | 47% |
| PPO | +1.27 | 21% | 1.83 | 43% |
| 不带 KL 的 PPO | +1.35 | 5% | 2.99 | 54% |
| DPO | +1.06 | 21% | 1.53 | 28% |

**不带惩罚的 PPO 赢了口味，输了测量的其他各项。** 它只用上 5% 的指定词，而起点模型用上 25%，可见它不再遵循指令。它的故事有一半以上以 `"One day, a girl named Lily"` 开头。预训练模型给它们的怪异度，将近起点模型故事的 2 倍。其中一个这样开头：

> One day, a girl named Lily found a deaf dog named Max. Lily and Max are
> friends." asked Lily, "Max, can I see your toy?" Lily said, "Yes, let's go
> find Max." As Lily and Max walked, she talked they could hear foot whistle! […]

这个故事有对话，很短，结尾说两个朋友 `"very happy"`，所以拿到最高分。`preferences.py` 中写下的标注员口味并不要求故事讲得通，而训练只优化被测量的东西。真人标注员会给这些故事打低分，但要到下一轮比较时才会这样做，那时损害已经造成。

**KL 惩罚能防止这种情况。** 它保护的是奖励没有提到的东西：语法、多样性、指令。有了它，PPO 得到的口味几乎一样高，故事的变化却很小。用上的指定词略少一些，读起来稍怪一些。

**DPO 只花一小部分代价，就拿到了大部分提高。** 它不需要奖励模型，也不需要采样，一分多钟就能跑完。它的故事还像原来一样像故事，而且更多样。它在口味上的提高小一些。代价低，是 DPO 成为偏好调优常用选择的原因之一。

**拒绝采样不改变任何权重。** 所以它不会损坏模型，但也只有它每处理一个请求都要多花代价。

有一点局限适用于整个阶段。这里的口味是一段很短的程序，所以“按标注员的标准更好”可以精确测量。在模拟之外，手里只有奖励模型的分数。不带惩罚的那次运行表明，单凭这个分数是不够的。

## 练习

1. 用 `scripts/label_preferences.py` 亲自标注 200 次比较，在它们上面训练一个奖励模型（`--train data/preferences/human.jsonl`），看看它排得最高和最低的故事。它学到了你的什么？
2. 分别在 250、1,000 和 3,500 次比较上训练奖励模型（`--pairs`），再针对每一个运行 PPO。更差的奖励模型会给出更差的策略，还是给出一个以另一种方式失败的策略？
3. 不带惩罚运行 PPO 200 次迭代，而不是 60 次。口味会一直上升吗？怪异度呢？
4. 在 `preferences.prefer` 中加大标注员的噪声，直到它只在 65% 的比较中与自己的口味一致。现在奖励模型需要多少次比较？
5. 把 DPO 的 `--beta` 分别改成 0.01 和 1。哪一个让策略移动得更远？它的故事的怪异度会怎样？
6. 给 `taste` 加一项，对没有用上指定词的故事扣分，重新收集比较，再重复这一阶段。PPO 还会丢掉指令吗？

## 实践中

上面描述的 RLHF，即奖励模型加 PPO，训练出了第一代对话模型。要把它做好代价很高：偏好数据得花钱买，策略变好以后奖励模型会逐渐过时，PPO 又有许多要紧的设置。比较能收集一次、反复使用的地方，现在广泛使用 DPO 和与它相近的方法，`trl` 以 `DPOTrainer` 提供 DPO。

奖励模型仍在使用。它们用来筛选数据和回答，或给它们排序，也为 DPO 之后的一轮强化学习提供奖励。Qwen2.5 的对话模型，也就是第 5 阶段那个模型所属的系列，就是这样做后训练的（Qwen Team，2024）。预训练之后的这些训练，给第 5 阶段的模型带来了拒答（refusal），支线 [8a](08a-safety.md) 测量的就是它，以及微调对它有什么影响。支线 [8b](08b-dpo.md) 在 0.5B 模型上运行 DPO，由程序比较它对数学题的回答，并把结果与第 9 阶段的强化学习放在一起。

如果程序能检查答案，这些都不需要。那是下一阶段的内容。

## 参考文献

- Bradley 与 Terry（1952），《[Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons](https://doi.org/10.2307/2334029)》，Biometrika 39(3/4)。奖励模型的损失背后的成对比较模型：每一项有一个分数，获胜的概率由分数之差决定。
- Williams（1992），《[Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696)》，Machine Learning 8。策略梯度，以及从奖励中减去的基线（baseline）。
- Christiano 等（2017），《[Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)》。从人对两段行为的比较中学习奖励模型，并以它为准训练策略。
- Stiennon 等（2020），《[Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)》。把同样的做法用于语言模型：比较摘要、奖励模型，以及 PPO。
- Ouyang 等（2022），《[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)》。InstructGPT：分三步的配方，KL 惩罚把策略拉向微调后的模型。
- Schulman 等（2017），《[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)》。PPO：在一批样本上走几步梯度，用裁剪过的目标防止走得太远。
- Rafailov 等（2023），《[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)》。DPO：不用奖励模型、不用采样，就能达到同样的目标。
- Touvron 等（2023），《[Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)》。一个开放模型系列是怎样做后训练的：几轮拒绝采样，然后是 PPO。
- Qwen Team（2024），《[Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)》。Qwen2.5 对话模型的后训练，第 5 阶段的模型就属于这个系列：微调、DPO，然后是针对奖励模型的强化学习。
- Lambert（2025），《[Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2504.12501)》。即《RLHF Book》，第 6 至 9 阶段沿用它的主题顺序。
