# 8. RLHF

Code: [`minllm/preferences.py`](../minllm/preferences.py),
[`minllm/reward.py`](../minllm/reward.py),
[`minllm/rl.py`](../minllm/rl.py) ·
Scripts: [`make_preferences.py`](../scripts/make_preferences.py),
[`label_preferences.py`](../scripts/label_preferences.py),
[`train_reward.py`](../scripts/train_reward.py),
[`best_of_n.py`](../scripts/best_of_n.py),
[`ppo.py`](../scripts/ppo.py),
[`dpo.py`](../scripts/dpo.py) ·
Tests: [`tests/test_preferences.py`](../tests/test_preferences.py),
[`tests/test_rl.py`](../tests/test_rl.py)

Fine-tuning needs examples of the right answer. For much of what people want
from a model there is no right answer to write down. Which of two stories is
nicer? Which reply is more helpful? People find it hard to say what makes one
better. Shown two candidates, they can still tell which one they prefer.

Reinforcement learning from human feedback (RLHF) builds on that. It collects
comparisons, fits a model of what the annotators prefer, and improves the
language model against it. The first widely used chat models were trained this
way. Here the stories of the 14M story model come to match an annotator's
taste, and one run shows what goes wrong when training follows the scores too
far. The order of this note follows Nathan Lambert's [RLHF
Book](https://rlhfbook.com/), which treats every step at length.

No step takes longer than seven minutes on a laptop.

![The RLHF pipeline: comparisons, a reward model, and three ways to a better story](figures/rlhf-pipeline.svg)

## Preferences, and a stand-in for the human

The data of RLHF is a list of comparisons: a prompt, two replies, and which
one an annotator preferred.

This repository cannot hire annotators, so `minllm/preferences.py` plays one.
It has a *taste*, a function that scores a story. It compares two stories by
their scores, and like a person it does not always decide the same way:

```python
p(prefers a over b) = sigmoid((taste(a) - taste(b)) / noise)
```

The sigmoid turns any number into a probability between 0 and 1. A large
difference in taste makes the choice nearly certain, and a small one makes it
close to a coin toss. This is the Bradley-Terry model of a comparison. The
simulated annotator likes stories that end happily, that have someone speak,
and that are short. It dislikes gloomy and unfinished ones.

The taste is hidden from every training step, and known to us. That is what a
simulated annotator is good for. With real annotators two questions can never
be checked fully. Did the reward model learn their preferences, or something
that goes along with them? Did the policy, the model being trained, get better
by their standard, or only by the reward model's? Here both can be measured,
and the results below do so.

`scripts/label_preferences.py` asks you instead: it shows two stories and
takes a keypress. The file it writes has the same format, and the rest of the
stage runs on it unchanged.

```sh
uv run scripts/make_preferences.py     # 4,000 comparisons from the simulated annotator
```

```
4000 comparisons written to data/preferences
mean taste of a story: +0.227; the annotator picked the story of higher taste in 82.4% of comparisons
```

The prompts are those of the words task, and the stories come from the
fine-tuned model of stage 6, two per prompt. In 18% of the comparisons the
annotator picked the story it likes less by its own taste. Real comparisons
are noisy too: the people who made the training data of InstructGPT agreed
with each other on about 73% of them (Ouyang et al., 2022).

## The reward model

A comparison says which of two replies is better. Training needs a score for
any reply, including ones nobody has compared. The reward model learns from
the comparisons to give such a score.

It is the transformer of stage 2 with a different last layer. It reads the
conversation, takes the vector of the final token, and maps it to one number,
the reward. It starts from the weights of the fine-tuned story model, which
already knows what a story is. `RewardModel` is a dozen lines.

The loss is the Bradley-Terry model again. If the annotator preferred reply
`a` over `b`, the reward model should give `a` the higher reward:

```python
loss = -log(sigmoid(reward(a) - reward(b)))
```

Only differences of rewards enter the loss, so a single reward means nothing
by itself. A reply with reward 3 is better than one with reward 2, and neither
has to be good.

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

(The four epochs of a later run of the same command, which wrote the same
lines, are saved in `runs/rlhf/reward-epochs.json`.)

![Reward against hidden taste for held-out stories, and agreement by number of comparisons](figures/rlhf-reward.svg)

On 500 held-out comparisons the reward model agrees with the annotator's
choice 77% of the time. The annotator agrees with its own taste only 82% of
the time, and no model can predict that noise. Compared with the taste itself,
the reward model is right in 84% of pairs. So from 3,500 noisy choices it
learned most of a function that it was never shown.

The figure and the output show two more things. The curve on the right has not
flattened: 250 comparisons give 68%, 1,000 give 75% and 3,500 give 84%, so
more would probably give more. And the reward model soon starts to learn the
training comparisons by heart, which is called overfitting. A third pass over
them raises the held-out loss from 0.49 to 0.65 and a fourth to 0.92. So
`train_reward.py` keeps the weights of the best epoch. The comparisons that
choose the epoch are the ones the numbers above are reported on, which makes
those numbers slightly too good.

## Three ways to better stories

### Rejection sampling

The simplest way needs no training: write several stories, score them with the
reward model, and keep the best. It is called rejection sampling, or best of
n.

```sh
uv run scripts/best_of_n.py
```

![Mean taste of the kept story, by the number of stories written](figures/rlhf-best-of-n.svg)

Each row is a number of stories written per prompt, with the mean taste of the
story that is kept:

| Stories written | The reward model picks | The annotator would pick |
|---|---|---|
| 1 | +0.23 | +0.23 |
| 2 | +0.60 | +0.65 |
| 4 | +0.86 | +0.94 |
| 8 | +1.08 | +1.19 |
| 16 | +1.21 | +1.32 |

A story of the fine-tuned model has a taste of +0.22 on average over all 4,800
written here, and +0.23 for the first of each prompt, the table's first row.
The reward model's favorite among eight has +1.08. The annotator, choosing
among the same eight by its own taste, would get +1.19. So the reward model
captures most of what there is to gain.

The price is in the first column: for a taste of +1.08, eight stories are
written for every one that is used.

### Policy gradient

Rejection sampling pays this price at every request. The alternative is to
change the model so that it writes the better story the first time. The
plainest way to do that is to fine-tune on the stories that were selected. The
side topic [9a](09a-self-training.md) does it, with a program as the judge.
This stage goes on with the policy gradient.

In the terms of reinforcement learning the language model is a *policy*: the
text so far is the state, and the next token is the action. `minllm/rl.py`
holds the loop. The model writes, its stories are scored, and the tokens of
well-scored stories are made more likely:

```python
loss = -mean(advantage * log p(token))
```

The *advantage* of a story is its reward minus the average reward of the
batch. It is positive for stories that did better than usual and negative for
the rest. The code also divides it by the standard deviation of the batch, so
that the size of a step does not depend on the scale of the rewards. The
gradient of this loss is the policy gradient, and this plain form of it is
called REINFORCE.

REINFORCE takes one step per batch of stories, and writing stories is the
expensive part. Proximal policy optimization (PPO) takes several. After the
first step the stories no longer come from the current model. PPO corrects for
that with the ratio of the new to the old probability of each token. It also
clips that ratio, which means it cuts off values outside a range, so that one
batch cannot move the model far:

```python
ratio = exp(log p(token) - log p_old(token))
loss = -mean(min(ratio * advantage, clip(ratio, 0.8, 1.2) * advantage))
```

`test_ppo_clipping_and_kl` checks both properties: at the first step the
gradient equals REINFORCE's, and a token that has already moved past the clip
gets no further push.

One more term is needed. The reward model is a small network trained on a few
thousand comparisons, and it is wrong in places. A policy that is optimized
hard enough finds those places. So the policy is held near the model it
started from. The loss gets a penalty on the KL divergence between the two, a
measure of how much their probabilities for the next token differ:

```python
loss = policy_loss + kl_coef * KL(policy || starting model)
```

```sh
uv run scripts/ppo.py                                # with the penalty
uv run scripts/ppo.py --kl 0 --out out/ppo-no-kl     # without
```

Each run has 60 iterations of 128 stories, with three passes over each batch,
and takes 7 minutes.

![Reward, taste, KL divergence and story length over training, with and without the KL penalty](figures/rlhf-ppo.svg)

With the penalty, the reward climbs and the annotator's taste climbs with it,
from +0.21 to +1.27. That is better than keeping the best of 16, and the model
writes only one story. Training never sees the taste. It rises because the
reward model learned it well enough to stand in for it.

Without the penalty, reward and taste are a little higher for most of the run.
A plot of the reward alone would call that the better run. The other panels
disagree. At the end the policy has moved six times as far from where it
started and is still moving away, and its stories are shorter, which the taste
rewards. The last section of this note measures what this did to the stories.

PPO usually trains a second network as well, a value function. It predicts
from every state how much reward is still to come, and its prediction replaces
the batch average. That matters when rewards arrive at different times. Here
every story gets one reward at its end, and the batch average is enough. The
book's chapter on policy gradients has the full form.

### Direct preference optimization

Direct preference optimization (DPO) skips the reward model and the sampling.
It trains the policy on the comparisons themselves. The preferred reply should
gain more probability, relative to the starting model, than the other one:

```python
gain(reply) = log p(reply) - log p_start(reply)
loss = -log(sigmoid(beta * (gain(preferred) - gain(other))))
```

The starting model has the same role here as in PPO's penalty. DPO is a
fine-tuning loop with a different loss, and one pass over the 3,500
comparisons takes 1.3 minutes.

```sh
uv run scripts/dpo.py
```

```
step    1 | loss 0.6931 | preferred reply gained more in 50% of pairs
step  100 | loss 0.6154 | preferred reply gained more in 69% of pairs
```

The lines are shortened: the script also prints how much each of the two
replies gained. The stories of the trained model have a taste of +1.06.

## Which one?

The taste is not the whole result. Three more things were measured on 1,000
stories sampled from each model, by `scripts/analyze_stories.py`. The first is
whether the stories still use the words they were asked for. The second is how
varied they are. The third is their *strangeness*, the loss that the
pretrained story model of stage 3 assigns to them. That model was not trained
on any of this, so stories that no longer read like stories get a high loss
from it.

```sh
for m in sft-words ppo ppo-no-kl dpo; do uv run scripts/evaluate.py --model out/$m --task taste --temperature 1; done   # 1,000 stories each
uv run scripts/analyze_stories.py
```

![Taste, requested words used and strangeness of the stories of each model](figures/rlhf-comparison.svg)

Each row is one model. The last column is the share of its stories that begin
with its most common first six words, so a lower number means more variety.

| | Taste | Requested words used | Strangeness | Stories with the same first six words |
|---|---|---|---|---|
| Fine-tuned, the start | +0.21 | 25% | 1.55 | 47% |
| PPO | +1.27 | 21% | 1.83 | 43% |
| PPO without KL | +1.35 | 5% | 2.99 | 54% |
| DPO | +1.06 | 21% | 1.53 | 28% |

**PPO without the penalty wins on taste and loses on everything else
measured.** It uses 5% of the requested words, where the model it started from
used 25%, so it no longer follows the instruction. More than half of its
stories begin "One day, a girl named Lily". And the pretrained model finds
them nearly twice as strange. One of them begins:

> One day, a girl named Lily found a deaf dog named Max. Lily and Max are
> friends." asked Lily, "Max, can I see your toy?" Lily said, "Yes, let's go
> find Max." As Lily and Max walked, she talked they could hear foot whistle! […]

The story has dialogue, it is short, and it ends with the two of them "very
happy", so it gets the highest score. The annotator's taste, as written in
`preferences.py`, does not ask for sense, and training optimizes only what is
measured. A real annotator would mark these stories down, but only in the next
round of comparisons, after the damage is done.

**The KL penalty prevents this.** It protects what the reward does not
mention: grammar, variety, the instruction. With it, PPO gets nearly the same
taste, and the stories change little. They use somewhat fewer of the requested
words and read slightly stranger.

**DPO gets most of the gain for a fraction of the cost.** It needs no reward
model and no sampling, and runs in little more than a minute. Its stories read
as much like stories as before, and are more varied. Its gain in taste is
smaller. The low cost is one reason why DPO became a common choice for
preference tuning.

**Rejection sampling changes no weights.** So it cannot damage the model, but
it is the only one of these methods that costs more at every request.

One limit applies to the whole stage. The taste here is a short program, so
"better by the annotator's standard" could be measured exactly. Outside a
simulation only the reward model's score is available. The run without the
penalty shows that this score alone is not enough.

## Exercises

1. Label 200 comparisons yourself with `scripts/label_preferences.py`, train a
   reward model on them (`--train data/preferences/human.jsonl`), and look at
   the stories it ranks highest and lowest. What did it learn about you?
2. Train reward models on 250, 1,000 and 3,500 comparisons (`--pairs`) and run
   PPO against each. Does a worse reward model give a worse policy, or one
   that fails in a different way?
3. Run PPO without the penalty for 200 iterations instead of 60. Does the
   taste keep rising? Does the strangeness?
4. Raise the annotator's noise in `preferences.prefer` until it agrees with
   its own taste in only 65% of comparisons. How many comparisons does the
   reward model need now?
5. Change `--beta` in DPO to 0.01 and to 1. Which one moves the policy
   further, and what happens to the strangeness of its stories?
6. Add a term to `taste` that marks down a story which does not use the
   requested words, collect new comparisons, and repeat the stage. Does PPO
   still lose the instruction?

## In practice

RLHF with a reward model and PPO, as described here, trained the first
generation of chat models. It is expensive to get right. Preference data has
to be bought, the reward model goes out of date as the policy improves, and
PPO has many settings that matter. DPO and similar methods are widely used
where comparisons can be collected once and reused, and `trl` provides DPO as
`DPOTrainer`.

Reward models remain in use. They filter or rank data and replies, and they
give the reward for a round of reinforcement learning after DPO. Qwen2.5's
chat models, the family of stage 5's model, were post-trained that way (Qwen
Team, 2024). The side topic [8a](08a-safety.md) measures one thing that this
training after pretraining put into stage 5's model: its refusals. It also
measures what fine-tuning does to them. The side topic [8b](08b-dpo.md) runs
DPO on the 0.5B model, with a program comparing its replies to math problems,
beside the reinforcement learning of stage 9.

Where a program can check the answer, none of this is needed. That is the
next stage.

## References

- Bradley and Terry (1952), [Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons](https://doi.org/10.2307/2334029), Biometrika 39(3/4). The model of pairwise comparisons behind the reward model's loss: a score for each item, and the chance of winning from the difference.
- Williams (1992), [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696), Machine Learning 8. The policy gradient, and the baseline that is subtracted from the reward.
- Christiano et al. (2017), [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741). Learning a reward model from human comparisons of pairs of behavior, and training a policy on it.
- Stiennon et al. (2020), [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325). The same for a language model: comparisons of summaries, a reward model, and PPO.
- Ouyang et al. (2022), [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). InstructGPT: the recipe in three steps, with the KL penalty towards the fine-tuned model.
- Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). PPO: several steps of gradient on one batch of samples, kept from going too far by a clipped objective.
- Rafailov et al. (2023), [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). DPO: the same objective reached without a reward model and without sampling.
- Touvron et al. (2023), [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288). How one open model family was post-trained: rounds of rejection sampling, then PPO.
- Qwen Team (2024), [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). The post-training of Qwen2.5's chat models, the family of stage 5's model: fine-tuning, DPO, then reinforcement learning against a reward model.
- Lambert (2025), [Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2504.12501). The RLHF Book, whose order of topics stages 6 to 9 follow.
