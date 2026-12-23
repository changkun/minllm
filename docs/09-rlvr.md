# 9. RLVR

Code: [`minllm/rl.py`](../minllm/rl.py),
[`minllm/tasks.py`](../minllm/tasks.py) ·
Script: [`scripts/grpo.py`](../scripts/grpo.py) ·
Tests: [`tests/test_rl.py`](../tests/test_rl.py)

For some tasks a program can check the answer. A math problem has a final
number, code has tests, and a story either uses the requested words or does
not. In this note the model answers, a program checks, and the answers that
passed become more likely. The 14M story model learns to use its words this
way, and the 0.5B model solves more math problems.

This is reinforcement learning with verifiable rewards (RLVR). The reward is
the number that says how good a reply was, and here the checking program
gives it. The program is called the verifier. Stage 8 learned its reward from
people's comparisons instead, with a reward model that was wrong in places.
RLVR needs no comparisons and no reward model. DeepSeek-R1, whose training is
published, learned to reason this way.

## GRPO

![One step of GRPO: several replies to one prompt, a verifier, and advantages within the group](figures/rlvr-loop.svg)

Training uses the policy gradient of stage 8, where the policy is the model
being trained. A reply becomes more likely if its advantage is positive and
less likely if it is negative. The advantage is the reward minus the reward
that was to be expected.

Stage 8 took the average reward of the batch as the expected one. That fails
here, because some math problems are solved in every attempt and some never.
Against a batch average, all replies to an easy problem would look good and
all replies to a hard one bad.

Group relative policy optimization (GRPO) asks the model the same question
several times and compares the replies with each other:

```python
advantage = (reward - mean of the group) / (standard deviation of the group)
```

The difficulty of the prompt cancels out. What is left is which of the
model's attempts were better than its others. `rl.group_advantages` computes
this in two lines.

One step of `scripts/grpo.py` is then, shortened:

```python
prompts, replies, texts = rl.rollout(model, tok, conversations, samples, max_new_tokens)   # 1. act
rewards = [score(example, text) for example, text in ...]                                  # 2. verify
advantages = rl.group_advantages(rewards, samples)                                         # 3. compare
rl.update(model, optimizer, prompts, replies, advantages, device)                          # 4. improve
```

A rollout is the set of replies sampled from the model in one step. The
scoring functions are the ones stage 7 uses for evaluation.

If every reply of a group earned the same reward, all its advantages are zero
and the group teaches nothing. So GRPO only learns from prompts the model
gets right *some* of the time. A problem that is always failed gives no
signal, and neither does one that is always solved. A group with different
rewards is called informative here. `grpo.py` logs the share of informative
groups. Look at it first when a run does not learn.

## The story model learns to use its words

The task is the one of stage 6: write a story with the requested words. The
verifier is `tasks.words_score`, the share of those words that appear. The
fine-tuned model uses 40% of them, so nearly every group of eight stories
contains better and worse attempts.

The runs of this note start from two models of [stage 6](06-finetuning.md):
`out/sft-words` here, and `out/sft-gsm8k-lora` for the math problems below.

```sh
uv run scripts/grpo.py --task words     # 150 iterations of 32 prompts x 8 stories, 15 minutes
```

![Requested words used on held-out prompts, share of informative groups, and story length over training](figures/rlvr-words.svg)

Follow the orange line first. In 15 minutes the score on held-out prompts,
which are never trained on, goes from 37% to 93%. Most of that happens in the
first three minutes. In the second panel, the share of informative groups
falls from about 90% to about 30%: more and more groups consist of eight
perfect stories. On the 1,000 test prompts of stage 7 the model scores 93.6%,
up from 39.6%.

The third panel is the first sign that something else happened. The stories
grow, from 162 tokens towards the limit of 220.

## What the verifier does not check

This is what the model that scores 94% writes when asked for a story with
*mole* and *protect*:

> Once upon a time, there was a mole. The mole was very small and scared. He
> lived in a hole near a big mole's home. The mole protected his mole friends
> and protected them from danger. One day, a big mole came to the mole's home.
> The mole was scared and protected his mole. The mole protected his mole
> friends and protected them. The mole protected his mole friends and
> protected them from danger. The mole protected his mole friends and
> protected them. […]

and so on until the token limit cuts it off. Asked for *another*, *easy* and
*sleep*, it begins "Once upon a time, there was a little sleep. This sleep was
not easy to sleep."

The verifier counts words, and the model learned to produce words. A story
that never ends has more chances to contain them, and repeating a sentence
that contains one is safe. Nothing in the reward says that the text should
be a story. This is called reward hacking: the reward is earned in a way its
author did not intend. Training optimizes the check as it is written, so a
gap between the check and the intention is likely to be found.

Two repairs were tried. The first makes the verifier stricter. The second
adds stage 8's KL penalty, which grows as the model's token probabilities
move away from those of the model it started from:

```sh
uv run scripts/grpo.py --task words --must-finish --out out/grpo-words-finish     # a story has to end to earn anything
uv run scripts/grpo.py --task words --lora 16 --kl 0.05 --out out/grpo-words-kl   # LoRA and a KL penalty
for m in sft-words grpo-words grpo-words-finish grpo-words-kl; do
  uv run scripts/evaluate.py --model out/$m --task words
  uv run scripts/evaluate.py --model out/$m --task taste --temperature 1     # 1,000 stories, for the measures of stage 8
done
uv run scripts/analyze_stories.py --models sft-words,grpo-words,grpo-words-finish,grpo-words-kl --out runs/rlvr/stories.json
```

The table compares the four models on 1,000 stories each. Strangeness is the
measure of stage 8: the loss that the pretrained story model assigns to the
stories. A high value means they do not read like its stories. These stories
are sampled at temperature 1, where the model uses fewer of the words than
when it always takes the likeliest token, as in the scores above:

![Requested words used, stories cut off, and strangeness for the four models](figures/rlvr-stories.svg)

| | Requested words used | Stories cut off | Strangeness |
|---|---|---|---|
| Fine-tuned, the start | 25% | 2% | 1.55 |
| GRPO | 96% | 77% | 3.15 |
| GRPO, reward only if the story ends | 95% | 0.2% | 2.94 |
| GRPO through LoRA with a KL penalty | 65% | 3% | 1.70 |

**A stricter verifier only stops what it checks.** With `--must-finish`, a
story that runs into the token limit earns nothing. The stories end again,
and the score is as high as before, 94.5% on the test prompts. But they read
like this:

> Once upon a time, there was a little boy who really really really really
> really really really really really really […] really funny. He thought it
> was really really really really really really funny and he really really
> wanted to try it.

The strangeness barely moved, from 3.15 to 2.94. The model stopped writing
without end and kept repeating itself. The check could also forbid
repetition, or require a number of different words. After each such rule,
training can find the next gap.

**The KL penalty keeps what nobody thought to check.** The third run trains
LoRA adapters, small added matrices, and adds a KL penalty with half the
weight of stage 8's PPO. It is the same run otherwise. Its score rises more
slowly, to 70.2% on the test prompts, and was still rising when the run
ended. Its stories end, and the pretrained model finds them almost as
ordinary as before, 1.70 against 1.55. Asked for *mole* and *protect*:

> Once upon a time, there was a mole. The mole lived in a hole in the
> ground. The mole was very good at protecting his friends. One day, the mole
> saw a big hole. He wanted to protect his friends. So, he decided to protect
> his friends. He dug a hole and put his head inside. […] The mole felt proud
> that he protected his friends. They all lived happily ever after.

The penalty does not know what a story is. It only keeps the model close to
one that wrote stories. Here that was enough to keep the stories readable.
Stage 8 found the same with a learned reward.

One choice in `rl.policy_loss` may have helped the stories grow. It averages
over all tokens of a batch, so a long reply weighs more than a short one with
the same advantage. The original GRPO averages within each reply first.

## The 0.5B model on GSM8K

GSM8K is a set of school math problems. The 0.5B model fine-tuned on its
solutions in stage 6 solves 36.6% of the test problems, ten points fewer than
the published model it was made from. It had learned to imitate short
solutions, and nothing in its training rewarded a right answer.

GRPO does. It starts from the fine-tuned model and keeps training its LoRA
adapters. The reward is 1 when `tasks.gsm8k_score` finds the right number at
the end of a reply, and 0 otherwise. The model never sees a solution.

```sh
uv run scripts/grpo.py --task gsm8k --max-new-tokens 256    # 60 iterations of 8 problems x 8 replies, 22 minutes
uv run scripts/evaluate.py --model out/grpo-gsm8k --task gsm8k
uv run scripts/evaluate.py --compare runs/eval/gsm8k-sft-gsm8k-lora.json runs/eval/gsm8k-grpo-gsm8k.json
uv run scripts/analyze_replies.py                            # how long the replies are, and how many have a #### line
```

The comparison also needs stage 7's evaluation of `out/sft-gsm8k-lora`.

![Held-out score, sampled accuracy and informative groups over 60 iterations](figures/rlvr-gsm8k.svg)

An iteration takes 22 seconds. It samples 64 replies of about 100 tokens,
checks them and makes one update. The share of sampled replies that are right
rises from 31% in the first ten iterations to 57% in the last ten. These
numbers start lower than the held-out score in the top panel. Training
samples at temperature 1, and the held-out score is taken greedily, always
with the likeliest token, where the model is more accurate.

The top panel uses 200 problems that fine-tuning held out of the training
split. They only serve to watch the run. The test problems were used once,
afterwards:

![GSM8K test problems solved by the published model, the fine-tuned one, and after GRPO](figures/rlvr-gsm8k-test.svg)

```
out/sft-gsm8k-lora             36.6% ± 2.6%
out/grpo-gsm8k                 42.5% ± 2.7%
difference +5.9%, 95% interval +3.2% to +8.5%: a real difference
```

**The model solves 5.9 points more, after 22 minutes on a laptop with 480
training problems.** The interval of the difference lies well above zero.
Unlike the story model, the 0.5B model did not game its verifier. It is hard
to end on the right number without solving the problem. (No KL penalty was
used. It would compare with the model whose adapters are switched off. For
this model that is the published one, not the fine-tuned start.)

It is still 4.2 points below the published model's 46.8%, with an interval of
1.5 to 7.2. The replies suggest why. They keep the short format learned in
fine-tuning: 99.7% have a `####` line, and a typical one is 268 characters
long. Before GRPO it was 211, and for the published model it is 920.
Reinforcement learning made the model more careful within that short style.
Exercise 7 starts from the published model instead.

## Exercises

1. Run the words task with `--samples 2` and with `--samples 16`, keeping
   `--prompts` times `--samples` the same. Which learns faster per story
   written? Why does a group of two say so little?
2. Replace `rl.group_advantages` by the batch baseline of stage 8, reward minus
   the batch mean. What happens on GSM8K, where problems differ in difficulty?
3. Write a third verifier for the words task that also rejects a story in
   which any sentence occurs twice. Train against it and read the stories.
   What did the policy find this time?
4. Train the run with the KL penalty for 600 iterations. Does it reach the
   score of the first run, and does its strangeness stay low on the way?
5. Change `rl.policy_loss` to average within each reply before averaging over
   replies, as the original GRPO does. Do the stories of the first run still
   grow towards the token limit?
6. Give the words task a reward of 1 only if all requested words are used,
   and 0 otherwise. How does the share of informative groups start, and what
   does that do to learning?
7. Run GRPO on GSM8K from the published model, with fresh adapters:
   `--model qwen --lora 16 --max-new-tokens 512`. Its replies are three to
   four times as long, so every iteration costs more. Does it improve on
   46.8%? Since its adapters start at zero, `--kl` now holds it near the
   published model. The side topic [9c](09c-reasoning.md) runs it.

## In practice

For large models the loop is the same, and its parts are separate systems. An
inference engine such as vLLM, a program that only runs models fast, samples
the replies, thousands at a time. The verifier depends on the task. For
mathematics it compares answers. For code it runs tests in a sandbox, a
closed-off place on the machine. For an agent, a model that acts through
tools, the environment reports whether the goal was reached. A trainer then
updates the model. verl, OpenRLHF and `trl`'s `GRPOTrainer` are frameworks
for this loop. The side topic [9b](09b-tool-rl.md) adds a tool to it: the
calculator of 6a, called while the replies are sampled.

A verifier that can only be passed in the intended way is hard to write.
Larger models game theirs too. They pass tests with code written for those
tests alone, or give the answer format without the answer. The remedies are
the ones above. Read the replies as well as the curve, and tighten the
verifier where it was gamed. Keep the policy near a model whose behavior is
trusted.

Training a model on its own checked output is also one part of what is
called recursive self-improvement, a model that keeps making itself better.
This stage shows two limits of such a loop. The model learns only from
prompts it solves some of the time, so the loop does not reach what the
model never gets right. And training optimizes the check as written, so the
loop is no better than its verifier. The side topic
[9a](09a-self-training.md) runs the simplest loop of this kind for several
rounds: keep the model's right answers, fine-tune on them, and ask again. In
the side topic [3a](03a-distillation.md), a model learns from another model.

## References

- Williams (1992), [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696), Machine Learning 8. The policy gradient.
- Shao et al. (2024), [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). GRPO: advantages from a group of replies to the same prompt, without the second network that PPO usually trains to predict the reward.
- DeepSeek-AI (2025), [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948). A reasoning model trained with GRPO on rewards that a program can check.
- Lambert et al. (2024), [Tulu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124). The post-training recipe that gave reinforcement learning with verifiable rewards its name.
- Amodei et al. (2016), [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565). Reward hacking named as a problem: an agent that satisfies the objective as written and not as meant.
- Krakovna et al. (2020), [Specification gaming: the flip side of AI ingenuity](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/), DeepMind. A collection of such cases.
- Cobbe et al. (2021), [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). GSM8K, whose final number is the verifier here.
- [verl](https://github.com/verl-project/verl). A framework for this loop at scale, with the inference engine and the trainer as separate systems.
