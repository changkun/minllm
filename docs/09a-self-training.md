# 9a. Self-training

Code: [`minllm/selftrain.py`](../minllm/selftrain.py),
[`minllm/rl.py`](../minllm/rl.py) ·
Script: [`scripts/self_train.py`](../scripts/self_train.py) ·
Tests: [`tests/test_selftrain.py`](../tests/test_selftrain.py) ·
Logs: [`runs/self/`](../runs/self/)

This is a side topic of [stage 9](09-rlvr.md), not a step of the pipeline.
Let a model answer many problems, keep the answers that are right, and
fine-tune the model on them as if they were data. Then let the new model
answer again. This loop is called self-training. It is simpler than GRPO,
the reinforcement learning of stage 9, which also learns from the wrong
answers. Below, self-training works for the story model and does nothing for
the math problems. The note measures both and explains the difference.

The idea has several names. STaR (Zelikman et al., 2022) uses it for language
models that write out their reasoning. Llama 2 (Touvron et al., 2023) calls it
rejection sampling fine-tuning. There a reward model, trained on people's
preferences, picks the replies. The first rounds of Llama 2's RLHF used
nothing else, and PPO was added later. In game playing it is called expert
iteration.

## The loop

One round of `scripts/self_train.py`, shortened:

```python
prompts, replies, texts = rl.rollout(model, tok, conversations, samples, max_new_tokens)   # 1. answer
scores = [score(example, text) for example, text in ...]                                   # 2. verify
kept = selftrain.keep(texts, scores, finished, samples, per_prompt=2)                      # 3. keep what is right
x, y, _ = rl.batch(prompts[kept], replies[kept], device)                                   # 4. fine-tune on it
loss = F.cross_entropy(rl.target_logits(model, x, y), y[y != -100])
```

Steps 1 and 2 are stage 9's: sample replies, and check them with the
verifier, the program that scores a reply. Step 3 keeps the best, as stage 8
did with a reward model. Step 4 is the loss of stage 6, on the model's own
replies. Whoever can fine-tune a model and check an answer can run this.

`selftrain.keep` is strict about what counts as right. A reply is kept only
if the model ended it and its score is 1: all requested words used, or the
right number. At most two different replies to a prompt are kept, so that
easy prompts do not crowd out the rest.

Two things differ from GRPO:

- **What it learns from.** GRPO uses every reply. Those better than the
  others to the same prompt become more likely, and the worse ones less
  likely. Self-training uses only the right replies, all with the same
  weight, and throws the rest away.
- **How far it moves.** The model is trained on text that it has just
  written itself. That keeps it close to how it writes already. GRPO needed a
  KL penalty for that, a cost for moving away from the starting model.

Both share a limit: a problem that every reply gets wrong teaches neither of
them anything.

## The story model

This note continues from two models of [stage 6](06-finetuning.md):
`out/sft-words` here, and `out/sft-gsm8k-lora` for the math problems. The
comparisons also need stage 9's models and stage 7's evaluations.

```sh
uv run scripts/self_train.py --task words      # 6 rounds of 1,600 prompts x 4 stories, 13 minutes
uv run scripts/evaluate.py --model out/self-words --task words
uv run scripts/evaluate.py --model out/self-words --task taste --temperature 1
uv run scripts/analyze_stories.py --models sft-words,grpo-words,grpo-words-kl,self-words --out runs/self/stories.json
```

The start is the fine-tuned story model of stage 6, which uses 40% of the
words it is asked for. The run samples 38,400 stories in all. GRPO had the
same start and the same number of stories in stage 9, so the two can be
compared.

A story is right if it uses every requested word and ends. The held-out score
is the share of requested words used, on prompts that are never trained on.
Each row of the table is one round, and row 0 is the start:

![Held-out score against replies sampled, for self-training and for GRPO, on both tasks](figures/self-rounds.svg)

| Round | Stories right, of 6,400 | Prompts with a right story | Kept | Held-out score |
|---|---|---|---|---|
| 0 | | | | 37.4% |
| 1 | 12.7% | 32.0% | 729 | 48.5% |
| 2 | 20.5% | 44.1% | 1,072 | 53.7% |
| 3 | 26.0% | 51.9% | 1,305 | 56.5% |
| 4 | 31.3% | 59.2% | 1,537 | 59.7% |
| 5 | 34.8% | 62.9% | 1,665 | 62.5% |
| 6 | 39.0% | 67.5% | 1,826 | 64.7% |

**It works, but more slowly than GRPO.** On the 1,000 test prompts the model
goes from 39.6% to 68.7%, a gain of 29.1 points with an interval of 26.5 to
31.7. GRPO reached 93.6% from the same number of stories. Each round leaves a
better model, which writes more right stories, so the next round has more to
learn from. Still the gains shrink: 11 points, then 5, then 3, 3, 3 and 2.

**It uses little of what it samples.** In the first round 729 of 6,400
stories are kept. A story that used two of its three words is thrown away
with those that used none. GRPO learns from that story as well, because it
did better or worse than the rest of its group.

**It does not game the check.** The next table measures 1,000 sampled stories
of each model, as in stage 9. Strangeness is the loss that the pretrained
story model assigns to them:

![Requested words used, stories cut off and strangeness for the start, GRPO, GRPO with a KL penalty and self-training](figures/self-stories.svg)

| 1,000 sampled stories | Requested words used | Stories cut off | Strangeness |
|---|---|---|---|
| Fine-tuned, the start | 25% | 2% | 1.55 |
| GRPO | 96% | 77% | 3.15 |
| GRPO through LoRA with a KL penalty | 65% | 3% | 1.70 |
| Self-training | 63% | 2% | 1.86 |

GRPO won its score by repeating words until the token limit, and needed a KL
penalty to keep writing stories. Self-training has no penalty and ends level
with that penalized run: 68.7% against 70.2% on the test prompts, a
difference within noise. Its stories end. The pretrained model finds them a
little stranger than those of the penalized run and far less strange than
those of plain GRPO. Asked for *mole* and *protect*:

> Once upon a time, there was a little mole named Tim. Tim lived in a small
> hole in the ground. He had a friend named Sam. Sam was a strong mole. They
> liked to play together in the sun. One day, Tim was playing with his
> friend, Sam. […] Tim said, "Sam, I protect you. I protect you from being
> strong and brave." Sam was happy to hear this.

A likely reason is what each method trains on. GRPO pushes towards whatever
scored higher, further with every step, and so it arrived at text that no
story model would write. Self-training only makes whole stories likelier that
the model has already written. The strangeness still rises, from 1.55 to 1.86
in six rounds. Exercise 4 follows it further.

## The 0.5B model on GSM8K

```sh
uv run scripts/self_train.py --task gsm8k     # 2 rounds of 480 problems x 8 replies, 40 minutes
uv run scripts/evaluate.py --model out/self-gsm8k --task gsm8k
```

The start is again GRPO's: the 0.5B model that stage 6 fine-tuned on the
solutions of GSM8K, a set of school math problems. It solves 36.6% of the
test problems. One round samples 3,840 replies, as many as GRPO's whole run,
and there are two rounds. The held-out score is the share of 200 problems
solved that are never trained on:

| Round | Replies right, of 3,840 | Problems with a right reply | Kept | Held-out score |
|---|---|---|---|---|
| 0 | | | | 46.5% |
| 1 | 32.9% | 72.3% | 611 | 42.5% |
| 2 | 34.2% | 72.7% | 627 | 45.5% |

![GSM8K test problems solved by the published model, the fine-tuned one, after GRPO and after self-training](figures/self-gsm8k.svg)

```
out/sft-gsm8k-lora             36.6% ± 2.6%
out/self-gsm8k                 35.4% ± 2.6%
difference -1.2%, 95% interval -3.7% to +1.1%: within noise
```

**Here it does nothing.** The two rounds took 40 minutes and twice the
replies of GRPO, and the model solves about as many test problems as before.
GRPO gained 5.9 points with half the replies. It ends 7.1 points ahead of
self-training, with an interval of 4.5 to 9.9. The share of sampled replies
that are right hardly moves, from 32.9% to 34.2%. Under GRPO it rose from 31%
to 57%. The held-out score falls and comes back, and 200 problems are too few
to read anything into that.

This is the result of one setting. The rounds were 77 and 79 steps at a
learning rate of 1e-4, half of what stage 6 used, and neither was tuned. A
larger step, more rounds, or STaR's way of retraining from the start might
do better.

**Why the tasks differ.** A right story differs from a wrong one in the same
way for every prompt: it takes its words from the instruction. Imitating
right stories teaches that. A right and a wrong solution to a math problem
look alike. They have the same form, about the same length and the same kind
of steps. They part at one or two numbers, for reasons that differ from
problem to problem. So fine-tuning on the right solutions mostly teaches the
model what it does already. Its loss on the kept replies averages 0.44 over
the first round, well below the 0.59 it has on GSM8K's own solutions.

GRPO compares. Its advantage is a reply's reward minus the mean of its group,
so what the right and the wrong replies have in common largely cancels out.
What is left points to where they differ. Self-training makes all of a kept
reply likelier, and most of that reply was fine before.

## Exercises

1. STaR starts every round from the starting model again and fine-tunes it
   on the replies kept in that round. This script continues with the model of
   the last round. Change it. Which gets further in six rounds on the words
   task?
2. Run the words task with `--samples 2 --prompts 3200` and with
   `--samples 16 --prompts 400`. The number of stories stays the same. What
   happens to the share of prompts with a right story, and to the score?
3. Run with `--per-prompt 1` and with `--per-prompt 4`. Do the prompts that
   the model finds easy crowd out the others?
4. Run 20 rounds on the words task, then sample stories from the result
   (`evaluate.py --task taste --temperature 1`) and measure them with
   `analyze_stories.py`. Does the score flatten, and where is the
   strangeness by then?
5. Keep the stories that use at least half of their words as well. Does the
   model learn faster, or only less exactly?
6. Start from the 0.5B model as published, with fresh adapters:
   `--task gsm8k --model qwen --lora 16 --max-new-tokens 512`. It writes its
   right solutions in its own long style. Does it get above its 46.8%?
7. Run one round of self-training on GSM8K and then GRPO from the result
   (`grpo.py --task gsm8k --model out/self-gsm8k`). Llama 2 used this order,
   with PPO. Are the two together better than either alone, for the same
   number of replies?

## In practice

- **It is a good first thing to try.** It needs samples, a filter and
  fine-tuning, and no reinforcement learning code. The kept replies are a
  dataset. They can be read, cleaned, mixed with other data and reused.
- **The judge varies.** Here it is a program. For code it is a set of tests,
  and for mathematics the known answer, as in STaR. In RLHF it is a reward
  model, as in stage 8.
- **It has limits, and the rounds above show them.** It learns only from
  prompts it gets right at least once. It uses a small part of what it
  samples, and later rounds add less than the first. The stories also become
  more alike: 61% of the self-trained model's stories begin with the same
  six words, against 47% at the start.
- **Reinforcement learning does more with the same samples.** It learns from
  the wrong ones too and compares replies with each other. It can also reach
  replies that the model would not have written at the start. Stage 9 shows
  that this can improve the model and that it can lead to reward hacking.

## References

- Anthony, Tian and Barber (2017), [Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439). Expert iteration: a game-playing model searches for better moves and is trained to imitate them, again and again.
- Zelikman et al. (2022), [STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465). STaR: a language model fine-tuned on its own written reasoning where it led to right answers, round after round.
- Touvron et al. (2023), [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288). Rejection sampling fine-tuning in the post-training of Llama 2, with a reward model choosing the replies.
- Yuan et al. (2023), [Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825). Rejection sampling fine-tuning on math problems: the gain depends on how many distinct right solutions are kept.
- Gulcehre et al. (2023), [Reinforced Self-Training (ReST) for Language Modeling](https://arxiv.org/abs/2308.08998). The same loop in two steps: grow a dataset with replies of the model, then improve the model on the part that passes a filter.
