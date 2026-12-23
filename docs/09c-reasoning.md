# 9c. Reasoning

Code: [`minllm/reasoning.py`](../minllm/reasoning.py) ·
Scripts: [`scripts/grpo.py`](../scripts/grpo.py),
[`scripts/test_time.py`](../scripts/test_time.py),
[`scripts/make_traces.py`](../scripts/make_traces.py),
[`scripts/finetune.py`](../scripts/finetune.py) (`--task gsm8k-traces`) ·
Tests: [`tests/test_reasoning.py`](../tests/test_reasoning.py) ·
Results: [`runs/reasoning/`](../runs/reasoning/)

This is a side topic of [stage 9](09-rlvr.md), not a step of the pipeline.
A reasoning model writes a long text of thinking before it answers: it works
in steps, checks itself and tries again. This text is called a chain of
thought. Such models appeared from late 2024 on, and they tend to be right
more often when they may think longer. DeepSeek-R1 was among the first whose
training was published. It was trained with GRPO, the reinforcement learning
of stage 9, which samples several replies to a problem and makes the right
ones more likely.

Stage 9 used GRPO on GSM8K, a set of school math problems, but did not get a
reasoning model. It started from a model fine-tuned to write short solutions
and allowed 256 tokens, and the replies stayed short. This note tries three
ways that are in use:

- **Reinforcement learning with room to think.** GRPO starts from the
  published model, which already writes its steps, with replies of up to 512
  tokens. This is exercise 7 of stage 9, and close to how DeepSeek-R1-Zero
  was trained, the version made with reinforcement learning alone.
- **More computation at the time of asking, without training.** One way is to
  sample several replies and take the most common answer. Another is to cut
  the thinking after a set number of tokens and ask for the answer there.
- **Imitating the thinking of a reasoning model.** A small reasoning model
  thinks through GSM8K's training problems. The 0.5B model is fine-tuned on
  the thinking that reached the right answer. The small DeepSeek-R1 models
  were made this way, which is called distillation.

Here the reinforcement learning gains little, and the imitation makes the
score worse. Taking the most common of several answers helps the most.

## Reinforcement learning with room to think

GRPO starts from the published model with fresh LoRA adapters, small added
matrices, of rank 16. A KL penalty of 0.05 keeps the model near the published
one. A reply may be up to 512 tokens long. The 120 iterations, each with 8
problems and 8 replies to each, took 9.4 hours beside two other runs on the
same GPU.

![Held-out score, tokens per sampled reply and replies that end, over 120 iterations, against stage 9's run](figures/reasoning-curves.svg)

**The replies did not grow longer.** The replies of DeepSeek-R1-Zero grew
longer over thousands of steps. Here the sampled replies stayed near 300
tokens: 312 in the first 20 iterations and 301 in the last 20. More of them
ended within the limit, 88% at first and 94% at the end. The held-out score,
on 200 problems that are never trained on, moved between 54.5% and 63.5%. It
started at 59.5% and ended at 61%. On the test set:

```
qwen                           46.8% ± 2.7%
out/grpo-qwen                  49.1% ± 2.7%
difference +2.3%, 95% interval +0.0% to +4.5%: within noise
```

**The gain of 2.3 points is at the edge of noise.** Its interval starts at
zero. Stage 9's run, from the fine-tuned model ten points lower, gained 5.9.
Of the replies to the test problems, 41 ran into the limit, against 55 of the
published model's. The interval also leaves out one source of noise, how the
problems are grouped into batches. That alone moved the published model's
score on the first 500 problems by 2 points. The last paragraph before the
commands explains it.

## More computation when asked

On the first 500 test problems, both models wrote 16 replies to every problem
at temperature 1. They also wrote one greedy reply, which always takes the
likeliest token. That reply was then cut after a budget of tokens, and the
model was asked for the answer there. The figure also shows the student of
the next section, with 8 samples.

![Votes over samples and thinking cut at budgets, for every model of this note](figures/reasoning-test-time.svg)

**Votes help.** Taking the most common of 16 sampled answers is a vote. It is
right 56.4% of the time for the published model and 61.8% after GRPO. That is
about 10 and 15 points above their greedy replies, at 46.6% and 47.0%. A
single sampled reply is right 33.4% of the time before GRPO and 41.9% after.
So GRPO improved the samples much more than the greedy reply. At least one of
the 16 answers is right for 77.8% and 83.8% of the problems, more often than
the vote finds it.

**Cutting these two models short does not help.** They do not write their
thinking apart from their answer. Their replies are about 290 tokens long, so
a cut falls in the middle of a solution. Cut at 128 tokens, they are right
4.6% and 4.4% of the time. At 256 tokens it is 36.2% for both.

## The thinking of a reasoning model, imitated

The model that is imitated is called the teacher, and the one that learns
from it the student. The teacher is DeepSeek-R1-Distill-Qwen-1.5B. It wrote
one reply to each of 960 training problems, at temperature 0.6 and with up to
2,048 tokens. This took 258 minutes beside the other runs. It was right on
77.4%. Its replies were 1,395 tokens long on average, and 76.5% of them ended
within the limit.

701 replies finished their thinking, ended and were right. They are called
traces here. The student, the 0.5B model, was fine-tuned on 601 of them. All
weights were trained, for two passes, in 56 minutes. The loss on the other
100 traces fell from 0.997 to 0.524.

![How the replies of each model ended: right, wrong, or cut off at the limit, in a loop or not](figures/reasoning-replies.svg)

```
qwen                           46.8% ± 2.7%
out/sft-gsm8k-traces           36.2% ± 2.6%
difference -10.5%, 95% interval -13.4% to -7.8%: a real difference
```

**The student thinks like the teacher but often does not stop.** It may write
2,560 tokens. Of its 1,319 replies, 474 ran into that limit, and 448 of those
were in a loop, meaning that their last 200 characters had appeared before.
The first of them works out how much feed Wendi's chickens need. It writes
"So, the answer should be 20 cups.", which is right. Then it writes "But hold
on, the question says", reads the question again and works it out again,
until the limit.

The teacher ran into its limit on 57 of the first 192 test problems, and
never in a loop. On those 192 problems the teacher solves 69.8%, the
published 0.5B model 45.8% and the student 35.4%. Of the student's replies
that ended, 53.3% are right. For the published model it is 48.7%, though
these are not the same problems. So 601 traces taught the 0.5B model the form
of long thinking, but not when to stop. DeepSeek-R1's authors used 800,000
samples, and their smallest student has 1.5B parameters.

**Cutting the loops short helps a little, and votes help more.** On the first
500 test problems, the student's greedy replies are right 37.8% of the time
and are 1,570 tokens long on average. In the table, each row is one way to
get an answer from the student, with the share of these problems it gets
right:

| How the student answers | Right |
|---|---|
| greedy, up to 2,560 tokens | 37.8% |
| greedy, thinking cut at 2,048 tokens | 40.6% |
| greedy, thinking cut at 1,024 tokens | 36.6% |
| greedy, thinking cut at 512 tokens | 19.8% |
| one sampled reply | 25.9% |
| the most common answer of 8 samples | 42.6% |

The cut at 2,048 tokens ended 194 replies. 25 of them were then right, where
11 were right when they ran on to 2,560. The cut at 1,024 leaves 922 tokens
of thinking on average. The sampled replies are 1,904 tokens long on average.
For the published model, one sample is right 33.4% of the time and the vote
of 8 is right 49.9%. Its greedy reply is right 46.6% of the time with a fifth
of the student's tokens, and no row of the table reaches that.

**A greedy reply depends on its batch.** Stage 7's evaluation wrote greedy
replies to the same 500 problems, but among all 1,319 and so in other
batches. The two runs disagree on whether a problem is solved for 46 problems
of the published model, 35 after GRPO and 125 of the student. The student
solves 35.2% there and 37.8% here. In another batch the same numbers are
added in another order, and 16-bit floats round differently. That can decide
between two tokens that are almost equally likely, and a long reply has more
such places. The cut at 2,048 tokens is compared within one run, on the same
replies.

## Run it

The first command downloads the teacher, which has the MIT license. It uses
Qwen's vocabulary with chat markers of its own, and the same model code loads
it.

```sh
uv run python -c "from minllm import pretrained; pretrained.download('data/r1-distill-qwen-1.5b', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', files=['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'])"   # the teacher, 3.5 GB
uv run scripts/grpo.py --task gsm8k --model qwen --lora 16 --max-new-tokens 512 --kl 0.05 --iterations 120 --out out/grpo-qwen
uv run scripts/evaluate.py --model out/grpo-qwen --task gsm8k
uv run scripts/evaluate.py --compare runs/eval/gsm8k-qwen.json runs/eval/gsm8k-grpo-qwen.json
uv run scripts/test_time.py --model qwen
uv run scripts/test_time.py --model out/grpo-qwen
uv run scripts/make_traces.py --n 960                               # the teacher's thinking on 960 training problems, 258 minutes beside other runs
uv run scripts/make_traces.py --split test --n 192                  # the teacher's own score on the first test problems
uv run scripts/finetune.py --task gsm8k-traces --accumulate 8
uv run scripts/evaluate.py --model out/sft-gsm8k-traces --task gsm8k --max-new-tokens 2560 --batch-size 128
uv run scripts/test_time.py --model out/sft-gsm8k-traces --max-new-tokens 2560 --budgets 64,128,256,512,1024,2048 --samples 8
uv run scripts/analyze_reasoning.py                                 # the comparisons, and the replies cut off in a loop
```

## Exercises

1. Run the reinforcement learning without the KL penalty, and with a limit
   of 1,024 tokens. Do the replies grow longer, and does the score follow?
2. Sample the votes at temperature 0.6 instead of 1. Where is the vote at
   16 samples best?
3. Let the 1.5B judge of [7b](07b-judge.md) pick one of the 16 samples,
   knowing only the problem. How close does it come to pass@16, the share of
   problems for which at least one of the 16 is right?
4. Fine-tune the student on the teacher's thinking for one pass and for
   four. Does more help, or does it start to copy?
5. Run GRPO from the distilled student. Does reinforcement learning add to
   distillation, as DeepSeek-R1's authors say it can?
6. Cut the teacher's own thinking at budgets. How much of its long thinking
   does it need?

## In practice

- **DeepSeek-R1 was trained in stages.** It was first fine-tuned on a few
  thousand long chains of thought, for the format and readable thinking.
  Then it was trained with reinforcement learning on problems whose answers a
  program checks. The right replies of that model were kept, as in
  [9a](09a-self-training.md), and joined with other data to about 800,000
  examples. The base model was fine-tuned on these from the start.
  Reinforcement learning on every kind of request came last.
- **Small models are distilled.** DeepSeek-R1's authors compared two copies of
  one 32B model. The one fine-tuned on DeepSeek-R1's thinking reasoned better
  than the one trained with reinforcement learning alone. The teacher here
  was made the first way, from a 1.5B model.
- **The budget is a setting.** Many reasoning models let the user choose how
  long to think, by an effort level or a number of tokens. A model can be
  trained to keep to it. Cutting the thinking, as here, is the simplest way
  to enforce it.
- **Extra thinking costs something at every question.** Votes and longer
  thinking spend computation each time a question is asked. Training spends
  it once.

## References

- DeepSeek-AI (2025), [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948). A reasoning model trained with GRPO on answers that a program checks, and small models made by fine-tuning on its thinking.
- Wei et al. (2022), [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903). Writing the steps before the answer.
- Wang et al. (2022), [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171). Several sampled chains of thought, and the most common answer.
- Muennighoff et al. (2025), [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393). A budget for thinking, enforced by cutting the thinking and asking for the answer.
- Snell et al. (2024), [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314). When more computation at the time of asking is worth more than a larger model.
- Chen et al. (2021), [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). pass@k, the chance that at least one of k samples is right, and how to estimate it from n samples.
- Zeng et al. (2025), [SimpleRL-Zoo: Investigating and Taming Zero Reinforcement Learning for Open Base Models in the Wild](https://arxiv.org/abs/2503.18892). Reinforcement learning of reasoning on small open models, Qwen2.5-0.5B among them.
