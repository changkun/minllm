# 8b. DPO on math problems

Code: [`minllm/dpo.py`](../minllm/dpo.py) ·
Scripts: [`scripts/make_preferences.py`](../scripts/make_preferences.py) (`--task gsm8k`),
[`scripts/dpo.py`](../scripts/dpo.py),
[`scripts/analyze_dpo.py`](../scripts/analyze_dpo.py) ·
Tests: [`tests/test_dpo.py`](../tests/test_dpo.py) ·
Results: [`runs/dpo/`](../runs/dpo/)

This is a side topic of [stage 8](08-rlhf.md), not a step of the pipeline.
Let the model answer one math problem eight times. Some of the replies are
right and some are wrong, and a program can tell which. DPO, the method of
stage 8 that learns from pairs of a better and a worse reply, can learn
from such pairs. This note tries it on the 0.5B model and GSM8K, a set of
school math problems. No setting helps here, and one makes the model much
worse. The note shows how that happens.

There are two other ways to learn from checked replies, and both are
compared with DPO below. Self-training ([9a](09a-self-training.md))
fine-tunes on the right replies and throws the wrong ones away. GRPO
([stage 9](09-rlvr.md)) learns from right and wrong replies and samples new
ones as it learns. All three start from the same model of stage 6,
fine-tuned with LoRA on GSM8K's solutions. It solves 36.6% of the test
problems.

## Pairs from a verifier

The verifier is the program that checks a reply. A reply is right if the
model ended it and its final number is the answer.

`make_preferences.py --task gsm8k` has the model answer 480 training
problems 8 times each, at temperature 1, with room for 256 tokens, as in
stage 9. The problems and the random seed are those of 9a's first round.
The logs show the same number of right replies in both, so self-training
most likely learned from these same replies in its first round.

`dpo.pairs` then takes up to two pairs from each problem. A pair is a right
reply and a wrong one, and no text is used twice. The table counts what the
480 problems give:

| 3,840 replies to 480 problems | |
|---|---|
| right | 32.9% |
| problems with only right replies | 16 |
| problems with only wrong replies | 133 |
| problems with both, which give pairs | 331 |
| pairs | 551 |

A problem whose replies are all right, or all wrong, gives no pair. In the
pairs, a right reply is 85 tokens long on average and a wrong one 91. Of the
wrong replies, 99.3% ended before the limit, so nearly all are wrong in what
they compute.

## Training

`scripts/dpo.py` is stage 8's script. DPO compares the model with a frozen
reference, which is the model before its first training step. Three things
make this fit in memory with the 0.5B model:

- The script computes the reference's log-probabilities of all pairs once,
  before training, so no second copy of the model is kept.
- A step of 16 pairs runs two pairs at a time and adds up the gradients.
- The model computes in 16-bit floats, as in stage 6.

Training continues the LoRA adapters of stage 6, the small added matrices,
as GRPO and self-training do. The loss is stage 8's, now in
`minllm/dpo.py`:

```python
gain = logp - reference[:, rows]             # how much likelier each reply has become than at the start
loss = dpo.loss(gain[0], gain[1], beta)      # -log sigmoid(beta * (gain of the right reply - gain of the wrong one))
```

There are five runs, all with beta 0.1 and 16 pairs a step. Three use GRPO's
learning rate of 5e-5: one pass over the pairs, two passes, and two passes
with the right reply's own loss added. The other two make two passes at
1e-5 and at 2e-6. These smaller rates were added after the first runs at
5e-5, and chosen before any of their own results were known. DPO's loss sums
over a whole reply, so its steps are larger than those of fine-tuning at the
same rate.

A pass is 34 steps, and two passes take about 11 minutes. Every 10 steps the
model answers 200 training problems that are held out, meaning never trained
on. It answers greedily, always taking the likeliest token. This score is
only a rough signal of progress, because 200 problems give an interval of
about 7 points either way.

![Held-out score, and how much likelier the right and the wrong replies became, over two passes for three runs](figures/dpo-curves.svg)

## Both replies can fall

The gain of a reply is the change of its log-probability since the start, in
nats, the unit of the natural logarithm. A gain of 1 nat makes a reply 2.7
times as likely, and a gain of −1 nat makes it 2.7 times less likely.

DPO sees only the difference between the two gains. At a learning rate of
1e-5 it does what was meant. Over the last five steps, the right replies are
1.6 nats likelier than at the start and the wrong ones 4.2 nats less likely.

At 5e-5 both fall from the first pass on. At step 30 the right replies have
lost 2.7 nats and the wrong ones 5.4, and the loss has only moved from 0.693
to 0.595. In the second pass the model meets every pair again and separates
nearly all of them. Over the last five steps the loss averages 0.11. The
wrong replies are then 91 nats less likely than at the start, and the right
ones 21.5 nats less likely. The held-out score falls from 46.5% to 33.5%.

DPO prefers the right reply, and still that reply lost probability. The loss
falls whenever the wrong reply falls faster, even if both fall. Razin et al.
call this likelihood displacement. Pal et al. found it worst for pairs that
differ in few tokens. A right and a wrong reply to a math problem look much
alike, as 9a shows: the same form and the same steps, with a different
number or two.

One remedy is to add the right reply's own loss per token, as Pang et al.
did for math problems (`--nll 1`). At the same rate, the right replies then
end 5.5 nats likelier than at the start and the wrong ones 32.5 nats less
likely.

## On the test set

![GSM8K test problems solved by the start, self-training, five DPO runs and GRPO](figures/dpo-gsm8k.svg)

`analyze_dpo.py` compares each run with the start, problem by problem. The
table has one row for each run:

```sh
uv run scripts/analyze_dpo.py
```

| Against the start, 36.6% | Solved | Difference | 95% interval |
|---|---|---|---|
| DPO, lr 2e-6 | 35.7% | −0.9 | −2.4 to +0.4 |
| DPO, lr 1e-5 | 35.2% | −1.4 | −3.5 to +0.5 |
| DPO, lr 5e-5, one pass | 34.6% | −2.0 | −4.7 to +0.5 |
| DPO, lr 5e-5, two passes | 29.2% | −7.4 | −10.2 to −4.9 |
| DPO, lr 5e-5, with the right reply's loss | 33.8% | −2.8 | −5.3 to −0.3 |

**No setting improves the model.** The two smaller rates and the single pass
end within noise of the start: the interval of the difference contains zero.
The two runs that moved the model most end below it. The run with the right
reply's own loss looked best on the held-out problems, at 49.5%, and lost
2.8 points on the test set. 200 problems were too few to tell.

Self-training used most likely the same replies and a second round of new
ones, and ended at 35.4%. GRPO sampled as many replies as DPO and ended at
42.5%. That is 7.4 points above DPO at 1e-5, with an interval of 4.7 to 9.9.

DPO at 5e-5 with two passes still writes replies in the form of the start
and ends in an answer as often. It gets more problems wrong. Of the test
problems it lost 221 that the start solved, and won 123 that the start did
not.

**The pairs do not follow the model.** DPO sampled its replies once, before
training, and self-training once a round. GRPO sampled 64 new replies at
every one of its 60 steps, from the model as it was by then. Methods that
sample while they train are called online. DPO here is offline: with every
step, its pairs are less like what the model now writes. Two papers point
to this gap. Xu et al. found PPO ahead of DPO in every test they ran, and
DPO hurt when the model and its preference data differ. Tajwar et al. found
that it helps to sample from the model as it trains, and to push down its
bad replies. Whether the gap is the cause here was not tested. Exercise 1
tries fresh pairs.

The scale is small, too. There are 551 pairs, from a model that solves a
third of the problems. Qwen2.5, the published model's family, used about
150,000 pairs at this stage.

## Run it

The commands need `out/sft-gsm8k-lora` from [stage 6](06-finetuning.md).
`analyze_dpo.py` also needs the test evaluations of that model, of stage 9's
`out/grpo-gsm8k` and of 9a's `out/self-gsm8k`.

```sh
uv run scripts/make_preferences.py --task gsm8k          # 3,840 replies and 551 pairs, 15 minutes
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k-lr1e-5 --lr 1e-5 --batch-size 16 --chunk 2 --epochs 2 --eval-every 10    # 11 minutes
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k-lr2e-6 --lr 2e-6 --batch-size 16 --chunk 2 --epochs 2 --eval-every 10
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k-1 --batch-size 16 --chunk 2 --epochs 1 --eval-every 10
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k --batch-size 16 --chunk 2 --epochs 2 --eval-every 10
uv run scripts/dpo.py --model out/sft-gsm8k-lora --train data/preferences/gsm8k.jsonl --out out/dpo-gsm8k-nll --nll 1 --batch-size 16 --chunk 2 --epochs 2 --eval-every 10
for m in dpo-gsm8k-lr1e-5 dpo-gsm8k-lr2e-6 dpo-gsm8k-1 dpo-gsm8k dpo-gsm8k-nll; do uv run scripts/evaluate.py --model out/$m --task gsm8k; done   # 3 minutes each
uv run scripts/analyze_dpo.py
```

The training logs go to `out/<run>/log.jsonl`, where `analyze_dpo.py` reads
them, and `runs/dpo/` keeps those of the runs above.

## Exercises

1. Sample new pairs from the model trained at 1e-5 and train it again for a
   round, as Pang et al. did for four rounds. Do pairs of the model's
   current replies help where the first round did not? Compare the number of
   replies sampled with GRPO's.
2. Change `--beta` to 0.5 and to 0.02 at a learning rate of 5e-5. Which one
   holds the right replies up, and what happens on the held-out problems?
3. `dpo.pairs` pairs each right reply with one wrong one. Pair every right
   reply of a problem with every wrong one instead. Do more pairs from the
   same problems help?
4. Start from the published model with fresh adapters. Use `--model qwen`
   for the pairs and for `dpo.py`, which first needs support for
   `--lora 16`. The published model's replies are longer and right more
   often. Does DPO help a stronger model?
5. Read ten pairs of the second pass at 5e-5 next to what the trained model
   now writes for their problems. What did it learn about the wrong replies?

## In practice

- **Qwen2.5's chat models** were trained this way after their fine-tuning.
  The fine-tuned model answered new problems. Its replies were checked by
  matching the answer or running the code, and those that passed were
  preferred to those that failed. That gave about 150,000 pairs, and DPO
  made one pass over them. Online reinforcement learning with GRPO came
  next, against a reward model.
- **Iterative variants** sample new pairs from the trained model and train
  again. Pang et al. took Llama-2-70B-Chat from 55.6% to 81.6% on GSM8K in
  four rounds of DPO with the right reply's loss added. DPO alone reached
  61.8%.
- **There are three remedies for the falling right reply.** One is a loss on
  the right reply, as here and in Pang et al. Another is a penalty when it
  falls below the start (DPO-Positive). The third is to leave out the pairs
  that make it fall (Razin et al.). In the library `trl`, the first is
  `loss_type=["sigmoid", "sft"]` of `DPOConfig`.
- **Where a program can check the answer**, recent recipes sample while they
  train, as stage 9 does. DeepSeek-R1 is one.

## References

- Rafailov et al. (2023), [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). DPO.
- Pang et al. (2024), [Iterative Reasoning Preference Optimization](https://arxiv.org/abs/2404.19733). Pairs of a right and a wrong chain of thought, judged by the final answer, DPO with the right reply's loss added, and new pairs every round.
- Pal et al. (2024), [Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive](https://arxiv.org/abs/2402.13228). DPO lowering the probability of the preferred reply, most for pairs that differ in few tokens, and a penalty against it.
- Razin et al. (2024), [Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847). Why the preferred reply falls, and which pairs make it fall.
- Xu et al. (2024), [Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study](https://arxiv.org/abs/2404.10719). PPO ahead of DPO in their tests, and DPO's sensitivity to the gap between the model and its preference data.
- Tajwar et al. (2024), [Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data](https://arxiv.org/abs/2404.14367). Sampling from the model as it trains, and pushing down its bad replies.
- Qwen Team (2024), [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). Offline DPO on replies checked by matching the answer and running code, then online GRPO.
