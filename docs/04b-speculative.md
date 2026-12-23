# 4b. Speculative decoding

Code: [`minllm/speculative.py`](../minllm/speculative.py) ·
Script: [`scripts/bench_speculative.py`](../scripts/bench_speculative.py) ·
Tests: [`tests/test_speculative.py`](../tests/test_speculative.py) ·
Results: [`runs/bench/`](../runs/bench/)

This is a side topic of [stage 4](04-inference.md), not a step of the
pipeline. Stage 4 stored earlier work in a KV cache, the keys and values of
the tokens already read, and it was fast for many texts at once. For one text
at a time on the GPU, the cache gained nothing. A pass of the model over one
new token spends its time on launching many small operations and on reading
the weights, and hardly any on arithmetic. A pass over five new tokens costs
about the same.

Speculative decoding uses that. A cheap draft guesses the next few tokens. The
model checks all of them in one pass, keeps the ones it agrees with, and adds
one of its own. When the draft is often right, a pass yields several tokens.
The draft decides only how fast the text is written, and the text is the one
that the model alone would write. On a GPU in 16-bit floats, rounding can
still change a reply, which is measured below.

## Draft, check, keep

![One round: the draft proposes k tokens, the model reads them in one pass, the agreed prefix is kept](figures/speculative-round.svg)

One round, with a draft length of k:

1. The draft proposes k tokens, d1 to dk, one after another.
2. The model reads the text and all k draft tokens in one pass. A token never
   sees the ones after it. So at every position the model gives the
   distribution it would have given there anyway: after the text, after d1,
   after d1 d2, and so on. That is k + 1 distributions in all.
3. It goes through the draft in order. Where it would have picked the same
   token, the token is kept. At the first one it would not have picked, the
   rest of the draft is thrown away, and the model's own token goes there
   instead. If every draft token is kept, the last distribution gives one more
   token for free.

So a round costs one pass of the model and k steps of the draft, and yields
between 1 and k + 1 tokens. Both models keep a KV cache of everything kept.
The rejected tokens are cut off from it (`KVCache.crop`), and the next round
writes over them.

Greedy decoding always takes the likeliest token, so there "would have picked"
means: is it the likeliest. The output is then the model's greedy output,
token for token, whatever the draft is.
`test_greedy_speculation_writes_what_the_model_writes` checks this for both
kinds of draft and several k, in 32-bit floats on the CPU.

## Sampling without changing the distribution

Sampling is harder, because the model draws its token by chance. Leviathan et
al. (2022) and Chen et al. (2023) found the rule that keeps the result
distributed exactly as the model's own samples. The draft draws a token d with
probability q(d). It is kept with probability

    min(1, p(d) / q(d))

where p is the model's distribution at that position. A token to which the
model gives at least as much probability as the draft is always kept. If the
model gives it half as much, it is kept half of the time. When one is
rejected, the replacement is drawn from

    max(0, p - q), normalized

This is how much more probability the model gives a token than the draft does,
scaled so that all of it adds up to 1. A token can come out in two ways, kept
from the draft or drawn as the replacement. Over both ways together, every
token has exactly its probability under p. `accept` is these lines.
`test_sampling_keeps_the_models_distribution` samples 40,000 rounds and checks
the first token against p.

## Two drafts

**A smaller model** with the same tokenizer. Qwen2.5 comes in several sizes
that share one vocabulary. So the 0.5B model of stage 5 can draft for the 1.5B
model of [7b](07b-judge.md), and for Qwen2.5-7B-Instruct, which loads into the
same model code. The draft has to be much cheaper than the model, because k of
its passes go into every round.

**No model at all.** A reply often repeats its prompt: a solution copies the
numbers and names of its problem, an edit copies most of a file. Prompt lookup
(Saxena, 2023) takes the last few tokens of the text, at most three, and finds
the last earlier place where they occur. It proposes what followed them there.
It costs nothing but the search, and proposes nothing when the text does not
repeat. Such a proposal is a q that puts all its probability on one token, and
the same rule applies.

## When it pays on a laptop

Each pair of a model and a draft was measured one reply at a time on this
laptop's GPU, in 16-bit floats. The 1.5B model wrote replies to ten of GSM8K's
school mathematics problems, with up to 256 new tokens, and the 7B model to
five. The story models of [3a](03a-distillation.md), the 42M model drafted by
the 14M one, continued ten story openings with up to 200 tokens. Every case
ran three times, each in a fresh process, and the fastest is kept.

![Tokens per second with a draft against the model alone, by draft length, for four pairs of a model and its draft](figures/speculative-speed.svg)

**It pays where the model's pass is slow.** Qwen2.5-7B alone writes 16.9
tokens a second, a pass every 59 milliseconds. Drafted by the 0.5B model, it
writes 38.2 at k = 6, 2.26 times as fast. There 69% of the drafted tokens are
kept, and a pass of the model yields 5.07 tokens. The 1.5B model as the draft
is kept more often, 76%, but gains less, 1.76 times, because its own passes
cost more.

The 1.5B model alone writes 51.4 tokens a second. Its 0.5B draft is kept 80%
of the time at k = 4, and makes it only 1.18 times as fast. The story models
are slower with a draft at every k: 0.76 of the model's speed at k = 1, and
0.38 at k = 4.

![The tokens a round of four drafted tokens yields, and what it costs, both in tokens of the model alone](figures/speculative-cost.svg)

**A round has to cost less than it yields.** The figure counts the cost in
tokens that the model alone would write in the same time. For the 7B model, a
round of four drafted tokens costs 1.87 with the 0.5B draft, a fifteenth of
its size, and 2.47 with the 1.5B draft. For the 1.5B model with the 0.5B
draft, a third of its size, it costs 3.53. A smaller draft pays only where it
is much cheaper than the model.

For the story models a round costs 9.19. A pass takes only about 2
milliseconds there. Every token that is proposed or checked is also a step in
Python that waits for the GPU's answer, and these steps cost more than the
passes save.

**Prompt lookup costs almost nothing.** With no model to run, a round of four
costs 1.05 tokens of the 7B model and 1.11 of the 1.5B model. Its tokens are
kept less often, 20% and 23%, and on GSM8K a pass yields 1.5 and 1.6 tokens.
That is enough for 1.44 and 1.47 times the speed, and for the 1.5B model it is
the fastest draft. The stories do not repeat their opening. There lookup keeps
9%, yields 1.17 tokens a pass, and runs at 0.81 of the model's speed.

**Sampling keeps fewer, for the 1.5B model clearly.** At temperature 1 and k =
4, the 1.5B model keeps 70% of the 0.5B draft's tokens, against 80% with
greedy decoding. The 7B model keeps 73% against 74%, and still samples 2.08
times as fast as without a draft.

## The model's own tokens, and the GPU's

With greedy decoding, the replies with a draft should be the model's own,
token for token. In 16-bit floats on the GPU not all of them are. Depending on
the case, it is 0 to 2 of the 7B model's 5 replies, 1 to 6 of the 1.5B model's
10, and 5 to 9 of the story model's 10.

Whatever the draft is, the replies part from the model's own at nearly the
same tokens. At k = 4 the 7B model's five replies part at tokens 19, 145, 146,
83 and 34 with the 0.5B draft, and at the same ones with the 1.5B draft. With
prompt lookup it is 24, 145, 146, 83 and 34. So the cause is in the check. A
pass over several tokens may add up its 16-bit numbers in another order than a
pass over one token, and the results then differ in their last bits. Where two
tokens are almost equally likely, that can change the choice, and from there
the replies go their own ways.

In 32-bit floats on the same GPU, every reply is the model's own. For the 1.5B
model this holds for all 10 replies, with either draft, at k = 4. For the
story model it holds for all 10 in each of the five cases rerun, with drafts
of 1, 4 and 8 tokens. The story model's replies in 16-bit floats on the CPU
are its own as well. [9c](09c-reasoning.md) found the same for batches. A
greedy reply comes out the same only if the arithmetic is the same, and on a
GPU that depends on how many tokens are computed together.

## Run it

The story models are those of [3a](03a-distillation.md): `out/wide` is its
teacher, which [2a](02a-moe.md) trains as well, and `out/base` is stage 3's
model. The 0.5B model is stage 5's. The first two commands download the 1.5B
model of [7b](07b-judge.md) and the 7B model.

```sh
uv run python -c "from minllm import pretrained; pretrained.download('data/qwen2.5-1.5b-instruct', 'Qwen/Qwen2.5-1.5B-Instruct')"   # 3 GB
uv run python -c "from minllm import pretrained; pretrained.download('data/qwen2.5-7b-instruct', 'Qwen/Qwen2.5-7B-Instruct', shards=True)"   # 15 GB
uv run scripts/bench_speculative.py --target out/wide --draft out/base --max-new-tokens 200   # the story models of 3a
uv run scripts/bench_speculative.py --target data/qwen2.5-1.5b-instruct --draft qwen          # the 1.5B model, drafted by the 0.5B one
MINLLM_MEMORY_FRACTION=0.7 uv run scripts/bench_speculative.py --target data/qwen2.5-7b-instruct --draft qwen --n 5 --ks 2,4,6
MINLLM_MEMORY_FRACTION=0.7 uv run scripts/bench_speculative.py --target data/qwen2.5-7b-instruct --draft data/qwen2.5-1.5b-instruct --n 5 --ks 2,4,6 \
    --out runs/bench/speculative-qwen2.5-7b-instruct-draft-1.5b-mps.json
uv run scripts/bench_speculative.py --target out/wide --draft out/base --max-new-tokens 200 --ks 1,4,8 --dtype float32 --repeats 1 \
    --out runs/bench/speculative-wide-mps-float32.json                                     # the same replies in 32-bit floats
MINLLM_DEVICE=cpu uv run scripts/bench_speculative.py --target out/wide --draft out/base --max-new-tokens 200 --ks 1,4,8 --dtype bfloat16 --repeats 1 \
    --out runs/bench/speculative-wide-cpu-bfloat16.json                                    # and on the CPU
uv run scripts/bench_speculative.py --target data/qwen2.5-1.5b-instruct --draft qwen --ks 4 --dtype float32 --repeats 1 \
    --out runs/bench/speculative-qwen2.5-1.5b-instruct-mps-float32.json
uv run scripts/analyze_speculative.py                                                     # speeds, costs of a round, and the replies compared
```

`MINLLM_MEMORY_FRACTION=0.7` raises the share of memory that the GPU may use,
which the 7B model needs.

The 7B model comes in four files. In 32-bit floats it would take 30 GB, so it
is never held in them. The loader first builds the model without memory, and
then gives it the published numbers directly.

## Exercises

1. Measure how many draft tokens are kept at temperature 0, 0.7 and 1.
   Why does sampling keep fewer?
2. Make the draft length adaptive. Lengthen it after a round in which every
   token was kept, and shorten it after one in which the first was rejected.
3. Prompt lookup proposes nothing when the text does not repeat. Use it
   where it finds a match and the 0.5B draft elsewhere.
4. Batch speculative decoding: several sequences, each with its own number
   of kept tokens. What does it do to the padding, and to the speed?
5. Distill the draft from the model (as in [3a](03a-distillation.md)) on the
   model's own replies to GSM8K. Does the share of kept tokens rise?

## In practice

- **Servers have it built in.** vLLM, SGLang, TensorRT-LLM and llama.cpp run
  speculative decoding with a draft model, prompt lookup, or extra output
  layers trained for it.
- **Drafts built into the model.** Medusa (Cai et al., 2024) adds a few output
  layers, and each predicts a token further ahead. EAGLE (Li et al., 2024)
  adds a small layer that drafts from the model's own last hidden state, the
  numbers from which it computes its scores. No second model needs to be
  loaded, and the draft can use what the model has worked out.
- **It helps less in large batches.** A server that batches many requests
  keeps the GPU busy with arithmetic. Then checking more tokens costs more,
  and the draft's passes are no longer nearly free. Speculative decoding helps
  most where batches are small: on a laptop, and on a server with few
  requests.
- **The output is the model's.** The rule keeps the model's distribution, so
  the quality of the replies does not have to be measured again. On a GPU in
  16-bit floats, a draft changes a reply in the same way as another batch
  does: in the last bits, and where two tokens are almost equally likely.

## References

- Leviathan, Kalman and Matias (2022), [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192). The rule that keeps a draft token with probability min(1, p/q), and resamples from what is left, so that the output is distributed as the model's own.
- Chen et al. (2023), [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). The same rule, found at the same time, measured on a 70B model with a 4B draft.
- Stern, Shazeer and Uszkoreit (2018), [Blockwise Parallel Decoding for Deep Autoregressive Models](https://arxiv.org/abs/1811.03115). Guessing several tokens and checking them in one pass, for greedy decoding.
- Saxena (2023), [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding). The draft taken from the text itself.
- Cai et al. (2024), [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774). Extra output heads as the draft.
- Li et al. (2024), [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077). A draft that reads the model's last hidden state.
