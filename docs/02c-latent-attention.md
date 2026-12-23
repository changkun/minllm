# 2c. Latent attention

Code: [`minllm/model.py`](../minllm/model.py) (`LatentAttention`) ·
Scripts: [`scripts/train.py`](../scripts/train.py),
[`scripts/bench_attention.py`](../scripts/bench_attention.py) ·
Tests: [`tests/test_latent.py`](../tests/test_latent.py) ·
Logs: [`runs/attention/`](../runs/attention/)

While a model writes, it keeps notes on every token so far: the keys and
values that later tokens will compare with and read. Stage 4 calls this store
the cache, and for long texts it takes much of the memory. Stage 2's
attention keeps it small by letting its 6 query heads share 2 key/value heads
(grouped-query attention). DeepSeek's models since DeepSeek-V2 shrink it
another way: they cache one short vector per token, the *latent*, and make
every head's key and value from it. This is multi-head latent attention
(MLA). In this note it learns as much as grouped-query attention with a
smaller cache. It writes a single text more slowly and many texts at once
faster.

This is a side topic of [stage 2](02-model.md), not a step of the pipeline.
It is measured with the training loop of stage 3 and the sampler of stage 4,
so it is best read after those.

## Two ways to cache less

Per token and per layer, the cache of stage 4 holds

```
2 (keys and values) × key/value heads × head_dim
```

numbers. Stage 2's model has 6 query heads of 64 dimensions. Full multi-head
attention has a key and a value per query head, which makes 768 numbers. With
2 key/value heads, as in stage 2, it is 256. One, called multi-query
attention, makes 128 numbers. Fewer heads means fewer different keys: in
multi-query attention every head compares its query with the same key.

Latent attention gives every head a key and a value of its own and caches
neither. It compresses the token into a latent `c` of a few numbers. Every
head's key and value are projected up from it, that is, `c` is multiplied by
a matrix that makes it longer again:

```
c   = norm(W_down x)        # the latent, kv_latent numbers: all that is cached
k_h = W_k,h c               # head h's key
v_h = W_v,h c               # and value
```

With a latent of 128 numbers the cache holds 128 per token where full
multi-head attention holds 768, and every head still has keys of its own.

## Decoding against the latent

Done exactly like this, the method saves memory and costs time. Decoding is
the writing of one new token, and every step of it would have to project
every cached latent up into 6 keys and 6 values again. That is not needed. A
query meets a key in a dot product, and the up-projection can move to the
other side of it:

```
q_h · k_h = q_h · (W_k,h c) = (W_k,hᵀ q_h) · c
```

So the new token's query is projected down into the latent once, and compared
with the cached latents as they are. The values work the same way from the
other end: the attention weights average the latents, and `W_v,h` is applied
to the average. These are the lines of `LatentAttention.forward` for one new
token that meets a cache. The mask is left out here, and `w_k` and `w_v` hold
the matrices `W_k,h` and `W_v,h` of all heads:

```python
q = torch.cat([torch.einsum("bhtd,hdl->bhtl", q, w_k), q_rot], dim=-1).reshape(B, H * T, -1)
scores = q @ torch.cat([latent, k_rot], dim=-1)[:, 0].transpose(1, 2) * scale  # (B, heads, S)
y = scores.float().softmax(dim=-1).to(latent.dtype) @ latent[:, 0]  # (B, heads, latent)
y = torch.einsum("bhtl,hdl->bhtd", y.view(B, H, T, -1), w_v)
```

Every head now attends over the same cached vectors, as in multi-query
attention, only longer. The heads become the rows of one matrix product, and
the cache is read once for all of them. Training and the prefill, the first
pass over a prompt, take the plain path, which projects the latents up: every
key is new there anyway. `test_cache_gives_the_same_logits` checks that both
paths give the same scores (logits) as a single pass.

## Where the position goes

Rotary embeddings, from stage 2, turn a key by an angle that depends on its
position. Turned after the up-projection, the key of token `j` is `R_j W_k,h
c_j`, where `R_j` is the rotation for position `j`. The query would then meet
it as `(W_k,hᵀ R_jᵀ q_h) · c_j`. A rotation that differs for every cached
token now sits between the query and the latent. The query can no longer take
in `W_k,h` once for all of them.

MLA therefore splits every query and key in two. The content part has
`head_dim` numbers; its key comes from the latent and is never rotated. The
rotary part has `rope_dim` numbers and carries the position. The rotary key
is made from the token directly, rotated, and cached beside the latent. All
heads share it, as in multi-query attention. A head's score is the sum of the
two dot products. The cache per token and layer is `kv_latent + rope_dim`
numbers: 160 for a latent of 128 and a rotary part of 32.

Before the latent is cached it passes an RMSNorm of its own, the rescaling of
stage 2, as in DeepSeek-V2.

![What latent attention keeps for one token in one layer](figures/latent-block.svg)

## The comparison

Stage 3's model was trained once more with each kind of attention, for the
6,000 steps of its reference run. The data, the batch size and the learning
rate are the same:

```sh
uv run scripts/train.py --n-kv-heads 6 --out out/mha                    # full multi-head
uv run scripts/train.py --n-kv-heads 1 --out out/mqa                    # multi-query
uv run scripts/train.py --kv-latent 128 --out out/mla-128               # a rotary part of 32, the default
uv run scripts/train.py --kv-latent 64 --out out/mla-64
uv run scripts/train.py --kv-latent 32 --rope-dim 16 --out out/mla-32
uv run scripts/train.py --seed 1 --out out/base-seed1                   # stage 3's run, with another seed
```

The run of stage 3 itself, `out/base`, is the model with 2 key/value heads.

![Validation loss against the cache kept per token](figures/attention-loss.svg)

| 6,000 steps | Parameters | Cached per token and layer | Validation loss |
|---|---|---|---|
| 6 key/value heads, full multi-head | 15.7M | 768 | 1.455 |
| 2 key/value heads, stage 2's | 14.2M | 256 | 1.465 |
| the same, another seed | 14.2M | 256 | 1.461 |
| 1 key/value head, multi-query | 13.8M | 128 | 1.464 |
| Latent 128 + 32 | 15.2M | 160 | 1.464 |
| Latent 64 + 32 | 14.7M | 96 | 1.478 |
| Latent 32 + 16 | 14.0M | 48 | 1.490 |

Validation loss measures how badly a model predicts text it was not trained
on, so lower is better. The seed sets the first weights and the order of the
batches. The two runs that differ only in it end 0.004 apart, so a smaller
difference than that says nothing.

**Keys of its own did not help any head here.** The latent of 128 ends at
1.464. Multi-query attention and stage 2's grouped-query attention end at the
same loss, to within the difference between the two seeds. The latent's cache
of 160 numbers is between theirs, and it has 1.1M parameters more than
grouped-query attention.

**Full multi-head attention learns the most.** It ends 0.006 to 0.010 below
those three, with 6 key/value heads and a cache of 768 numbers, and with the
most parameters.

**A smaller latent learns less.** Multi-query attention cannot keep fewer
than 128 numbers, one key and one value of 64, without making the heads
narrower. A latent can: at 96 numbers it ends at 1.478, at 48 at 1.490. That
is a cache 16 times smaller than full multi-head attention's, for 0.035 in
the loss.

In loss, then, latent attention gains nothing here that multi-query attention
does not reach with a smaller cache. With 6 heads, sharing the keys cost
almost nothing, so there was almost nothing for separate keys to win back.

At DeepSeek-V2's scale, sharing did cost. Its authors compared the variants
on MMLU, a test of multiple-choice exam questions. Dense models of 7B
(billion) parameters, trained on 1.33T (trillion) tokens, scored 45.2% with
full multi-head attention, 41.2% with grouped-query attention of 8 groups and
37.9% with multi-query attention. Latent attention did better than full
multi-head attention, on models that are mixtures of experts
([2a](02a-moe.md)). With 16B parameters and the same number of tokens it
scored 50.0% against 48.7%, with 14% of the cache. With 250B parameters and
420B tokens it scored 59.0% against 57.5%, with 4% of the cache.

For latent attention to gain here, the model would first have to lose
something by sharing keys. That takes a model and a training run far beyond
this laptop. At this size a wider latent can only close the 0.009 by which
full multi-head attention is ahead, which exercise 1 measures.

## Generation

`scripts/bench_attention.py` writes 255 tokens with every model, for 1 to
1,024 sequences at once, using the cached sampler of stage 4. It measures the
latent of 128 a second time with every cached latent projected up at every
step:

![Tokens per second for one sequence and for 1,024](figures/attention-speed.svg)

| Tokens per second | 1 sequence | 64 | 256 | 1,024 |
|---|---|---|---|---|
| 6 key/value heads | 506 | 13,700 | 20,000 | 22,400 |
| 2, stage 2's | 509 | 15,000 | 23,100 | 26,800 |
| 1 key/value head | 521 | 15,400 | 23,900 | 28,000 |
| Latent 128 + 32 | 179 | 10,700 | 29,100 | 43,800 |
| Latent 64 + 32 | 183 | 11,400 | 35,300 | 56,100 |
| Latent 32 + 16 | 187 | 11,300 | 39,700 | 68,300 |
| Latent 128 + 32, projected up at every step | 433 | 9,800 | 12,600 | 12,800 |

**Alone, latent attention is slow.** One sequence gets 179 tokens per second,
against 509 with stage 2's attention. Its 255 tokens take 1.43 seconds, and
those of 64 sequences 1.53. So the time goes into starting the operations, as
stage 4 found for a single sequence, and not into their arithmetic. Decoding
against the latent runs more operations in every layer than plain attention
does. Projecting up at every step takes fewer of them, and the same model
gets 433.

**With many sequences it is the fastest.** From 256 sequences on, latent
attention is ahead. At 1,024 the latent of 128 gets 43,800 tokens per second,
1.6 times as many as stage 2's attention, and the smallest latent, 32 + 16,
gets 68,300. Projected up at every step, the latent of 128 gets 12,800, less
than a third. So the latent pays off only when the query is brought to it.

**The size of the cache is not the reason.** Multi-query attention keeps
fewer numbers than the latent, 128 against 160, and yet it is only a quarter
faster than full multi-head attention: 28,000 tokens per second against
22,400. Stage 2's attention copies the shared keys and values out to every
query head at each step (`repeat_interleave` in `Attention.forward`). It then
computes over as many keys as full multi-head attention does, so its smaller
cache saves memory but little time. The latent path reads its cache once for
all the heads, in one matrix product. Exercise 6 gives grouped-query
attention the same arrangement.

On this laptop, then, latent attention has the loss of grouped-query
attention, a third of its speed for one sequence, and 1.6 times its speed for
1,024. A single sequence would need fewer operations to start. DeepSeek's
FlashMLA does this on Nvidia GPUs: one routine written for the GPU, a kernel,
computes the whole attention against the cached latents.

## Run it

The data, tokenizer and model of [stage 3](03-pretraining.md) come first. The
runs above train on its data, and the benchmark measures its model as the one
with 2 key/value heads. The six runs of the comparison took 16 to 20 minutes
each here, and the benchmark 15:

```sh
uv run scripts/bench_attention.py
uv run scripts/make_figures.py          # the figures of this note
```

`bench_attention.py --models out/mqa out/mla-128` measures only the models
named. `--repeats 1` measures each once, which is three times faster and
noisier.

## Exercises

1. Train a latent of 384 + 32, a little over half of full multi-head
   attention's cache. Does it reach full multi-head attention's 1.455?
2. Train with `--rope-dim 8`, and with the rotary part left out entirely,
   so that the latent alone makes the keys. What does the position cost in
   loss when it has so little room?
3. DeepSeek-V2 also compresses the queries through a latent of their own,
   to save memory in training. Add it, and compare the loss and the
   training speed.
4. Turn `out/base` into a model with latent attention without training it
   from scratch. Factor each layer's key and value projections into a
   down-projection and up-projections, with a singular value decomposition,
   and fine-tune for a few hundred steps. Every key of `out/base` is rotated,
   which is the hard part. How close does it come to the latent of 128
   trained from the start?
5. Count the multiplications of one decoding step for grouped-query and for
   latent attention at a context of 256 tokens, and at 32,768. Where does
   each spend them?
6. Make grouped-query attention read its shared keys and values once when it
   decodes. In place of `repeat_interleave`, make the query heads of a group
   the rows of one matrix, as the latent path does. Measure it against the
   latent of 128 with `bench_attention.py`.

## In practice

- **DeepSeek's models** use MLA from DeepSeek-V2 on, among them DeepSeek-V3
  and R1, and so do models built on their design, such as Kimi K2.
- **Most other open models** use grouped-query attention, as Qwen2.5 and the
  model here do. It needs no change to the attention computation, which
  every inference engine has made fast.
- **Engines**, the programs that serve models, run MLA with kernels of its
  own. DeepSeek published FlashMLA, first as a kernel for decoding, and vLLM
  and SGLang serve DeepSeek's models.
- **At DeepSeek's scale** the saving is far larger than here. DeepSeek-V2 has
  128 heads of 128 dimensions and caches a latent of 512 and a rotary key of
  64. That is 576 numbers per token and layer, where full multi-head
  attention would cache 32,768. Its authors equate this to grouped-query
  attention with only 2.25 groups.
- **Converting a trained model.** A model trained with multi-head or
  grouped-query attention can be turned into one with latent attention
  afterwards, and fine-tuned briefly to recover. Papers of 2025 did this for
  Llama models among others.

## References

- DeepSeek-AI (2024), [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434). Multi-head latent attention: the cache as a latent, the up-projections moved to the query and the output, and a rotary key of its own.
- DeepSeek-AI (2024), [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). The same attention in DeepSeek's later models.
- Kimi Team (2025), [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534). Latent attention outside DeepSeek, with 64 heads.
- Shazeer (2019), [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150). Multi-query attention: one key and value head for all query heads.
- Ainslie et al. (2023), [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). Grouped-query attention, which stage 2 uses.
- Meng et al. (2025), [TransMLA: Multi-Head Latent Attention Is All You Need](https://arxiv.org/abs/2502.07864). A model trained with grouped-query attention, converted to latent attention.
- Ji et al. (2025), [Towards Economical Inference: Enabling DeepSeek's Multi-Head Latent Attention in Any Transformer-based LLMs](https://arxiv.org/abs/2502.14837). The same from multi-head attention, with a short fine-tuning.
- DeepSeek-AI (2025), [FlashMLA](https://github.com/deepseek-ai/FlashMLA). Kernels for latent attention, first released in February 2025 for decoding.
