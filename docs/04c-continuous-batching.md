# 4c. Continuous batching

Code: [`minllm/batching.py`](../minllm/batching.py),
[`minllm/model.py`](../minllm/model.py) ·
Scripts: [`scripts/bench_batching.py`](../scripts/bench_batching.py),
[`scripts/serve.py`](../scripts/serve.py) ·
Tests: [`tests/test_batching.py`](../tests/test_batching.py) ·
Results: [`runs/bench/`](../runs/bench/)

This is a side topic of [stage 4](04-inference.md), not a step of the
pipeline. Stage 4 found that a second sequence in a batch is almost free on a
GPU, and generated many texts at once with `stream`. Those texts start
together, and the batch ends when the longest of them ends. A row that
finished early still takes part in every step until then, and nothing new can
join. That is fine for a list of prompts known in advance. A server gets
requests at any time and of any length, and a short question should not wait
for someone else's long answer.

Continuous batching lets requests join and leave a running batch between any
two steps. It comes from the serving system Orca, which called it
iteration-level scheduling, and the common inference servers work this way. In
the made-up example below, sixteen requests take 42 steps in batches that end
together, and 33 in a running batch.

![Four slots and sixteen requests, in batches that end together and in a running batch](figures/batching-timeline.svg)

## A batch of slots

`Batcher` in `minllm/batching.py` keeps a batch of a fixed number of rows,
the slots, and a queue of waiting requests. Every call to `step` does two
things:

1. **Admit.** Every free slot takes the next waiting request. Its prompt is
   prefilled alone: it goes through the model in one pass, as in stage 4. The
   keys and values of that pass are copied into the slot, and the pass also
   gives the first token of the reply.
2. **Decode.** One forward pass gives one token for every slot at once. A
   request that has picked a stop token, or reached its limit, leaves, and its
   slot is free at the next step.

A free slot is computed along with the others and its output is ignored, so
the batch keeps its shape. The CPU keeps track of which request is in each
slot and how long it is, and sends that to the GPU once per step.

## Every row at its own position

In `stream` every row is at the same position: prompts are padded on the left
to one length, and all rows advance together. In a running batch, a row that
joined a moment ago is at position 40 while its neighbor is at 300. Two things
that stage 4 shared across the batch are now needed for every row.

- **Rotary angles.** They tell the attention at which position a token stands.
  `Transformer.hidden` takes every row's position from the cache of the slots,
  and looks up the angles for each row. Stage 4 looked them up once for all
  rows.
- **The mask.** Every row may attend to the keys of its own slot, up to its
  own length. All slots are read up to the length of the longest one, and the
  mask hides what lies beyond a row's own length:

```python
mask = torch.arange(self.cache.width, device=self.device) <= self.cache.pos[:, None]
```

Each row writes its new key and value at its own position. One indexed write
per layer does this for all rows at once:

```python
self.k[rows, :, self.cache.pos] = k[:, :, 0]
```

`test_a_running_batch_gives_what_each_request_gives_alone` checks all of this.
Five requests go through two slots, so three of them join a batch already
under way. Each gives exactly what it gives alone, in 32-bit floats on the
CPU.

## What it costs

- **A prefill per request.** Stage 4 prefills a whole batch in one pass. Here
  every request is prefilled alone when it is admitted, and that costs about
  one forward pass each.
- **Memory reserved in full.** A slot is allocated for the longest sequence
  it may hold, prompt and reply, because nobody knows in advance how long a
  reply will be. Most replies are shorter, and the rest of their slot is
  reserved and unused.

## What it gains

`scripts/bench_batching.py` answers the same requests in both ways, always
taking the likeliest token. The batches that start and end together are stage
4's `stream`. When the GPU is free, the requests that have arrived start as
one batch, up to the number of slots, and the batch runs until its longest
reply has ended. The running batch is `Batcher`. The requests come all at
once, or at random as on a server: independently of each other, with a fixed
number per second on average.

```sh
uv run scripts/bench_batching.py        # Qwen2.5-0.5B, 256 GSM8K problems, 4 a second when at random
uv run scripts/bench_batching.py --model out/sft-words --task words --n 512 --rate 40
```

The first needs the weights of [stage 5](05-pretrained.md), the second the
fine-tuned story model of [stage 6](06-finetuning.md). The first took 12
minutes here, the second 2.

![Batches that end together against a running batch, for both models](figures/batching-results.svg)

Each row is one run. The columns give the time until all requests were done,
and the average time a request waited for the end of its reply and for its
first token:

| Qwen2.5-0.5B, seconds | All done | Until a reply ends, mean | Until its first token, mean |
|---|---|---|---|
| 16 slots, at once, ending together | 123.5 | 61.7 | 57.3 |
| 16 slots, at once, running | 89.6 | 45.3 | 40.0 |
| 16 slots, at random, ending together | 132.8 | 31.7 | 27.3 |
| 16 slots, at random, running | 91.6 | 12.9 | 7.6 |
| 64 slots, at once, ending together | 69.6 | 35.3 | 26.9 |
| 64 slots, at once, running | 58.4 | 28.0 | 16.7 |
| 64 slots, at random, ending together | 90.8 | 15.1 | 7.5 |
| 64 slots, at random, running | 84.6 | 11.8 | 0.07 |

**With replies of different lengths, the running batch is ahead in every
case.** Qwen's replies are 294 tokens long on average. The limit is 512, and
13 replies reach it. A batch that ends together runs as long as its longest
reply. With 16 slots and every request there at the start, that makes 7,711
steps. The running batch takes 4,874, close to the 4,671 of 16 rows that are
always full. It ends all 256 requests in 89.6 seconds instead of 123.5.

**When the requests arrive over time, each waits far less.** A request that
arrives just after a batch has started waits for the whole batch to end. In
the running batch it waits only for the first free slot. At 4 requests a
second and 16 slots, a request gets its first token after 7.6 seconds instead
of 27.3, and its whole reply after 12.9 instead of 31.7.

With 16 slots neither way keeps up. The requests ask for about 1,180 tokens a
second, more than either writes, and a queue forms. With 64 slots, the
running batch almost always has a free one, and the first token comes after
0.07 seconds instead of 7.5.

| The story model, seconds | All done | Until a reply ends, mean | Until its first token, mean |
|---|---|---|---|
| 16 slots, at once, ending together | 19.4 | 10.1 | 9.6 |
| 16 slots, at once, running | 19.7 | 10.2 | 9.6 |
| 16 slots, at random, ending together | 20.8 | 4.1 | 3.6 |
| 16 slots, at random, running | 19.9 | 3.5 | 2.9 |
| 64 slots, at once, ending together | 8.2 | 4.4 | 3.7 |
| 64 slots, at once, running | 9.8 | 5.2 | 4.1 |
| 64 slots, at random, ending together | 15.6 | 1.7 | 0.69 |
| 64 slots, at random, running | 14.5 | 1.1 | 0.01 |

**With replies of similar length, on the small model, it gains little.** The
story model's replies are 159 tokens on average and 217 at most, so a batch
that ends together wastes less. The prefills also cost more in comparison.
Stage 4 measured that a forward pass of the 14M model costs about as much for
one row as for 64, so prefilling one request costs about as much as a step.
With 64 slots and every request at once, the running batch takes 1,384 steps
and 512 prefills. The batches that end together take 1,648 steps. The running
batch ends later, after 9.8 seconds instead of 8.2.

When the requests arrive over time, it still answers sooner. The first token
comes after 0.01 seconds instead of 0.69, and the whole reply after 1.1
instead of 1.7. To end sooner also when they all come at once, it would need
cheaper prefills. One way is to prefill the requests admitted at one step
together in one pass, which is exercise 1. Another is to split a prompt into
chunks and run them inside the decoding steps of the others, as Sarathi-Serve
does (see below).

**In 16-bit floats, a greedy reply depends on its batch.** A greedy reply,
made of the likeliest token at every step, should be the same whichever way it
is batched. For all 512 requests to the story model it is. Of Qwen's 256
replies, 158 from the running batch with 16 slots differ somewhere from those
of batches of 16 that end together. Even two runs with such batches differ in
32 replies, because the requests came at once in one and at random in the
other, and filled the batches differently.

Qwen runs in bfloat16, a 16-bit format, where a sum depends on the order in
which its terms are added. That order depends on the shape of the batch. Where
two tokens are almost equally likely, the other one can come out, and the rest
of the reply follows it. In 32-bit floats on the CPU, the test above gets
exactly the reply of each request alone.

Some servers must give the same reply whatever the batch. They need kernels,
the programs that run each operation on the GPU, that always add in the same
order. He (2025) wrote them for vLLM. 1,000 greedy replies of Qwen3-235B to
the same prompt came out in 80 different versions before, and in one after.
The price was speed: 1,000 requests to Qwen3-8B took 42 seconds instead of 26.

## The server

`scripts/serve.py` is the server of stage 10, which programs written for
OpenAI's API can call. It now puts requests that arrive at the same time into
one running batch. One thread owns the GPU and the `Batcher`. Whenever there
is work it takes a step, and hands every new token to the request it belongs
to. Each request has its own thread in the HTTP server. That thread adds the
request to the batcher's queue and turns its tokens into text as they come,
streamed or not.

```sh
uv run scripts/serve.py --model out/sft-words --slots 16
```

A request brings its own temperature and `top_p`, so a running batch samples
every row in its own way. The function `sample_rows` divides each row's scores
by its own temperature and cuts each at its own `top_p`. Where the temperature
is 0 it takes the likeliest token. `--context` limits how many tokens a slot
holds, prompt and reply, since every slot is allocated for that many.

## Exercises

1. Admit several waiting requests in one padded prefill, instead of one at a
   time. Does the running batch then beat batches that end together on the
   story model, with 64 slots and every request at once?
2. Measure the waste of reserving full slots: for the replies of the
   benchmark, the share of reserved cache entries that were ever written. Then
   give the cache out in blocks of 16 tokens as a request grows, as vLLM does
   with its blocks, and compare.
3. Run the benchmark at arrival rates of 1, 2, 4 and 8 requests a second.
   Where does each kind of batching stop keeping up?
4. Limit `Batcher` by the number of tokens it holds instead of the number of
   requests, and admit a request only while the cache has room for it.
5. Two requests that share a long prompt prefill it twice. Keep the keys and
   values of a prompt, and copy them into a new slot when the same prompt
   comes again.

## In practice

- **The common inference servers** schedule this way, between decode steps:
  vLLM, SGLang, TensorRT-LLM and Hugging Face's TGI among them. Orca
  introduced it. On GPT-3 175B it gave 36.9 times the throughput, the tokens
  written per second for all requests together, of NVIDIA's FasterTransformer
  at the same waiting time. FasterTransformer keeps a batch until all of its
  requests have ended.
- **The cache is given out in pages.** Earlier systems reserved room for the
  longest possible reply. In those that vLLM's authors measured, only 20.4% to
  38.2% of the cache memory held keys and values of actual tokens. vLLM's
  PagedAttention stores them in blocks of a few tokens, taken from a common
  pool as the sequence grows. With it, vLLM reached 2 to 4 times the
  throughput of FasterTransformer and Orca at the same waiting time.
- **Long prompts are prefilled in chunks.** While a prompt of thousands of
  tokens is prefilled in one pass, every request that is decoding has to wait.
  Sarathi-Serve splits the prefill into chunks and runs each chunk in the same
  step as the decoding of the others. With the same limits on waiting time, it
  handled more requests per second than vLLM: 2.6 times as many for Mistral-7B
  on one A100 GPU, and up to 3.7 times for Yi-34B on two.
- **Prefill and decode can go to different GPUs**, as in DistServe. A prefill
  is limited by the speed of arithmetic, and decoding by the speed of memory.
- **Shared prompts are prefilled once.** SGLang keeps the cache of earlier
  prompts in a tree. A request that starts like an earlier one reuses that
  part, so a long system prompt is computed once for all.

## References

- Yu et al. (2022), [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), OSDI. Iteration-level scheduling: a finished request leaves the batch, and a new one joins, between two iterations.
- Kwon et al. (2023), [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). vLLM: the cache in fixed-size blocks, and how much memory reserving it in full wastes.
- Agrawal et al. (2024), [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310). Chunked prefills, run in the same steps as the decoding of other requests.
- Zhong et al. (2024), [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670). Prefill and decoding on different GPUs.
- He (2025), [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), Thinking Machines Lab. Why a reply depends on its batch, and kernels that give the same result whatever the batch.
- Zheng et al. (2023), [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104). RadixAttention: the cache of shared prefixes reused across requests.
