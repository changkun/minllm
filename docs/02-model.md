# 2. Model

Code: [`minllm/model.py`](../minllm/model.py) ·
Tests: [`tests/test_model.py`](../tests/test_model.py)

The model reads a sequence of token ids and, at every position, gives a
probability to each token that could come next. After "Once upon a", the
trained model gives " time" more than 99%. Training adjusts the model's
weights, the numbers it computes with, so that the tokens which actually
follow get high probability. To generate text, sample a token from the
distribution, append it, and ask again. This step builds the model. Its
weights are still random, so what there is to see is its shape and its size.

## The forward pass, by shape

With batch size `B`, sequence length `T`, width `dim` and vocabulary `V`:

```
idx                      (B, T)         token ids
embed(idx)               (B, T, dim)    one learned vector per token
N x Block                (B, T, dim)    each block adds to the stream
norm                     (B, T, dim)
lm_head                  (B, T, V)      a score (logit) for every possible next token
```

![The model: embedding, eight blocks on a residual stream, and the output layer](figures/model-architecture.svg)

The tensor of shape `(B, T, dim)` that runs through the blocks is the
*residual stream*. A block never replaces it. It reads a normalized copy,
computes something, and adds the result back. A block has two parts,
attention and a small two-layer network, the MLP (multi-layer perceptron):

```python
x = x + self.attn(self.attn_norm(x), cos, sin)   # tokens exchange information
x = x + self.mlp(self.mlp_norm(x))               # each token is processed on its own
```

Attention is the only place where positions interact. Everything else acts on
each token's vector independently.

## Attention

From each token's vector the model computes three others: a query, a key and
a value. The score between one token's query and another's key says how much
the first wants to read from the second. A softmax turns a token's scores
into weights that are positive and sum to 1. The output is the average of the
values under those weights:

```
weights = softmax(q kᵀ / sqrt(head_dim) + mask)      (T, T), rows sum to 1
out     = weights v
```

The mask is minus infinity above the diagonal, so a token can read from
itself and from earlier tokens only. This makes the model *causal*, and
training relies on it. One forward pass over `T` tokens yields `T`
predictions, each made without sight of its own answer. `test_causal` checks
it by changing one token and confirming that no earlier prediction moves.

The computation runs in `n_heads` independent copies, the attention *heads*,
on slices of width `head_dim = dim / n_heads`. Different heads can attend to
different things. Here are two heads of the model trained in the next stage,
on one sentence:

![Attention weights of two heads of the trained model on one sentence](figures/model-attention.svg)

Nobody told these heads what to do. (Layers and heads are counted from zero.)
In layer 1, head 2, the word "She" puts 96% of its attention on "Lily", and
"her" looks back to "Lily" and "girl". In this sentence, the head finds whom
a pronoun refers to. Layer 5, head 5 tends to look at the token just before.
Both patterns came out of predicting the next token.
(`scripts/dump_attention.py` extracts the weights.)

For speed, `Attention.forward` calls PyTorch's
`scaled_dot_product_attention`. `test_attention_matches_the_formula` spells
the same computation out with explicit loops and checks that the results
agree.

## What changed since GPT-2

GPT-2 (2019) is the model that nanoGPT, Karpathy's small and widely read
training code, implements. Most open models released since 2023 share four
changes to its block, and this model has all four.

**RMSNorm instead of LayerNorm.** Both keep the numbers in a vector at a
steady scale. LayerNorm subtracts the mean, divides by the standard
deviation, then applies a learned gain and bias. RMSNorm keeps only the
rescaling: divide by the root mean square, multiply by a gain. It is cheaper,
and the dropped parts turned out not to matter. As in GPT-2, the norm is
applied to the input of each sublayer (attention or MLP), and the stream
itself is left alone.

**Rotary position embeddings (RoPE) instead of learned ones.** Attention as
written above hardly sees order: rearrange the tokens that a token reads
from, and its output stays the same. GPT-2 fixes this by adding a learned
vector per position to the embeddings, which ties the model to the positions
seen in training. RoPE instead rotates each query and key by an angle
proportional to its position, just before the dot product. Rotating two
vectors by `m` and `n` changes their dot product only through `m - n`. The
score therefore depends on the *distance* between two tokens and not on where
they sit. The rotation acts on pairs of dimensions, each pair at its own
speed. The fastest turns by one radian per token, the slowest by about
`1/theta` radians per token. `test_rope_is_relative` checks the property: the
score between positions 5 and 2 equals the score between 45 and 42. The side
topic [2b](02b-context.md) reads the model past the window it was trained on,
where the slow pairs reach angles it has never seen.

**SwiGLU instead of a GELU MLP.** The classic MLP is `down(act(up(x)))`:
widen the vector, apply a nonlinear function such as GELU, and narrow it
again. SwiGLU widens it twice and lets one copy scale the other, number by
number: `down(silu(gate(x)) * up(x))`. That takes three matrices instead of
two. The hidden width is therefore set to about `8/3 * dim` rather than `4 *
dim`, which keeps the parameter count the same.

**Grouped-query attention (GQA).** Standard attention has as many key/value
heads as query heads. GQA has fewer: here 6 query heads share 2 key/value
heads, three each. During generation, the keys and values of all previous
tokens are kept in memory. This is the KV cache of stage 4, and GQA shrinks
it by the same factor. For a model this small it is a detail. For a model
serving long contexts it decides how many requests fit on a GPU.

The model also has no bias terms (constants added after a matrix product) and
no dropout (zeroing random numbers during training), as is common now.

## Weight tying and initialization

The embedding matrix maps a token to a vector, and the output layer maps a
vector to a score per token. They have the same shape `(V, dim)`, and with
`tie_embeddings` they are the same matrix. A token's score is then the dot
product of the final vector with that token's embedding. This saves `V * dim`
parameters.

Weights start as small Gaussian noise (standard deviation 0.02). The matrices
that write into the residual stream start smaller by a factor of `sqrt(2 *
n_layers)`. All the blocks' contributions together then start at the scale of
a single one. An untrained model therefore predicts an almost uniform
distribution, and its loss is close to `ln(V)`. (The loss is minus the
logarithm of the probability given to the right token, averaged over the
tokens.) `test_untrained_model_is_uniform` checks this. It is also the first
number to look at when a training run starts: for `V = 4096`, expect a value
just above `ln(4096) = 8.32`. A much larger initial loss means the
initialization is off.

## Size

The default `Config` has 14.2M parameters:

| Part | Shape | Parameters |
|---|---|---|
| Embedding, shared with the output layer | 4096 × 384 | 1,572,864 |
| Attention, per block | q, o: 384 × 384; k, v: 128 × 384 | 393,216 |
| MLP, per block | 3 matrices of 384 × 1024 | 1,179,648 |
| Norm gains, per block | 2 × 384 | 768 |
| 8 blocks | | 12,589,056 |
| Final norm | 384 | 384 |
| Total | | 14,162,304 |

`test_shapes_and_params` does this count for a small configuration.

Two thirds of the parameters are in the MLPs. In large models the share is
similar or higher. The side topic [2a](02a-moe.md) replaces the MLP by a
mixture of experts, several MLPs of which each token uses only a few. Many
large models hold more parameters this way than they use for any one token.

The same code describes published models with other numbers:

| | minllm default | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|
| `vocab_size` | 4,096 | 151,936 | 151,936 |
| `dim` | 384 | 896 | 1,024 |
| `n_layers` | 8 | 24 | 28 |
| `n_heads` / `n_kv_heads` | 6 / 2 | 14 / 2 | 16 / 8 |
| `mlp_dim` | 1,024 | 4,864 | 3,072 |
| `rope_theta` | 10,000 | 1,000,000 | 1,000,000 |
| Parameters | 14M | 494M | 596M |

Stage 5 loads Qwen2.5. The remaining differences are small. Qwen2.5 has bias
terms on q, k and v, which stage 5 adds as the flag `qkv_bias`. Qwen3
normalizes queries and keys and sets the head width independently of `dim`,
which is an exercise there.

## Run it

There is nothing to train yet. Build a model and look at it:

```sh
uv run pytest tests/test_model.py -v
uv run python -c "
import torch
from minllm.model import Config, Transformer
model = Transformer(Config())
print(f'{model.num_params():,} parameters')
logits, loss = model(torch.randint(0, 4096, (2, 16)), torch.randint(0, 4096, (2, 16)))
print(logits.shape, loss.item())
"
```

`test_overfits_one_batch` is a quick check of everything in this file. It
trains a tiny model on four random sequences until the loss is near zero. If
any part of the forward pass were broken in a way that blocks learning, the
model could not memorize them.

## Exercises

1. Remove the causal mask (`is_causal=False`) and run the tests.
   `test_overfits_one_batch` still passes, and a training run would show a
   falling loss. Which test catches the bug, and why would the trained model
   be useless for generation?
2. Make `apply_rope` return `x` unchanged. Which tests fail, and which still
   pass? What can a model without position information still learn?
3. Set `n_kv_heads=6`. How many parameters does the model gain? How much
   larger does the KV cache get?
4. Initialize all weights with standard deviation 0.2 instead of 0.02 and
   look at the initial loss. Explain the number.
5. With tied embeddings, an untrained model gives the *current* token a
   slightly higher score than the others. Verify it, and explain it from the
   forward pass.

## In practice

Hugging Face `transformers` holds a reference implementation of most
published architectures. Its model files are a few hundred lines of the same
operations as here, plus the caching and configuration options this file
leaves out. Inference engines (vLLM, llama.cpp, MLX) each reimplement the
forward pass for speed. The differences between most of today's open models
are numbers in a config file and small changes to the block, such as Qwen3's
normalized queries and keys. Larger changes, such as the latent attention of
DeepSeek's models ([2c](02c-latent-attention.md)), are rarer.

## References

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The transformer: attention as the only way in which positions exchange information, with residual connections, normalization and an MLP around it.
- Radford et al. (2018), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf), OpenAI. GPT. The decoder alone, trained to predict the next token, as a model in its own right.
- Xiong et al. (2020), [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). Why the norm belongs in front of each sublayer and not behind it.
- Zhang and Sennrich (2019), [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). RMSNorm: layer normalization without the centering and the bias.
- Su et al. (2021), [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). Rotary position embeddings: positions as rotations of the queries and keys.
- Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). SwiGLU, among other gated variants of the MLP.
- Shazeer (2019), [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150). Multi-query attention: all query heads share one key and value head.
- Ainslie et al. (2023), [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). Grouped-query attention, the middle ground between that and full multi-head attention.
- Press and Wolf (2016), [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859). Tying the output layer to the input embedding.
- Touvron et al. (2023), [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971). LLaMA, which put RMSNorm in front of the sublayers, SwiGLU and rotary embeddings together into the block that open models have used since.
- Qwen Team (2024), [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). The model family whose layout this code matches, and whose smallest instruction-tuned member is loaded in stage 5.
- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT). The smallest complete GPT-2, and the standard this repository holds itself to for readability.
