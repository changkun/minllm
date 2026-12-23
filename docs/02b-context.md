# 2b. Longer context

Code: [`minllm/model.py`](../minllm/model.py) (`rope_table`),
[`minllm/context.py`](../minllm/context.py) ·
Scripts: [`scripts/long_context.py`](../scripts/long_context.py),
[`scripts/train.py`](../scripts/train.py) (`--init`, `--rope-scaling`) ·
Tests: [`tests/test_context.py`](../tests/test_context.py) ·
Results: [`runs/context/`](../runs/context/)

A model reads a limited number of tokens at once, its *window*. The models
here are trained on windows of 256 tokens. This note makes one of them read
1,024 and 2,048 without training it from scratch again. Nothing in its
weights depends on the length. Attention takes any number of tokens, and the
rotary table of stage 2, the angles that tell the model where each token
sits, can be computed for any position. Yet past the length it was trained
on, the model falls apart. The note measures why, and compares three ways of
stretching the table. Published models are extended in the same way: most of
their training is on short windows, and the longer ones come late. This is a
side topic of [stage 2](02-model.md), not a step of the pipeline.

## The model and the text

TinyStories, the children's stories of the main chain, cannot show what
longer context is for. A story is about 200 tokens, and the stories before it
in a window say nothing about it. The story model of stage 3 also barely
reuses what it has read. When a passage comes a second time, 64 tokens after
the first, its loss on the passage is only 0.33 lower. (The loss measures how
badly the model predicts the next token; lower is better.)

So this note uses the other 14M model of the repository: the one that
[3b](03b-data.md) trained on cleaned web pages from Common Crawl. It has the
same shape and training loop, and a tokenizer of its own. Web pages are long.
Of its held-out text, which the model was not trained on, 71% is in pages of
more than 1,024 tokens, and 49% in pages of more than 2,048. And this model
reuses what it has read: the same passage 64 tokens later costs it 1.22 less.

## What the model has never seen

Rotary embeddings turn every pair of dimensions of a query and a key by an
angle that grows with the position. Each pair has its own speed: the first
pairs turn by about a radian per token, the last by about a ten-thousandth of
that. In 256 tokens, the fastest pairs go round dozens of times, and the
model has seen every angle they can take. The slowest pairs have not finished
a single turn. Past position 256 they reach angles that never occurred in
training. Nothing has trained the scores between queries and keys at those
angles, so they can come out as anything.

![Turns made within the trained window by every pair of the rotary table, and what each method does to them](figures/context-pairs.svg)

Three ways keep the model on angles it knows. In each, *s* is how many times
longer the window becomes:

- **Interpolation** (Chen et al., 2023) turns every pair s times slower, so
  that s times the trained length fits into the angles seen. But every token
  then looks s times closer than it is. The fast pairs, which tell neighbors
  apart, are thrown off by this.
- **NTK scaling** (bloc97, 2023) raises theta, the constant that sets the
  speeds, by a factor of s^(d/(d-2)), where d is the width of a head. The
  slowest pair then turns s times slower, the fastest as before, and the ones
  between in proportion.
- **YaRN** (Peng et al., 2023) decides per pair. Those that turn many times
  within the trained window are left alone, those that turn less than once
  are interpolated, and the ones between get something in the middle. It also
  multiplies the attention scores by a little more than 1, because they
  spread over more tokens. That sharpens attention. The factor on queries and
  on keys is 0.1 ln s + 1.

`rope_table` computes all three from a `rope_scaling` in the config, with the
same formulas as the transformers library. The export writes the setting
under the names that transformers reads.

## Two measurements

`scripts/long_context.py` reads the first 2,048 tokens of 256 held-out pages
that are longer than that, and averages the loss at every position. A model
that copes with a long window keeps its loss level along it, or its loss
falls as it reads more of the page.

A level loss does not show that the model uses what is far back: most of what
predicts the next word is near it. So the script also hides a passage of 48
tokens in a page, puts other pages after it, and repeats the passage at
distances of 64 to 1,984 tokens. What the first copy is worth is the loss on
the same tokens after a *different* passage, minus the loss on the second
copy, over 64 such pairs. The larger the number, the more the first copy
helped. It is a small "needle in a haystack", the test that hides a fact in a
long text. Repeated text is also how researchers look for *induction heads*
(Olsson et al., 2022). These are attention heads that find an earlier
occurrence of the current text and copy what followed it.

## Without training

![Loss at every position of long pages, for each stretch, without training and after](figures/context-loss.svg)

As it is, the model keeps its loss for the 256 tokens it was trained on, 3.20
over positions 32 to 256, and breaks right after them. Over positions 256 to
1,024 the loss is 4.36. That is worse than over the first 32 tokens of a
page, 3.62, where it has almost nothing to go by.

Each stretch by 4 does something different:

- **Interpolation** keeps the loss level to 1,024, but at 4.03, and is as
  bad within the first 256 tokens. Every neighbor looks four times closer
  than it is, and the model can no longer tell neighbors apart.
- **NTK** leaves the fast pairs alone and keeps the first 256 tokens as they
  were, 3.22. The pairs between turn too fast for 1,024, and the loss starts
  to climb at about 600 tokens.
- **YaRN** keeps the loss level to about 1,024, 3.18 over 256 to 1,024, and
  breaks after it. Stretched by 8, it keeps it level to 2,048, 3.20 over
  1,024 to 2,048, at a cost of 0.09 over the first 256 positions.

![What a passage seen before is worth, against the distance to it](figures/context-passage.svg)

The passage shows how far back each model reaches. As it is, a passage 64
tokens back is worth 1.22, and 512 tokens back 0.29. YaRN by 4 finds it 512
tokens back for 1.09, and YaRN by 8 finds it 1,024 tokens back for 0.92, both
without a step of training. Interpolation finds little at any distance, 0.35
at 64.

## After 500 steps at 1,024

Each stretch by 4 then trains for 500 steps on windows of 1,024 tokens. That
is 8.2M tokens, a sixth of what the model was trained on, and takes 4.7 to
6.1 minutes for each. A fourth model trains in the same way with the table as
it is, computed further without a stretch. Before the first step, YaRN's loss
on windows of 1,024 is 3.25, NTK's 3.64, interpolation's 4.07, and that of
the table as it is 4.19.

After 500 steps, all four keep the loss level to 1,024. It is between 3.09
and 3.12 over positions 256 to 1,024, a little below their 3.17 to 3.19 over
positions 32 to 256, so the further text helps a little. YaRN ends lowest,
3.158 on the windows of 1,024 against 3.179 for the table as it is.

They differ in how far back they reach. A passage 512 tokens back is worth
1.01 to YaRN, 0.86 to interpolation, 0.72 to NTK, and 0.39 to the model
trained without a stretch. That last model keeps its loss level even past
1,024, 3.17 over 1,024 to 2,048. The stretched ones rise again there, as a
stretch by 4 must: NTK to 3.40, YaRN to 4.19 and interpolation to 4.44. The
model without a stretch stays level because it uses little of what is far
back: a passage 1,536 tokens back is worth 0.03 to it.

## Long from the start

The other way is to train on windows of 1,024 from the first step.
`out/web-clean-1024` is the model of 3b trained again on the same 49M tokens,
in 3,000 steps of 16 windows of 1,024, where 3b took 64 windows of 256. The
run takes 33.5 minutes.

It ends with a higher loss than the model extended late: 3.240 on windows of
1,024 against YaRN's 3.158, and over positions 32 to 256, 3.28 against 3.17.
The extended model has also read 8.2M tokens more, 17%. What the long windows
from the start buy is copying. A passage 64 tokens back is worth 2.01 to this
model and 1.55 to YaRN. At 512 tokens back it is 1.09 against 1.01. From 768
tokens on, the stretched model reaches further. Past 1,024 both break, and
this one's loss is 4.30.

So with this model and text, short windows first and a short stretch at the
end reach the lower loss, with 17% more tokens. Long windows from the start
copy better over short distances.

## Run it

The model and text of [3b](03b-data.md) come first: its Run it section makes
them. The 500 steps take about 6 minutes, the 3,000 steps from the start
about 34.

```sh
uv run scripts/long_context.py --model out/web-clean                      # the table computed further
uv run scripts/long_context.py --model out/web-clean --scaling yarn:4     # stretched 4 times, without training
uv run scripts/train.py --init out/web-clean --data data/web/clean --tokenizer out/web/tokenizer.json \
    --seq-len 1024 --rope-scaling yarn:4 --steps 500 --batch-size 16 --lr 3e-4 --warmup 20 --eval-every 250 --out out/ctx-yarn
uv run scripts/long_context.py --model out/ctx-yarn
uv run scripts/train.py --data data/web/clean --tokenizer out/web/tokenizer.json \
    --seq-len 1024 --batch-size 16 --steps 3000 --out out/web-clean-1024              # long from the start
uv run scripts/long_context.py --model out/web-clean-1024
uv run scripts/long_context.py --model out/base --data data/tinystories --tokenizer out/tokenizer.json \
    --length 256 --distances 64,128,192                                             # the story model, within its window
```

The other stretches are `--scaling linear:4` (interpolation), `ntk:4` and
`yarn:8`. For training, `--rope-scaling` takes the same values. `--name`
keeps the results of several trained models apart.

## Exercises

1. Stretch the table by 8 and read 2,048 tokens without training. Then train
   500 steps on windows of 2,048. How close does each come to the stretch by
   4 on 1,024?
2. Train a model from scratch on 256 tokens with theta 500,000, as Llama 3
   uses, and read it past 256. (Set `rope_theta` in `Config`: `train.py` has
   no option for it.) Does a slower table go further before it breaks, and
   what does it cost at 256?
3. Take YaRN's sharpening of attention out (a gain of 1) and measure again.
   What does it buy, without training and after?
4. Train the stretched model for 50, 100, 250 and 1,000 steps at 1,024.
   How few steps are enough?
5. Time a training step at windows of 256, 512, 1,024 and 2,048 tokens with
   the same number of tokens per step. From which length on does attention
   cost more than the rest of the model?

## In practice

- **Trained short, extended late.** Published models do most of their
  pretraining on windows of a few thousand tokens, where attention is cheap.
  A stage of continued pretraining on long documents at longer windows
  follows. Llama 3 went from 8,192 tokens to 128K in several steps
  (Grattafiori et al., 2024). Qwen2.5 went from 4,096 to 32,768, and its
  larger models are read further with YaRN (Qwen, 2024).
- **A slower table from the start.** Llama 3 sets theta to 500,000 and
  Qwen2.5 to 1,000,000, against 10,000 here. Their slow pairs barely turn
  within the trained window, which leaves room for the stretch later.
- **Long context is measured on tasks.** The loss along long documents shows
  that a model does not break. Whether it finds things there is measured with
  tasks such as a fact hidden in a long text, which is the passage probe of
  this note at a larger scale.
- **Attention's cost grows with the square of the window.** Two things make
  windows of 100K tokens and more trainable. One is GPU routines such as
  FlashAttention, which never store the whole attention matrix. The other is
  splitting one sequence across several GPUs.

## References

- Su et al. (2021), [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). Rotary position embeddings.
- Chen et al. (2023), [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595). Interpolation: positions scaled into the trained range, and a short fine-tuning after.
- bloc97 (2023), [NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning](https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/). Raising theta instead of scaling positions.
- Peng et al. (2023), [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071). Interpolation per pair, and the sharpened attention.
- Press, Smith and Lewis (2021), [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409). Why models fail past their trained length, and a position encoding that does not.
- Olsson et al. (2022), [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895). The heads that find an earlier occurrence of the current text and copy what followed, which the passage probe relies on.
- Xiong et al. (2023), [Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039). Extending a trained model by continued pretraining on longer windows, and how much of it is needed.
- Grattafiori et al. (2024), [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783). Theta of 500,000, and the context extended from 8K to 128K tokens in stages at the end of pretraining.
- Qwen (2024), [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). The context of the model of stage 5 extended to 32,768 tokens in pretraining, and read further with YaRN.
