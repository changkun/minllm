# 10a. Quantization

Code: [`minllm/quantize.py`](../minllm/quantize.py),
[`minllm/checkpoint.py`](../minllm/checkpoint.py),
[`minllm/export.py`](../minllm/export.py) ·
Scripts: [`scripts/quantize.py`](../scripts/quantize.py),
[`scripts/bench_quantize.py`](../scripts/bench_quantize.py),
[`scripts/check_quantize.py`](../scripts/check_quantize.py) ·
Tests: [`tests/test_quantize.py`](../tests/test_quantize.py) ·
Logs: [`runs/quant/`](../runs/quant/)

The 0.5B model of stage 5 is a file of 988 MB: 494 million weights at 16 bits
each. Models that people run on their own machines are often stored at 4 or 5
bits per weight. Quantization makes that possible. It rounds every weight to
one of a few values and stores which one.

This is a side topic of [stage 10](10-stack.md), not a step of the pipeline.
It makes the file of the 0.5B model smaller and measures what that costs. At
8 bits per weight the model solves as many math problems as before. At 4 bits
it loses a third of them, although its loss hardly shows it. The note also
measures memory and speed, here and in MLX, Apple's library for computing on
its own chips. The model is already trained and nothing is trained here, so
the method is called post-training quantization.

## A code, a scale and an offset

A weight is stored as a small whole number, its *code*. Two more numbers turn
a code back into a weight:

```
weight = code * scale + offset
```

With 4 bits a code is one of 16 values, so a weight can only be one of 16
numbers, evenly spaced between `offset` and `offset + 15 * scale`. The scale
and the offset are chosen so that those numbers reach from the smallest
weight to the largest, and every weight is rounded to the nearest of them.
`quantize.quantize` does this in a few lines, shortened here:

```python
low, high = groups.amin(-1), groups.amax(-1)
scale = (high - low) / (2**bits - 1)
codes = ((groups - low) / scale).round()              # 0 to 2^bits - 1
...
weight = codes * scale + low                          # dequantize: what the codes stand for
```

Rounding moves a weight by at most half a step, half of `scale`.
`test_error_is_at_most_half_a_step` checks it. The size of the step depends
on which weights share a scale.

![One row of weights with the 16 values of the whole row, and one group of 64 with its own](figures/quant-levels.svg)

If a whole row of a matrix shares one scale, its 16 values have to reach the
row's two most extreme weights. Most weights are near zero, so they crowd
around a few values in the middle. Now cut the row into groups of 64 weights
and give each group its own scale and offset. A small group rarely contains
the row's extremes, so its steps are smaller. In the row of the figure they
shrink by a third.

Groups cost space. Each one stores a scale and an offset as 16-bit floats. So
a group of 64 weights at 4 bits costs `4 + 32 / 64 = 4.5` bits per weight.
This is the default here and in MLX.

Codes are packed for storage, eight 4-bit codes to a 32-bit word.
`Quantized` holds a matrix in that form. `QuantLinear` is a linear layer that
expands its weights whenever it is used, and `QuantEmbedding` expands only
the rows that are looked up. `quantize.apply` puts them into a model.

## What a bit width costs

```sh
uv run scripts/quantize.py --model out/base --sweep
uv run scripts/quantize.py --model qwen --sweep
```

The first command needs `out/base` from [stage 3](03-pretraining.md).

The sweep tries six bit widths, each with three ways of sharing a scale: one
per row, groups of 64 and groups of 16. Each time it rounds the model's
matrices and measures the loss on held-out text, which our training never
used.
For the 14M model these are stories, as in stage 3. For the 0.5B model they
are the written solutions of 160 problems of GSM8K, a set of school math
problems, as in stage 6.

![Loss added by rounding, against bits per weight, for both models](figures/quant-bits.svg)

Each row of the table is one bit width, in groups of 64, with the amount by
which the loss rises:

| Bits per code | 14M model, from 1.465 | 0.5B model, from 0.831 |
|---|---|---|
| 8 | +0.000 | −0.001 |
| 6 | +0.001 | +0.008 |
| 5 | +0.004 | +0.075 |
| 4 | +0.016 | +0.089 |
| 3 | +0.079 | +0.984 |
| 2 | +0.636 | +12.6 |

**Eight bits cost nothing that the loss can show.** For the 0.5B model,
differences below 0.003 are noise. Its loss even goes down a little at 8
bits, and rounding cannot explain that.

**Below 4 bits the 0.5B model falls apart.** At 3 bits its loss doubles. At 2
bits it is above 11.9, the loss of a random guess among all 151,936 tokens.
The 14M model still loses only 0.079 at 3 bits. Each bit less doubles the
size of the rounding error, and at the low end the loss grows much faster
than that.

**Groups matter for the larger model.** At 4 bits the loss of the 0.5B model
rises by 0.547 with one scale per row, by 0.089 in groups of 64 and by 0.047
in groups of 16. Its rows are up to 4,864 weights long, and one extreme
weight makes the steps larger for all the others. The rows of the 14M model
have 384 or 1,024 weights, and it matters less there: 0.026, 0.016 and 0.009.

**Smaller groups are not always better.** In a group of 16, the scale and the
offset cost 2 bits per weight. The figure therefore counts all the bits that
are stored. On that count, groups of 16 are never the best of the three by more
than noise. The bits are better spent on the codes. For the 14M model one
scale per row does as well as groups of 64. For the 0.5B model groups of 64
are the best from 3.5 to 6.5 bits per weight.

**The 0.5B model's embedding table costs nothing to round.** The table is
also its output layer and holds 28% of the weights. With only the table at 4
bits, the loss changes by −0.004. With only the blocks at 4 bits, it rises by
0.088.

**The curve is not smooth.** In groups of 64, going from 4 to 5 bits halves
the rounding error but lowers the cost only from 0.089 to 0.075. Going on to
6 bits lowers it to 0.008. Rounding to the nearest value keeps each weight
close to what it was. That does not keep the model's output equally close.
The methods under "In practice" start from this observation.

## On the task

The loss on written solutions is quick to measure. What matters is how many
test problems the model solves, as in stage 7:

```sh
uv run scripts/quantize.py --model qwen --bits 4                 # writes out/qwen-q4
uv run scripts/evaluate.py --model out/qwen-q4 --task gsm8k
uv run scripts/evaluate.py --model qwen --task gsm8k --bits 6    # rounds in memory, writes no file
```

Each row is one bit width in groups of 64. The sizes at 6 and 5 bits are
computed, because those two were only rounded in memory. The last column
compares with the unrounded model, problem by problem:

![GSM8K test problems solved at 16, 8, 6, 5 and 4 bits](figures/quant-task.svg)

| Bits per code | File | Held-out loss | GSM8K test problems | Against 16-bit floats |
|---|---|---|---|---|
| 16-bit floats | 988 MB | 0.831 | 46.8% | |
| 8 | 525 MB | 0.829 | 47.3% | +0.5, within noise |
| 6 | 401 MB | 0.838 | 46.7% | −0.1, within noise |
| 5 | 340 MB | 0.905 | 43.7% | −3.1, interval −5.7 to −0.7 |
| 4 | 278 MB | 0.919 | 31.9% | −14.9, interval −17.6 to −12.0 |

**At 6 bits the model solves as many problems as before,** at 41% of the size
of the published file.

**At 4 bits it solves a third fewer.** Many models are published at 4 bits.
For a model this small, rounded in this simple way, that is too few.

**The loss hardly shows it.** Between 5 bits and 4 the loss moves by 0.014,
and the share of problems solved falls by 12 points. The loss is measured
with the written solution as input. After a wrong prediction, the next
position starts from the right text again. To solve a problem, the model
writes a few hundred tokens of its own in a row, and one slip in the
arithmetic spoils the answer. So small damage to every token adds up.

**Reading the replies does not show it either.** The 4-bit model writes the
same fluent, well-formatted solutions. Of the 617 problems that the unrounded
model solves it gets 288 wrong, and it solves 92 that the unrounded one
missed. In stages 8 and 9, reading the output showed what the score hid. Here
only counting right answers does.

## Files, memory and speed

```sh
uv run scripts/quantize.py --model qwen --bits 4
```

```
qwen: 494.0M parameters, held-out loss 0.8306
out/qwen-q4: 278.1 MB, 4.50 bits per parameter, held-out loss 0.9193 (+0.0887)
```

The directory `out/qwen-q4` holds the whole model, and `checkpoint.load`
reads it without the original. The printed loss is measured after reading the
file back.

```sh
uv run scripts/quantize.py --model qwen --bits 8
uv run scripts/export.py --model out/qwen-q4 && uv run scripts/export.py --model out/qwen-q8
uv run --with mlx-lm scripts/bench_quantize.py      # memory and speed at 16, 8 and 4 bits, here and in MLX
```

![Tokens per second and memory at 16, 8 and 4 bits, in this repository and in MLX](figures/quant-speed.svg)

**In this repository's code, the saving is on disk only.** `QuantLinear`
expands its codes into an ordinary matrix whenever it is used.
So every generated token expands all 494 million weights again. The 4-bit
model writes 6.5 tokens per second where the unrounded one writes 92. Its
weights take 0.29 GB of GPU memory instead of 0.99 GB. But the expanded
copies need memory too. After one sequence the program holds 2.8 GB, where
the unrounded model needs 1.1 GB. The code is written to compute the right
numbers, which the tests check, and it is slow. What it lacks is a kernel, a
routine written for the GPU, that multiplies with the packed codes directly.

**MLX has that kernel, and reads the same file.** The packing of
`quantize.pack` is MLX's, and `export.py` writes a quantized model under the
names MLX expects:

```sh
uv run scripts/export.py --model out/qwen-q4
uv run --with mlx-lm scripts/check_quantize.py --model out/qwen-q4
```

```
logits: largest difference 0.273 where the largest logit is 30.2, over 4,710,016 values
generation: identical for 48 of 48 tokens: 'I had a garden in my backyard where I could grow flowers and vegetables. […]'
```

(The output is saved in `runs/export/check-qwen-q4.txt`.)

The logits, the raw scores for the next token, differ by at most 1% of the
largest one, because MLX computes in 16-bit floats. The greedy text, which
always takes the likeliest token, is the same token for token as from this
repository's code.

In MLX the 0.5B model writes 227 tokens per second from 16-bit floats, 333
from 8 bits and 476 from 4 bits. Its memory falls from 1.02 GB to 0.59 GB and
0.34 GB. The usual explanation for the speed is that every token needs every
weight read from memory once, and fewer bits are read faster.

So quantization saves memory and time where the program computes on the packed
weights. The price is accuracy, and it depends on the bit width. For this
model, 8 bits cost nothing measurable, and 6 bits keep the accuracy. 4 bits
are the smallest and fastest, and cost too much.

An exported quantized model is in MLX's layout only. `transformers` does not
read it, and no GGUF file for llama.cpp is written.

## Exercises

1. MLX picks its scale so that zero is exactly one of a group's values.
   Change `quantize.quantize` to do that, and run the sweep again. What
   happens at 4 bits and at 5 bits, and what does that say about how much to
   read into a single number of the table?
2. `--embed-bits` sets the bit width of the embedding table, and `--bits` that
   of the blocks. In the 0.5B model the table costs nothing to round and the
   blocks do. Which pair of widths gives the smallest file whose loss stays
   within 0.01 of the original?
3. The scale here runs from a group's smallest weight to its largest, so one
   extreme weight sets the step for the other 63. Try a few narrower ranges
   for each group and keep the one with the smallest squared error. What does
   this do at 4 bits, and at 3?
4. Drop the offset: let the 16 values lie symmetrically around zero, with a
   scale only. A group of 32 weights then costs 4.5 bits per weight too.
   Which of the two settings gives the lower loss?
5. `lora.add` works on a quantized model: the codes stay fixed and the
   adapters are trained in 32-bit floats. Fine-tune `out/qwen-q4` on GSM8K as
   in stage 6 and compare the memory with the 14 GB that LoRA took there.
   This is QLoRA.
6. Quantize the mixture of experts of [2a](02a-moe.md), routers included, and run
   `analyze_moe.py` on it. Do tokens still go to the same experts?
7. Round only one kind of matrix of the 0.5B model to 4 bits at a time: the
   query, key and value projections, the output projections, the MLPs. Which
   one raises the loss most?

## In practice

- **Formats.** llama.cpp's GGUF files and MLX's files are widely used on
  people's own machines. Both store codes in small blocks with a scale for
  each block, as here. GGUF's common `Q4_K_M` keeps some matrices at 6 bits
  and the rest at 4, and quantizes the scales too. It comes to about 4.8 bits
  per weight. bitsandbytes loads a model in 4 bits inside PyTorch, for
  example for QLoRA.
- **Better rounding.** GPTQ and AWQ run a small set of example texts through
  the model. They choose codes or scales so that each layer's *output* stays
  close, where the method here keeps each weight close. That makes 4 bits,
  and sometimes 3, usable.
- **Model size.** The usual advice is that 4 bits cost little above a few
  billion parameters. Smaller models lose more, as this one shows, and are
  often run at 6 or 8 bits.
- **Training with rounding.** Quantization-aware training rounds the weights
  while the model is trained, so that it learns weights that still work when
  rounded. It costs a training run and helps most at very few bits.
- **More than weights.** Here only weights are rounded and the arithmetic
  stays in floats. Some chips have no fast floating point. For them the
  numbers that flow through the model, the activations, are rounded too, and
  the arithmetic is done in integers.

## References

- Jacob et al. (2017), [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877). Weights as integers with a scale and a zero point, and training that prepares a model for it.
- Nagel et al. (2021), [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295). An overview of rounding after training and of training with rounding.
- Dettmers et al. (2022), [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339). Language models at 8 bits without loss of quality.
- Frantar et al. (2022), [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323). GPTQ: codes chosen layer by layer to keep the layer's output close, with a few hundred examples.
- Lin et al. (2023), [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978). AWQ: scales chosen by how large the activations are that a weight meets.
- Dettmers et al. (2023), [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314). QLoRA: a 4-bit data type for weights, and adapters trained on top of it.
- Gerganov et al., [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). The file format of llama.cpp, which can hold quantized weights.
- Apple, [mlx-lm](https://github.com/ml-explore/mlx-lm). It writes the same packed layout as this note, and computes on it directly.
