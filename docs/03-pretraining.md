# 3. Pretraining

Code: [`scripts/train.py`](../scripts/train.py),
[`scripts/encode_data.py`](../scripts/encode_data.py),
[`scripts/sample.py`](../scripts/sample.py),
[`minllm/data.py`](../minllm/data.py) ·
Log of the reference run: [`runs/base/log.jsonl`](../runs/base/log.jsonl)

Pretraining gives the model its knowledge of language. The task is simple:
read some text, predict the next token. Nobody has to label anything, because
the text itself holds the answers, so this stage can use more data than any
other. Here 20 minutes on a laptop turn the random weights of stage 2 into a
model that writes short stories. Samples from four moments of the run show
how they get there.

## The objective

The model outputs a probability for every token in the vocabulary. The *loss*
for one position is the negative log of the probability it gave to the token
that actually came next. The training loss is the mean over all positions:

```
loss = -mean(log p(next token | tokens so far))
```

This is the cross-entropy, measured in nats because the logarithm is the
natural one. Two readings make the number concrete:

- `exp(loss)` is the *perplexity*: the model is as uncertain as if it chose
  uniformly among that many tokens. An untrained model has loss about
  `ln(4096) = 8.32`, a choice among all 4,096. At loss 1.5, it is choosing
  among 4.5.
- The loss can never reach zero on real text, because the next token is not
  fully determined. After "Once upon a time, there was a little", several
  continuations are right. The lowest loss any model could reach is called
  the entropy of the language.

## The data

The text is TinyStories, short stories in the words of a small child. It
comes in a training part and a held-out part. `encode_data.py` turns each
into one long array of token ids, with `<|endoftext|>` in front of every
story:

```
<|endoftext|> Once upon a time ... happy. <|endoftext|> One day, Tom ...
```

A training example is a window of `seq_len + 1` consecutive tokens cut from a
random offset. The first `seq_len` tokens are the input `x`, and the last
`seq_len` are the target `y`, so `y[t] = x[t + 1]`:

```
x:  <|endoftext|>  Once   upon   a      time
y:  Once           upon   a      time   ,
```

Because attention is causal, the prediction at position `t` depends only on
`x[0..t]`. One window of 256 tokens is therefore 256 training examples from a
single forward pass, with contexts of every length from 1 to 256. Windows
start in the middle of stories and run across story boundaries. This teaches
the model to continue from any point and to start a new story after
`<|endoftext|>`.

## One step

The loop in `train.py` repeats these lines, shown here without the learning
rate and the logging:

```python
x, y = get_batch(train_tokens, batch_size, seq_len, device)
_, loss = model(x, y)                # how wrong are the predictions?
optimizer.zero_grad()
loss.backward()                      # in which direction should each weight move?
clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()                     # move it
```

The call `loss.backward()` computes the gradient: for each of the 14 million
weights, how the loss would change if that weight grew a little. PyTorch
derives this from the forward pass by the chain rule. This repository takes
automatic differentiation, the tensor operations and the AdamW update rule
from PyTorch. The rest of the loop is written out.

**AdamW** turns gradients into updates. Plain gradient descent would subtract
`lr * gradient`, where `lr` is the learning rate, the size of a step. Adam
keeps a running average of each weight's gradient and of its square, and
steps by the first divided by the square root of the second. Every weight
then moves at a similar pace, whether its gradients are large or tiny. The W
is weight decay: each step also shrinks the matrices slightly towards zero.

**The learning rate schedule** has two parts. The rate ramps up over the
first 200 steps, because Adam's running averages start empty and the first
gradients of a random model point in erratic directions. Then it follows a
cosine curve down to a tenth of its peak. Large steps early make progress,
and small steps late let the weights settle.

**Gradient clipping** scales the gradient down when its norm, its overall
length as one long vector, exceeds 1. A single unusual batch then cannot
throw the weights far.

## Evaluation

The training loss is measured on the text the model is being fitted to. How
well it does on new text shows in the *validation loss*, the loss on held-out
stories. `train.py` computes it every 500 steps on the same 40 batches, so
that successive values are comparable.

If the validation loss stalls or rises while the training loss keeps falling,
the model is memorizing its training set instead of learning the language.
The reference run, the one described below, has little chance to do that. It
draws 98M tokens at random places in a pool of 131M, so it sees most of the
text at most once. Exercise 5 makes it happen on purpose.

## Speed

The faster a training step, the more text a model learns from in a given
time, so speed is model quality. Two switches matter, and apart from rounding
neither changes what is computed:

![Tokens per second of a training step under four configurations](figures/pretraining-speed.svg)

| Default model, batch of 64 × 256 tokens | Tokens per second |
|---|---|
| Plain PyTorch, 32-bit floats | 27k |
| With `autocast` to bfloat16 | 35k |
| With `torch.compile` | 42k |
| With both (the default) | 100k |

These are the forward pass, backward pass and optimizer step alone, on an M5
Pro, measured by `scripts/bench_train.py`. Speeds on a laptop vary. Three
later runs, alone on the machine, measured the plain version at 32.5k to
32.6k and the default at 122.5k to 125.5k. The factor between them stayed
between 3.77 and 3.85 (`runs/bench/train-mps-repeat-*.json`). The full loop
also loads data, clips gradients and writes the log. Over the reference run
it ran at 76k to 96k tokens per second, with a median of 84k.

`torch.compile` records which operations the model runs and fuses small ones
into larger ones. Run one at a time, each small operation (a norm, a
rotation, an addition) reads and writes whole tensors in memory. On this GPU
that overhead is a large share of a step.

`autocast` runs the arithmetic in bfloat16, a 16-bit number format, while the
weights and their updates stay in 32 bits. bfloat16 covers the same range of
sizes as a 32-bit float with less precision: between 2 and 3 significant
decimal digits instead of 7. Training is noisy enough that this does not
show.

Both were checked against the plain version. After 300 steps from the same
seed, the validation loss is 2.4977 without them and 2.4960 with them. (The
command is `train.py --steps 300 --eval-every 300`, with and without
`--no-compile --no-amp`; the logs are in `runs/bench/check/`.)

## The reference run

```sh
uv run scripts/encode_data.py
uv run scripts/train.py
```

The commands use the stories and the tokenizer of [stage 1](01-tokenizer.md).
The run took 19.9 minutes for 6,000 steps of 16,384 tokens each, 98M
(million) tokens in all.

![Training and validation loss of the reference run, with the learning rate below](figures/pretraining-loss.svg)

| Step | Tokens seen | Minutes | Validation loss | Perplexity |
|---|---|---|---|---|
| 0 | 0 | 0.0 | 8.408 | 4,482.4 |
| 500 | 8M | 1.5 | 2.219 | 9.2 |
| 1,000 | 16M | 3.1 | 1.932 | 6.9 |
| 2,000 | 33M | 6.5 | 1.731 | 5.6 |
| 3,000 | 49M | 9.8 | 1.626 | 5.1 |
| 4,000 | 66M | 13.1 | 1.546 | 4.7 |
| 5,000 | 82M | 16.4 | 1.491 | 4.4 |
| 6,000 | 98M | 19.9 | 1.465 | 4.3 |

The first 90 seconds take the loss from 8.4 to 2.2. The other 18 minutes take
it from 2.2 to 1.47, and in that slower part the stories start to make sense.
These samples were printed at four of the evaluations, each continuing "Once
upon a time":

- **Step 0.** `Samonest pow comb stepped green gi touch wouldn wouldn` Tokens
  drawn almost uniformly.
- **Step 500.** `, there was a little girl named Lily. She loved to collect
  things. One day, she found a big box. She opened it and found lots of toys.
  Lily wanted to show them to her toy store. Lily started to get thermometer.`
  The opening formula, names and grammar arrive first. The sentences do not
  yet follow from each other.
- **Step 2,000.** `, there was a little girl called Lucy. She was three years
  old and loved to explore the world. One day, when she was out on a hot day,
  she was feeling worried. She was getting her mom's help and said she could go
  outside and play.` Each sentence is fine, and the thread between them is
  loose.
- **Step 6,000.** `, there was a little girl named Lucy. She had a big, open
  box. Inside the box, there was a beautiful apron. Lucy loved to wear the
  apron to help her mom in the garden. One sunny day, Lucy met a friendly ant.`

After the run, `uv run scripts/sample.py` writes whole stories. Your own run
will write different ones. The two here are saved in `runs/samples/`. This
one is the second of three that the script wrote:

> Once upon a time, there was a little bird named Tim. Tim loved to sing and
> play all day. One day, Tim noticed that his tree was not strong. It was
> weak, and it could not spread like the other birds.
>
> Tim was sad. He wanted to fix his weak tree. He tried to tie a knot at the
> top of the tree, but it was still weak. So, he asked his friends for help.
>
> His friends helped him tie the knot. They all worked and fixed the tree. The
> tree became strong again, and every day, Tim sang a beautiful song. Everyone
> was happy, and Tim was happy too.

This one, the first of its file, continues a prompt from outside the usual
openings, `--prompt "The tiny robot was sad because" --temperature 0.5`. (A
lower temperature makes the model keep closer to its likeliest tokens; stage
4 explains it.)

> The tiny robot was sad because he had never been so far away. He looked
> everywhere, but he couldn't find anywhere. He was so sad and he started to
> cry.
>
> Then, he heard a voice. It was a little girl. She said, "Don't worry, I
> will help you find your robot."
>
> The robot was so happy! He started to walk around the house, looking all
> around. He asked the little girl if she wanted to come with him. […]

The model has the grammar, the way dialogue is written and the shape of a
story: a character, a problem, help from a friend, a happy end. It keeps a
name and a goal across paragraphs. What it lacks shows in single sentences. A
tree "could not spread like the other birds", a robot "couldn't find
anywhere", and a girl offers the robot help to find its robot. After 20
minutes the stories are fluent, but they do not always make sense.

The training loss over the last 200 steps is 1.45 and the validation loss is
1.47. The two are level, so the model is not memorizing. The curve is still
falling, so more steps would lower it further. A larger model would too: the
one with three times the parameters in [2a](02a-moe.md) reaches 1.39 in the
same steps.

## Checkpoints

Every evaluation writes a checkpoint, `out/base/ckpt.pt`: the configuration,
the weights, the optimizer state and the step. `--resume` continues from it.
The file is three times the size of the weights (170 MB for 57 MB of
weights), because Adam's two running averages are each as large as the model.

`train.py` refuses to start over an existing checkpoint. Pass `--out` to keep
several runs side by side.

## Exercises

1. Run 300 steps with `--no-compile --no-amp` and compare the speed and the
   loss to the default. Then try each switch alone.
2. Train with `--lr 1e-2` and with `--lr 1e-4` for 1,000 steps. What does the
   loss do in each case?
3. Set `--warmup 1`. Compare the first 200 steps to the default.
4. Fix a budget of five minutes. Which wins: `--dim 256 --n-layers 4
   --n-heads 4 --mlp-dim 688` with more steps, or the default with fewer?
   What about at one hour?
5. Train on a corpus of only 2M tokens and plot the training and validation
   loss from `log.jsonl`. What happens, and from which step on?

   ```sh
   mkdir -p data/small && cp data/tinystories/valid.bin data/small/
   head -c 4000000 data/tinystories/train.bin > data/small/train.bin
   uv run scripts/train.py --data data/small --steps 3000 --out out/small
   ```
6. Fetch the whole corpus with `download_data.py --train-mb 0`, encode it, and
   train for 30,000 steps overnight.
7. Write AdamW yourself as a function of the weights, their gradients and two
   running averages, in about 15 lines. Check that 100 steps of it match
   `torch.optim.AdamW`.

## In practice

The loop is the same at any scale. What changes around it:

- **Data.** Trillions of tokens of web text, code and books, filtered and
  with duplicates removed. They are read as a stream from many files rather
  than held in one.
- **Parallelism.** The batch is split across many GPUs, the gradients are
  averaged, and the model itself may be split when it does not fit on one.
- **Precision and kernels.** bfloat16 autocast, compiled models and attention
  computed by one GPU routine (a fused kernel) are the common default, for
  the reasons measured above. Some of the largest runs go further, to 8-bit
  floats for most of the matrix multiplications (DeepSeek-V3).
- **Budget.** Settings such as the learning rate are tuned on small models
  and carried over, because the full run happens once.

Large pretraining runs typically use a custom loop like this one. Hugging Face
`Trainer` and `accelerate` wrap the same steps, mostly for fine-tuning.

Three side topics continue from here. [3a](03a-distillation.md) runs this
loop with a second model as a teacher, so that the student learns from the
teacher's predictions as well as from the text. [3b](03b-data.md) prepares
text from a crawl of the web and trains this model on it, to measure what
cleaning is worth. [3c](03c-scaling.md) trains this model at eight sizes and
four compute budgets. It finds the size a budget should buy, and answers
exercise 4 with a formula.

## References

- Bengio, Ducharme, Vincent and Jauvin (2003), [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html), Journal of Machine Learning Research 3. Predicting the next word with a neural network that learns a vector for every word.
- Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), OpenAI. GPT-2: what a model trained on nothing but next-token prediction can do when the data and the model are large.
- Kingma and Ba (2014), [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). Adam: a step size per weight, from running averages of the gradient and of its square.
- Loshchilov and Hutter (2017), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). AdamW: weight decay applied to the weights directly, apart from the gradient.
- Loshchilov and Hutter (2016), [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983). The cosine learning rate schedule.
- Pascanu, Mikolov and Bengio (2012), [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063). Clipping the norm of the gradient.
- Micikevicius et al. (2017), [Mixed Precision Training](https://arxiv.org/abs/1710.03740). Training in 16-bit floats with the weights kept in 32 bits.
- DeepSeek-AI (2024), [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). A model of 671B parameters trained with most of its matrix multiplications in 8-bit floats.
- Eldan and Li (2023), [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759). TinyStories: a corpus small and simple enough for a model of a few million parameters to write coherent text.
- Kaplan et al. (2020), [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361). How the loss falls with model size, data and compute, as power laws.
- Hoffmann et al. (2022), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). For a fixed amount of compute, how to divide it between a larger model and more data.
- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT). A training loop of this shape, for GPT-2.
