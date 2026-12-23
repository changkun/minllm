# 5. Pretrained weights

Code: [`minllm/pretrained.py`](../minllm/pretrained.py),
[`minllm/chat.py`](../minllm/chat.py) ·
Scripts: [`scripts/download_qwen.py`](../scripts/download_qwen.py),
[`scripts/chat.py`](../scripts/chat.py),
[`scripts/make_reference.py`](../scripts/make_reference.py) ·
Tests: [`tests/test_pretrained.py`](../tests/test_pretrained.py)

The model of stage 3 writes children's stories and knows nothing else. Asked
for the capital of France, it writes about a curious captain who finds a big
red ball. The later stages improve a model on tasks, and for that they need
one that already knows something. Training such a model is far out of a
laptop's reach. Downloading one takes a minute.

This stage loads Qwen2.5-0.5B-Instruct, an open model with 494 million
parameters, into the model code of stage 2. Tests then compare its outputs
with those of the reference implementation, the library Hugging Face
transformers. At the end the model answers questions in a terminal.

## A published model has three parts

![The three parts of a published model and what each becomes here](figures/pretrained-files.svg)

**The configuration** gives the numbers that stage 2 called `Config`. Qwen's
are in the table of that note: 24 layers, width 896, 14 query heads on 2
key/value heads, a vocabulary of 151,936.

**The weights** are in the safetensors format, which is very simple: 8 bytes
that give the length of a header, the header as JSON, then the raw numbers.
The header says for every tensor its type, its shape and which bytes are its
own. `read_safetensors` is a dozen lines. The format was made because its
predecessor, Python's pickle, can run arbitrary code when a file is loaded. A
safetensors file holds only data.

**The tokenizer** is a byte-level BPE, the algorithm of stage 1. It is stored
in two small files, a vocabulary and a list of merges, which are counted as
one here.

## Fitting the weights

`load_model` builds a `Transformer` from the configuration and fills it with
the file's tensors. Two things have to be reconciled.

The names differ. The file calls a tensor
`model.layers.0.self_attn.q_proj.weight` and this repository calls it
`layers.0.attn.q_proj.weight`. `to_minllm` translates: it drops a prefix and
makes four substitutions.

The architecture differs in one detail. In Qwen2.5 the layers that produce the
queries, keys and values also add a bias, a learned vector, to their result.
That is one new `Config` field, `qkv_bias`, and three changed lines in
`Attention`. Everything else matched already, because stage 2 was written in
this family's style: RMSNorm, the rotary embedding convention, SwiGLU,
grouped-query attention and the tied output layer.

`load_state_dict` is strict: a tensor that is missing, left over or of the
wrong shape raises an error. That is the first check. All 290 tensors find
their place.

By parameter count, the model is 64% MLP, 9% attention and 28% embedding table
(rounded). The vocabulary of 151,936 tokens costs 136M parameters. The large
vocabulary also makes the output layer expensive in training, as the section
on memory shows.

## Fitting the tokenizer

The algorithm is the one from stage 1. Only conventions differ:

- **Token ids.** A tokenizer trained here numbers the bytes 0 to 255 and the
  merges from 256 up. Qwen's vocabulary has its own numbering: the byte `!` is
  token 0 and the space is token 220. So the class `Tokenizer` now takes the
  ids of the 256 bytes as an argument. It applies merges in the order of the
  list instead of the order of their ids.
- **The file format.** The vocabulary file must write every token as text,
  including tokens that are not valid text, such as half of a Chinese
  character. It follows GPT-2's convention of spelling each of the 256 bytes
  as one printable character: the space becomes `Ġ`, the newline `Ċ`.
  `gpt2_alphabet` rebuilds that mapping.
- **Splitting.** Text is cut into pieces by a pattern before any merge. Qwen's
  pattern cuts numbers into single digits, where the one in stage 1 keeps up
  to three together. So `1234` is four tokens.
- **Normalization.** Text is put into Unicode's NFC form first, so that an `é`
  typed as one character and one typed as `e` plus an accent get the same
  tokens.
- **Special tokens.** 22 of them, among them the `<|endoftext|>`,
  `<|im_start|>` and `<|im_end|>` that stage 1 reserved under the same names.

Three numbers appear for the size of this vocabulary, and all are right. The
bytes and the merges give 151,643 tokens. With the 22 special tokens the
tokenizer knows 151,665. The model's embedding table has 151,936 rows: the
last 271 are spare, and the tokenizer never produces them.

## The chat format

Qwen predicts the next token, like the story model. It is a chat model because
it was trained on conversations written in one fixed format, ChatML:

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

After this prefix the likeliest continuation is an answer. The model ends it
with `<|im_end|>`, and generation stops there. `render` in `minllm/chat.py`
writes a list of messages in this format. The model itself has no chat
interface: it only reads and continues text.

`chat.encode` turns a conversation into token ids, and only the markers it
writes itself become control tokens. The content of a message goes through
`encode_ordinary`, the function stage 1 built for text that is not trusted.
Otherwise a user could type `<|im_end|>` and go on writing as if they were the
system. `test_chat_encoding` tries exactly that.

## Is it the same model?

Loading without an error does not prove that the model computes the right
thing. If the rotary embedding follows the wrong convention, or a small
constant is added in the wrong place, the model may still write fluent text,
only worse. So each test in the table compares one output with the reference
implementation, Hugging Face transformers:

| Test | What must agree |
|---|---|
| `test_chat_format_matches_reference` | The rendered conversation, character for character |
| `test_chat_encoding` | Its token ids |
| `test_tokenizer_matches_reference` | The token ids of 14 texts: English, code, Chinese, Japanese, Korean, emoji, accents, special tokens |
| `test_logits_match_reference` | The ten likeliest next tokens and their logits to within 0.001, and one logit at every position |
| `test_generation_matches_reference` | 32 tokens of greedy generation (always the likeliest token), token for token |

The reference outputs are recorded once by `scripts/make_reference.py` and
kept in `tests/fixtures/qwen.json`. transformers is not a dependency of this
repository: `uv run --with transformers` installs it for that one command.
The tests that need the 1 GB of weights are skipped when the download is
absent.

## Run it

```sh
uv run scripts/download_qwen.py     # 1 GB
uv run pytest tests/test_pretrained.py
uv run scripts/chat.py
```

```
> My name is Ada. Remember it.
Hello Ada! How can I assist you today?

> What is my name?
Your name is Ada.
```

The model has no memory. The script sends the whole conversation again at
every turn.

What a model of this size can do is uneven. Each row below is one question,
asked with `--temperature 0`, so the answer is the same every time:

| Prompt | Answer | |
|---|---|---|
| What is the capital of France? Answer in one sentence. | The capital of France is Paris. | right |
| What is 17 * 23? Give only the number. | 391 | right |
| What is 48 + 76 - 19? Give only the number. | 95 | wrong, it is 105 |

The remaining stages need tasks like these, which the model gets right some of
the time. Stage 7 measures how often. Stage 9 trains the model on whether its
own answers were right.

## Speed and memory on a laptop

![Cache speedup by prompt length, and throughput by batch size, for the 0.5B model](figures/pretrained-generation.svg)

The cache of stage 4 keeps the keys and values of earlier tokens, so that each
new token costs one short pass. On the GPU it did not help there for a single
sequence of the small model. This model has 35 times the parameters, and after
a short prompt a single sequence still gains nothing. A pass through 24 layers
costs about 10 ms of overhead before any arithmetic. After a longer prompt the
cache pays off. It is 2.6 times faster at 512 tokens of prompt, 12 times at
2,048 tokens, and 22 times for 16 sequences of 512 tokens. A single sequence
generates at about 95 tokens per second and a batch of 128 at 3,100.

![Tokens per second of a training step of the 0.5B model, with memory](figures/pretrained-speed.svg)

A training step runs at 4,000 tokens per second with both switches of stage 3,
bfloat16 autocast and `torch.compile`. The small model reached 100,000. That
is the budget of the later stages: a step over a hundred short answers takes a
few seconds.

Memory is the tighter limit. A step over 2,048 tokens takes 15 to 21 GB. The
weights with their gradients and optimizer state are 8 GB of that. A large
part of the rest is the output layer, which produces 151,936 logits for each
position. For the whole step that is 1.2 GB in 32-bit numbers, and several
copies exist on the way through the loss. The later stages compute the loss
only at the positions that need it.

An Apple GPU shares its memory with the rest of the machine, so a step that is
too large does not fail. Instead, the memory of the other programs is moved
out to the disk, which is called swapping, and everything slows down. To
prevent this, `pick_device` caps the process at half of the memory that the
system recommends for the GPU, 26 GB on a machine with 64 GB. A batch that is
too large then raises an out-of-memory error. The variable
`MINLLM_MEMORY_FRACTION` changes the cap.

## Exercises

1. Break the model on purpose: change `norm_eps` to `1e-5`, or the
   `rope_theta` to 10,000. Chat with it. Then run the tests. Which of the two
   would you have noticed without them?
2. Load the weights in bfloat16 instead of 32-bit floats and compare the
   logits. How large is the difference, and does greedy generation still
   match for 32 tokens?
3. Qwen3-0.6B differs from Qwen2.5 in three ways. It has no bias on the query,
   key and value projections. Its head width is set independently of
   `dim / n_heads`. And it normalizes queries and keys before the dot product.
   Add the last two as `Config` fields, read all three from its configuration
   in `load_model`, and load it.
4. The embedding table is 28% of the parameters. For the model of stage 3 it
   was 11%. What would it be if this model used a vocabulary of 4,096 tokens?
5. Replace `chat.encode` in `scripts/chat.py` by `tok.encode(chat.render(...))`
   and write a user message that speaks in the system's voice. Does the model
   obey it?

## In practice

In transformers, `AutoModelForCausalLM.from_pretrained` and
`AutoTokenizer.from_pretrained` do what `load_model` and `load_tokenizer` do
here. They cover far more architectures and fetch the files from the Hugging
Face Hub. For published weights, safetensors has largely replaced pickle. For
inference on small machines, weights are converted to GGUF, llama.cpp's
format, usually with the numbers quantized, that is, stored in a few bits
each.

You will rarely need to load a model by hand. Having done it once, you know
that a model is a set of matrices and a rule for multiplying them.

## References

- Qwen Team (2024), [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). The technical report of the model family that is loaded here.
- Qwen Team (2024), [Qwen2.5-LLM: Extending the boundary of LLMs](https://qwenlm.github.io/blog/qwen2.5-llm/). The release post, with the published benchmark results of every model size.
- Qwen Team (2024), [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). The files that this stage downloads and takes apart.
- Hugging Face, [safetensors](https://github.com/huggingface/safetensors). The file format for weights that this stage reads by hand: a JSON header and raw tensors.
- Wolf et al. (2019), [HuggingFace's Transformers: State-of-the-art Natural Language Processing](https://arxiv.org/abs/1910.03771). The transformers library, whose implementation the tests of this stage compare against.
- Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), OpenAI. GPT-2, whose way of spelling bytes in a vocabulary file Qwen's tokenizer keeps.
