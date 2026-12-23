# 1. Tokenizer

Code: [`minllm/tokenizer.py`](../minllm/tokenizer.py) ·
Script: [`scripts/train_tokenizer.py`](../scripts/train_tokenizer.py) ·
Tests: [`tests/test_tokenizer.py`](../tests/test_tokenizer.py)

A language model computes with integers, and the tokenizer decides which
ones. It cuts text into pieces, the *tokens*, and gives each a number, its
token id. With the tokenizer built here, "Once upon a time" becomes the four
ids 429, 439, 258 and 398, one per word. It also maps ids back to text.
Everything later inherits its choices. The *vocabulary* is the set of all
tokens, and its size fixes the shape of the model's first and last layer. The
number of tokens per sentence fixes how much text the model can read at once,
and how much a training step costs.

## The trade-off

There are two obvious ways to cut text into pieces, and both are bad.

| Unit | Vocabulary | Sequence length | Problem |
|---|---|---|---|
| Bytes | 256 | 1 per byte | Sequences are long, and the model spends its capacity on spelling |
| Words | Unbounded | 1 per word | Any word not seen in training has no id |

Byte pair encoding (BPE) sits between them. A frequent word becomes one
token, and a rare word is spelled out in a few pieces. The smallest pieces
are single bytes, so every possible string has an encoding. There is no
"unknown" token.

## The algorithm

Start with the text as UTF-8 bytes, so the initial vocabulary is the 256 byte
values. Then repeat:

1. Count every pair of adjacent tokens.
2. Give the most frequent pair a new id.
3. Replace that pair with the new id everywhere.

Each round adds one token to the vocabulary and shortens the text. After
`vocab_size - 256` rounds, training is done. The tokenizer is then the list
of pairs that were joined, its *merges*, in the order they were learned. This
is the whole of it:

```python
for new_id in range(256, vocab_size):
    pairs = Counter()
    for seq in seqs:                          # the corpus, as lists of ids
        pairs.update(zip(seq, seq[1:]))
    best = max(pairs, key=pairs.get)
    seqs = [merge(seq, best, new_id) for seq in seqs]
    merges[best] = new_id
```

Encoding new text replays the merges in the order they were learned. Decoding
concatenates the bytes of each token.

## Three things the real version adds

**Split first, then merge.** A regular expression cuts the text into
*chunks*: words, numbers, runs of punctuation and whitespace. Merges happen
only inside a chunk. A token can then never be `"e. T"`, the end of one
sentence glued to the start of the next. The pattern in `SPLIT_PATTERN` is
the one GPT-4 uses. Note that a word keeps its leading space: `" time"` and
`"time"` are different tokens, and the first is far more common.

**Count distinct chunks once.** The loop above reads the whole corpus again
for every merge. After splitting, that is not needed, because few chunks are
distinct. The corpus here is TinyStories, short stories that GPT-4 wrote in
the words of a small child. Its first 64 MB contain 15.7 million chunks and
only 19,880 different ones. `Tokenizer.train` stores each distinct chunk
once, with its count, and keeps the pair counts up to date. On each merge it
touches only the chunks that contain the merged pair. Reading the 64 MB and
learning 3,837 merges takes about 5 seconds in plain Python.
`test_train_matches_textbook` checks that it learns exactly the merges of the
loop above.

**Special tokens.** `<|endoftext|>` marks the boundary between documents. It
is not learned by merging: it is cut out of the text before training and
given an id after the merges. The method `encode` maps the string
`<|endoftext|>` to that id. `encode_ordinary` reads it as plain characters,
which is what you want for text that comes from a user, who could otherwise
type a control token. The two chat markers `<|im_start|>` and `<|im_end|>`
are reserved now and used from the fine-tuning stage on, so that the
vocabulary never has to change. A vocabulary of 4,096 is therefore the 256
bytes, 3,837 merges and these three special tokens.

## Run it

```sh
uv run scripts/download_data.py
uv run scripts/train_tokenizer.py
```

The output, with most of the lines about merges left out:

```
merge   256/3837: b' Sue' (30081 occurrences)
merge  1024/3837: b' draw' (3758 occurrences)
merge  2816/3837: b' spaghetti' (590 occurrences)
merge  3584/3837: b' Poppy' (406 occurrences)
learned 3837 merges in 4.9s
saved out/tokenizer.json, vocabulary size 4096
compression on held-out stories: 4.04 bytes per token
Once |  upon |  a |  time | , |  there |  was |  a |  little |  girl |  named |  Lily | .
To | ken | iz | ation |  of |  un | f | am | il | i | ar |  words | : |   | x | y | l | oph | one | , |   | 2 | 0 | 2 | 6 | .
```

What to notice:

- The first merges are letter pairs (`" t"`, `"he"`, `" a"`), and `" the"`
  arrives at merge 7. Late merges are whole words that occur a few hundred
  times.
- In stories like those it was trained on, a word is about one token, and a
  token covers 4.04 bytes on average. The model will read sequences a quarter
  as long as the bytes.
- Words the corpus never used fall apart into small pieces. The tokenizer is
  fitted to its corpus, as the model will be. This one is good at children's
  stories and poor at everything else.

`out/tokenizer.json` is readable: a list of id pairs, where entry `i` is the
pair that became token `256 + i`.

## Choosing the vocabulary size

A larger vocabulary gives shorter sequences, but each token is seen less
often in training. The model's embedding table also grows: it holds one row
of `dim` numbers for every token.

![Bytes per token and occurrences of the token learned last, for six vocabulary sizes](figures/tokenizer-vocab.svg)

The left panel is what a larger vocabulary buys. Tokens get longer quickly at
first, and then the gain levels off: 4.04 bytes per token at 4,096 tokens,
and only 4.20 at four times that size. The right panel is what it costs. At
4,096 tokens, the token learned last is used 358 times in 64 MB of training
text. At 16,384 it is used 3 times, and a model cannot learn what a token
means from 3 examples. (`scripts/bench_tokenizer.py` measures both.)

TinyStories draws on a small set of words: with 4,096 tokens, 97% of the
words in held-out stories, which the tokenizer was not trained on, are a
single token. With the model of the next stage, the embedding table then
holds 1.6M (million) of 14.2M parameters. With GPT-2's vocabulary of 50,257
it would hold 19M, more than the rest of the model.

The vocabulary also fits in 16 bits per token, which is how the encoded corpus
is stored on disk.

## Exercises

1. Train with `--vocab-size 512 --out out/tokenizer-512.json` and with
   `--vocab-size 16384 --out out/tokenizer-16384.json`. (Without `--out` they
   replace the tokenizer that the later stages use.) How do the bytes per
   token change? `scripts/bench_tokenizer.py` prints how often the token
   learned last is used in each case. What does that say about how well the
   last tokens can be learned?
2. Replace `SPLIT_PATTERN` with `r"(?s).+"`, so that the whole text is one
   chunk. In Python, call `Tokenizer.train` on the first 50,000 characters of
   `data/tinystories/train.txt` with a vocabulary of 512. Look at the merges:
   which tokens now span a word boundary? Why is training so much slower?
3. Encode `"hello<|endoftext|>"` with `encode` and with `encode_ordinary`.
4. Find a string where `decode(encode(s)) == s` holds but decoding the two
   halves of the id list separately does not give the two halves of `s`.

## In practice

The algorithm is the same in production, and the implementation is in Rust or
C++ for speed. OpenAI's `tiktoken` and Hugging Face's `tokenizers` implement
byte-level BPE as described here. GPT-4, Llama 3 and Qwen use it with
vocabularies of 100k to 150k tokens, trained on web-scale text in many
languages. Llama 2 and Gemma use SentencePiece, which merges Unicode
characters rather than bytes and needs a fallback for characters it has not
seen.

A model and its tokenizer are inseparable. Weights trained with one
vocabulary are meaningless with another, which is why loading a published
model later starts with loading its merges into this class.

## References

- Gage (1994), A New Algorithm for Data Compression, The C Users Journal 12(2). Byte pair encoding as a compression scheme: replace the most frequent pair of bytes by a new byte, and repeat.
- Sennrich, Haddow and Birch (2015), [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). Byte pair encoding turned into a tokenizer: the merges learned from a corpus give a vocabulary of word pieces, so that no word is unknown.
- Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), OpenAI. GPT-2. Its tokenizer runs BPE over raw bytes, which is the scheme of this stage.
- Kudo and Richardson (2018), [SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://arxiv.org/abs/1808.06226). SentencePiece, the other widely used family of subword tokenizers, trained on raw sentences without splitting them into words first.
- Karpathy, [minbpe](https://github.com/karpathy/minbpe). A minimal BPE tokenizer written to be read, and the model for how this stage is laid out.
- OpenAI, [tiktoken](https://github.com/openai/tiktoken). The tokenizer library of the GPT models. The pattern that splits text into chunks here is the one of its GPT-4 encoding.
