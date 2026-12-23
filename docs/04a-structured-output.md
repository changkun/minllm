# 4a. Structured output

Code: [`minllm/constrain.py`](../minllm/constrain.py),
[`minllm/automaton.py`](../minllm/automaton.py),
[`minllm/schema.py`](../minllm/schema.py),
[`minllm/inference.py`](../minllm/inference.py) ·
Scripts: [`scripts/evaluate_structured.py`](../scripts/evaluate_structured.py),
[`scripts/bench_constrain.py`](../scripts/bench_constrain.py) ·
Tests: [`tests/test_constrain.py`](../tests/test_constrain.py),
[`tests/test_automaton.py`](../tests/test_automaton.py),
[`tests/test_schema.py`](../tests/test_schema.py) ·
Results: [`runs/structured/`](../runs/structured/)

This is a side topic of [stage 4](04-inference.md), not a step of the
pipeline. Stage 4 picked every token from the model's whole prediction. A
program that reads the reply often needs a text of a fixed form, for example a
JSON object with the same two keys every time. A prompt can only ask for the
form, and the model may ignore it. This note makes the form certain, with one
change to stage 4's loop. Before a token is picked, every token that would
take the text out of the form is ruled out.

It can hold the tool calls of [6a](06a-tool-calling.md) to their form. Many
hosted models offer the same thing under the name "structured output".

## Asking is not enough

The 0.5B model of stage 5 gets the test problems of GSM8K, a set of school
mathematics problems, and is asked for each answer as a JSON object:

```
Answer with a JSON object and nothing else, in this form:
{"reasoning": "<your work>", "answer": <number>}
```

Of its 1,319 replies, 23.7% are JSON, and 18.4% have the two keys with a
string and a number. Most of the rest do not try. They begin "To determine how
much Janet makes..." and solve the problem in prose, the way the model was
trained to answer a math problem. Some of them are right, but a program that
reads the reply as JSON gets nothing from them. Counting only replies that
have the form, 7.5% of the problems are solved. The same model solves 46.8%
when it may write as it likes and end with `#### <number>` (stage 7).

## The idea

At every step the model gives every token a score, and stage 4 picks one. To
keep a reply in a form, the loop has to know at every step which tokens may
come next. It sets the scores of all others to minus infinity before the pick.
The model still chooses among what is left, by its own scores.

`inference.stream`, the generation loop of stage 4, takes one more argument
for this, `allow`. Before every step it is called with the tokens picked in
the step before, and returns which tokens are allowed in every row of the
batch. All others get a probability of zero. Everything else about generation
stays as it was.

What is left is to find the allowed tokens fast. The form may be "a JSON
object with a string `reasoning` and a number `answer`". The vocabulary has
151,665 tokens, and many of them are several characters long.

## A form as an automaton

A JSON schema is a description of an object: its keys, and what kind of value
each one has. `schema.regex` turns it into one regular expression that matches
every text of the form and no other. For the form above it writes the
expression below. As in the chat template's own JSON, one space follows every
colon and comma:

```
\{"reasoning": "(CHARACTER)*", "answer": -?(0|[1-9][0-9]*)(\.[0-9]+)?\}
```

A CHARACTER is any printable character but a quote or a backslash, also one of
several bytes in valid UTF-8, or an escape such as `\n`.

A regular expression can be turned into a deterministic automaton (Rabin and
Scott, 1959). This is a machine that reads a text byte by byte and is always
in one of a fixed number of states. It is a table with a row for every state
and a column for every byte. An entry says which state the byte leads to, or
that the byte is not allowed there. `automaton.Automaton` builds the table in
two textbook steps. The first automaton may be in several states at once, and
has one small piece per part of the expression (Thompson, 1968). In the
second, each state stands for a set of states of the first. For the form above
the table has 68 rows.

The table answers two questions with one lookup per byte. Can the text so far
still become a text of the form? It can if every byte of it was allowed. Is it
complete? It is if the last byte led to one of the states that are marked as
an end, the accepting states.

## From bytes to tokens

A model does not write single bytes. Its tokens are pieces of text, and in
Qwen's vocabulary a piece can be 128 bytes long: `{"` is one token, and so is
` reasoning`. In a given state, a token is allowed if all of its bytes can be
read one after another. It then leads to the state after its last byte.

`constrain.Index` works that out once per state, for the whole vocabulary at
the same time: all tokens walk through the table together, one byte at a time.
(It walks 151,936 of them, one for every score the model gives. The last 271
stand for no text and are never allowed.) The result is, for every state, the
state each token leads to. During generation the allowed tokens of a state are
then looked up. Each such mask is made once and kept on the GPU. This is the
method of Outlines (Willard and Louf, 2023).

The form is certain only if two details are right.

**Control tokens are never text.** `<|im_end|>` ends a turn. It is allowed
only where the text is complete. So a reply cannot stop in the middle of the
form, and must stop at its end.

**A reply can run out of tokens.** A reply that the length limit cuts off in
the middle does not have the form. So the index also counts, for every state,
the fewest tokens that reach the end of the form. `constrain.Constraint`
allows a token only if the tokens that remain after it still suffice. Near the
limit a reply is led to its nearest end. The count has to be in tokens,
because bytes say something else: the shortest text of the form above is 30
bytes and 11 tokens.

`tests/test_constrain.py` lets a model that was never trained, which picks
tokens almost at random, answer under the constraint. It checks that every
reply is JSON of the schema, at any temperature, and even when the limit is
the fewest tokens that the form needs.

## What it does to the answers

With the constraint every reply has the form: 100% of them, against 18.4% when
it is only asked for. Whether the answer is right depends on the form more
than on the constraint. Here are four forms, each once asked for in the prompt
and once enforced:

![Replies in the form and right answers, for four forms, asked and held to](figures/structured-forms.svg)

Each row is a form. The first two columns are for replies that were only asked
for it, and the last for replies held to it:

| The reply is | Asked: in the form | Asked: right | Held to it: right |
|---|---|---|---|
| a JSON object, reasoning then answer | 18.4% | 7.5% | 29.5% |
| a JSON object with the answer alone | 97.6% | 7.6% | 7.6% |
| a JSON object, answer then reasoning | 66.3% | 4.7% | 7.5% |
| free text, then the answer as JSON on the last line | 50.6% | 26.5% | 34.6% |
| free text, then `#### <number>` (stage 7) | | 46.8% | |

With this many problems, a share of right answers is certain only to within
1.1 to 2.7 points to either side (95% intervals).

**The answer alone is a guess.** `{"answer": 18}` leaves no room to work the
problem out. The model solves 7.6%, whether it is asked for this form or held
to it. That is what it gets right without working anything out.

**So is the answer first.** With the answer before the reasoning, the
reasoning comes after the answer is written and cannot change it. Held to that
order the model solves 7.5%, as with no reasoning at all. A model writes the
keys in the order of the schema, so a schema that puts the answer first asks
for a guess.

**Reasoning inside a string is cramped.** Held to the first form, the model
reasons in the JSON string and solves 29.5%. That is four times as much as
when it was only asked, since now every reply counts. But a string allows no
line break, only the escape `\n`, and the model's reasoning gets short. The
median is 108 tokens, about half of what the model writes when it is free.

**Free text, then the form, comes closest**: 34.6%, still 12 points short of
stage 7. Here the constraint has a cost of its own. A reply may stop only
right after its JSON line, and the model often wants to stop elsewhere. When
it is only asked for this form, half of its replies end in another way. Some
have the answer in `\boxed{}`, as it was trained to give it. Some add a
closing remark after the JSON, and some put the JSON behind "The answer is:"
on the same line.

Not allowed to stop there, the model goes on, repeats itself, and runs into
the limit of 512 tokens. Close to the limit, the constraint makes it finish
with a JSON line at once. That happens to 489 of the 1,319 replies, against 88
when the form was only asked for. Of those 489, 4.9% are right. Of the others,
52.0% are.

The constraint makes the form certain and says nothing about the content. A
form that the model would not have chosen pushes it into texts it writes
badly. A form works well if it leaves room to reason, puts the reasoning
before the answer, and ends where the model would end.

## What it costs

There are two costs: building the index, once per form, and finding the
allowed tokens at every step.

For the form with reasoning and answer, 68 states, building the index takes
1.1 seconds. For the answer alone, 20 states, it takes 0.1 seconds. A server
keeps the index of a schema it has seen.

`scripts/bench_constrain.py` measures the cost of the steps. It writes 256
tokens for each of 64 prompts, with and without a constraint. The constraint
allows nearly every token, so that the model does the same work either way.
Each case runs three times in a fresh process, and the fastest counts:

```
free: 8.3s for 256 steps of 64, 1967 tokens per second
constrained: 8.5s for 256 steps of 64, 1917 tokens per second
slower by 3%; wrote runs/bench/constrain-mps.json
```

The constraint costs 3%. At every step, Python looks up the state of every
row, picks out its mask and stacks the masks. The mask of a state is made once
and then used again.

## Run it

```sh
uv run scripts/download_qwen.py                                         # stage 5's model, if it is not there yet
uv run scripts/evaluate_structured.py --form thinking                   # asked in the prompt
uv run scripts/evaluate_structured.py --form thinking --constrain       # held to the form
uv run scripts/evaluate_structured.py --form answer --constrain         # {"answer": <number>} and nothing else
uv run scripts/evaluate_structured.py --form answer-first --constrain   # the answer before the reasoning
uv run scripts/evaluate_structured.py --form reason-then-answer --constrain   # free text, then the answer as JSON
uv run scripts/bench_constrain.py                                       # the cost of a constraint
```

Each form, with `--constrain` or without, takes the 1,319 test problems of
GSM8K and writes `runs/structured/<form>-<asked|constrained>.json`. The last
command measures the cost of the steps.

## Exercises

1. Let the last form stop after any line that is the JSON object, instead of
   only at the very end, by changing the expression. How many replies still
   run into the limit, and what is the score?
2. Put the form's description into the system prompt as well as the user's.
   Does asking harder raise the share of replies in the form?
3. Allow plain line breaks inside the reasoning string, as well as the escape
   `\n`. Do the replies get longer, and the score higher?
4. Add a key `"steps": [...]`, an array of strings, before the answer. Does
   reasoning in steps do better than reasoning in one string?
5. Sample with temperature 1, held to the first form. The runs above always
   take the likeliest token. How often is the answer right now, and how often
   do five samples agree?
6. Time `constrain.Index` for a schema with an `enum` of a hundred names.
   How many states does its automaton have, and how long does it take?

## In practice

- **Where it is found.** Hosted models offer it as "JSON mode" or "structured
  outputs", and the servers vLLM, SGLang and llama.cpp as `response_format` or
  guided decoding. What the open ones do is what this note does. A schema or a
  grammar, a set of rules for building texts, becomes an automaton, and the
  automaton gives a mask per step. Libraries for it are Outlines and XGrammar,
  and llama.cpp has its own format for grammars, GBNF.
- **Grammars reach further.** JSON with objects inside objects to any depth
  cannot be described by a regular expression. It needs a grammar whose rules
  may use themselves, and an automaton with a stack that remembers what is
  still open. XGrammar makes that nearly as fast as the simple case, because
  most tokens can be decided without looking at the stack.
- **The mask is computed while the model runs.** A serving system can build
  the mask for the next step on the CPU while the GPU computes the scores. The
  constraint then adds almost no time.
- **Token boundaries matter.** A constraint can only rule tokens out, and the
  remaining ones may split the text where the model would not have. A word it
  would write as one token then has to be written in pieces. The model sees
  text it rarely saw in training, and does worse. Beurer-Kellner et al.
  measure this and correct for it.
- **Choosing the form matters more than enforcing it.** Which keys come first,
  whether there is room to reason, and whether the model may end where it
  wants made the difference in the table above. A common recipe is the last
  form here: reason freely, then fill the form. Another is to call the model
  twice, once to reason and once to fill the form.

## References

- Thompson (1968), [Programming Techniques: Regular expression search algorithm](https://doi.org/10.1145/363347.363387). A regular expression compiled into an automaton that may be in several states at once.
- Rabin and Scott (1959), [Finite Automata and Their Decision Problems](https://doi.org/10.1147/rd.32.0114). Such an automaton turned into a deterministic one whose states are sets of its states.
- Willard and Louf (2023), [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702). Outlines: a regular expression's automaton, indexed by the tokens of the vocabulary, as the mask of every step.
- Geng et al. (2023), [Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning](https://arxiv.org/abs/2305.13971). Constraints by a grammar, which reaches beyond regular languages, for tasks with structured outputs.
- Beurer-Kellner, Fischer and Vechev (2024), [Guiding LLMs The Right Way: Fast, Non-Invasive Constrained Generation](https://arxiv.org/abs/2403.06988). What a constraint does to the model's distribution where token boundaries and the form disagree.
- Dong et al. (2024), [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100). Grammar-constrained decoding fast enough for serving, as used in vLLM and SGLang.
- Tam et al. (2024), [Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models](https://arxiv.org/abs/2408.02442). Reasoning held to a format gets worse, and less so when the format leaves room for it.
- Gerganov et al., [GBNF grammars in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md). Constrained decoding by a grammar in a widely used local runtime.
- Bray (2017), [RFC 8259: The JavaScript Object Notation (JSON) Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259). What a JSON text is, which `schema.py` writes as an expression.
- Yergeau (2003), [RFC 3629: UTF-8, a transformation format of ISO 10646](https://www.rfc-editor.org/rfc/rfc3629). The well-formed byte sequences of UTF-8, which the expression for a string allows and no others.
