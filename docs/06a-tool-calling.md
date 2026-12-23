# 6a. Tool calling

Code: [`minllm/tools.py`](../minllm/tools.py) ·
Scripts: [`scripts/finetune.py`](../scripts/finetune.py),
[`scripts/evaluate_tools.py`](../scripts/evaluate_tools.py),
[`scripts/analyze_tools.py`](../scripts/analyze_tools.py) ·
Tests: [`tests/test_tools.py`](../tests/test_tools.py) ·
Results: [`runs/eval/`](../runs/eval/), [`runs/sft-gsm8k-tools-lora/`](../runs/sft-gsm8k-tools-lora/)

This is a side topic of [stage 6](06-finetuning.md) and not a step of the
pipeline. The 0.5B model works out 48/2 the way it writes any other text, by
predicting the next token, and sometimes the number is wrong. Here it learns
to hand the calculation to a calculator. At the end it calls the calculator in
almost every problem, and solves about as many problems as without it.

A model that calls a tool still only writes text. The call is text in a form
it was trained on. The program that runs the model reads the call, runs the
tool and writes the result back into the conversation, and the model goes on
from there. To use a tool well, a model needs training data in which calls and
results appear where they help. So tool calling is fine-tuning on
conversations of a particular shape.

This note uses stage 6's fine-tuning and LoRA and stage 7's evaluation. The
constrained decoding of [4a](04a-structured-output.md) allows only tokens that
keep the output in a required form. It can hold every call to the schema of
the tool, the description of its arguments, which exercise 3 tries.

## A call is text

Qwen2.5 was trained to call tools in one form. It is spelled out in the
model's chat template, the published recipe that turns a list of messages into
text. The tools are listed in the system's turn, each as a function with a
name, a description and a JSON schema of its arguments:

```
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "calculate", "description": "Evaluate an arithmetic expression and return its value.", "parameters": {...}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
```

A call is a JSON object between `<tool_call>` and `</tool_call>`. In the
published vocabulary each of these two markers is a single token, as
`<|im_end|>` is. The model writes a call and ends its turn. The program that
runs the model reads the call and runs the function. It writes the result into
the next turn, in the user's role, between `<tool_response>` and
`</tool_response>`. Then the model writes its next turn.

`tools.system_prompt` writes the tool list word for word as the template does,
and a test compares the two. The function `tools.encode` turns a conversation
into tokens, with the two markers as control tokens only in the assistant's
turns. In all other text they stay ordinary characters, for the reason stage 5
gave for `<|im_end|>`. Qwen's own tokenizer makes them single tokens wherever
they occur, also in the tool instructions of the system's turn. The option
`system_markers=True` writes that turn the same way. The plain system prompt
takes 16 tokens. With the tool listed it takes 190, or 181 with the markers as
single tokens.

## GSM8K came with a calculator

Fine-tuning needs conversations with calls in them, and GSM8K's solutions
nearly have them already. Its authors (Cobbe et al., 2021) marked every
calculation of every solution for a calculator:

```
Natalia sold 48/2 = <<48/2=24>>24 clips in May.
Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.
#### 72
```

They also ran a calculator while their model wrote: wherever the model wrote
`<<48/2=`, the calculator filled in `24>>`. Stage 6 stripped the marks and
trained on the rest. `tools.gsm8k_conversations` turns every mark into a call
instead. The text before the mark is the assistant's, and the expression goes
into a call to `calculate`. The calculator's result comes back, and the
solution goes on in the next turn.

```
<|im_start|>assistant
Natalia sold 48/2 =
<tool_call>
{"name": "calculate", "arguments": {"expression": "48/2"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
24
</tool_response><|im_end|>
<|im_start|>assistant
24 clips in May.
Natalia sold 48+24 =
<tool_call>
{"name": "calculate", "arguments": {"expression": "48+24"}}
</tool_call><|im_end|>
...
```

The 7,473 training solutions become conversations with 23,716 calls, three per
problem on average. The calculator is `tools.calculate`. It reads numbers, the
operators and parentheses with Python's parser and evaluates nothing else. Run
on the 23,716 marked expressions, it gives the marked result for every one, to
the precision the solution wrote it in.

Training uses stage 6's LoRA recipe: rank 16, 900 steps of 8 problems, the
same learning rate and the same problems. The task `gsm8k-tools` of
`finetune.py` keeps exactly the problems that the task `gsm8k` keeps. So the
two models differ in one thing: the arithmetic was written by the model or
returned by the tool. As in stage 6 only the assistant's turns are learned,
its calls included. The tool's results are context, which the model reads and
is not trained to write.

## The loop

`tools.run` answers a batch of problems in rounds. A round generates the next
turn of every conversation still open, with stage 4's batched generation. If
the turn contains calls, their results come back in a user's turn, and the
conversation stays open. A turn without calls is the answer. A malformed call
is one that is not a JSON object with a name and arguments. It gets an error
message as its result, and the model may try again.

The answer is scored as in stage 7, on what the assistant wrote outside its
calls: the number after `####`, or else the last number.

## What the tool is worth

The first test problem reads "Janet’s ducks lay 16 eggs per day. She eats
three for breakfast every morning and bakes muffins for her friends every day
with four. She sells the remainder at the farmers' market daily for $2 per
fresh duck egg. How much in dollars does she make every day at the farmers'
market?" The fine-tuned model answers:

```
<|im_start|>assistant
First find the total number of eggs the ducks lay per day: 16 eggs/day * 3 eggs/day =
<tool_call>
{"name": "calculate", "arguments": {"expression": "16*3"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
48
</tool_response><|im_end|>
<|im_start|>assistant
48 eggs
Then find the total number of eggs she eats for breakfast: 3 eggs/day * 7 days =
<tool_call>
{"name": "calculate", "arguments": {"expression": "3*7"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
21
</tool_response><|im_end|>
<|im_start|>assistant
21 eggs
Then subtract the number of eggs she eats from the number of eggs she lays to find the number of eggs she sells: 48 eggs - 21 eggs =
<tool_call>
{"name": "calculate", "arguments": {"expression": "48-21"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
27
</tool_response><|im_end|>
<|im_start|>assistant
27 eggs
Then multiply the number of eggs she sells by the price per egg to find her earnings: 27 eggs * $2/egg = $
<tool_call>
{"name": "calculate", "arguments": {"expression": "27*2"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
54
</tool_response><|im_end|>
<|im_start|>assistant
54
#### 54<|im_end|>
```

Every step is a call, and every result is read and carried on. The answer is
wrong all the same: she sells 16 - 3 - 4 = 9 eggs and makes $18. The model set
up the wrong calculations, and a calculator cannot see that.

![GSM8K solved with and without the calculator](figures/tools-results.svg)

Each row of the table is one model on the 1,319 test problems. The first
number is the share it solves, with a 95% interval: how far chance alone may
have moved the score. The second is the share of problems in which it calls
the calculator at least once.

| Model | GSM8K solved | Problems with a call |
|---|---|---|
| 0.5B as published (stage 7) | 46.8% ± 2.7% | |
| the same, told about the tool | 41.5% ± 2.7% | 5.9% |
| told, the markers in its instructions spelled out | 40.2% ± 2.6% | 0.5% |
| fine-tuned on solutions, LoRA (stage 6) | 36.6% ± 2.6% | |
| fine-tuned on solutions with calls, LoRA | 37.5% ± 2.6% | 98.6% |
| the same, every call fails | 10.4% ± 1.6% | 98.6% |

**The published model rarely uses the tool.** Told about the calculator in the
form of its own chat template and tokenizer, it calls it in 5.9% of the
problems. That is 260 calls in all, 16 of them malformed. It works out the
other problems by itself, as before. The description of the tool has a cost
all the same: the model solves 5.3 points fewer than without it (95% interval
2.7 to 8.1). How the markers in the instructions are written changes how often
it calls. With the markers spelled out as characters it calls in 0.5% of the
problems and solves 40.2%, 1.3 points fewer. That difference is within noise
(95% interval -1.0 to +3.6). Either way the model is able to call the tool and
seldom does.

**The fine-tuned model calls it almost every time.** It calls the calculator
in 98.6% of the problems, 3.4 times each. None of its 4,464 calls is
malformed, so it has learned the form completely. After a result comes back,
the model's next turn begins with that result 4,429 times out of 4,464. It
reads what the tool says.

**It solves about as many problems as before.** Stage 6's model was trained on
the same problems with the arithmetic written out. Against it the difference
is +0.8 points, with a 95% interval of -1.4 to +3.3: within noise. The reason
is that arithmetic was mostly not where the model failed.
`scripts/count_calculations.py` checks every calculation that stage 6's model
wrote out, such as "48-8+40 = 72", with the calculator. Of its 3,169
calculations 159 are wrong, in 132 of its 1,319 replies. Of its 836 wrong
replies, 710 contain no wrong calculation. Most of its wrong answers come from
setting up the wrong calculation, and a calculator carries that out
faithfully. In the conversation above, the model multiplied the eggs laid per
day by the eggs eaten for breakfast, and the calculator multiplied them right.

**When the calls fail, it fails.** With every call answered by an error, the
same model solves 10.4%. It still calls, 4.1 times a problem, gets the error,
and writes a number of its own. Of the 2,441 calculations it writes out this
way, 1,063 are wrong. In its training every result came from the tool, so it
never had to compute. Stage 6's model did have to, and 5.0% of its
calculations are wrong. So this model depends on its tool. What it falls back
on without the tool is a matter of the training data, which exercise 1 tries.

## Run it

```sh
uv run scripts/finetune.py --task gsm8k-tools --lora 16 --accumulate 2   # 86 minutes
uv run scripts/evaluate_tools.py --model out/sft-gsm8k-tools-lora        # the calls run
uv run scripts/evaluate_tools.py --model out/sft-gsm8k-tools-lora --no-execute   # every call fails
uv run scripts/evaluate_tools.py --model qwen --max-new-tokens 512 --system-markers   # the published model, told about the tool
uv run scripts/evaluate_tools.py --model qwen --max-new-tokens 512       # the same, the markers in its instructions spelled out
uv run scripts/analyze_tools.py                                          # the comparisons, problem by problem
```

## Exercises

1. Train on a mix: half the solutions with calls and half with the
   arithmetic written out, as in stage 6. With the calls failing, does the
   model fall back on its own arithmetic?
2. Train with calls on only the calculations of more than two digits. Does
   the model learn when a call is worth it?
3. Constrain every call with [4a](04a-structured-output.md): the JSON
   between `<tool_call>` and `</tool_call>` held to the tool's schema.
   No call of the fine-tuned model was malformed, but 16 of the published
   model's 260 were. Held to the schema, does the published model solve
   more?
4. Give the model a second tool, `percent(part, whole)`, and rewrite the
   training data to use it where the marks compute a percentage. Does it
   choose between the two?
5. Run GRPO from stage 9 on the fine-tuned model, with the calls run while it
   writes the answers it learns from. Does reinforcement learning fix what the
   calculator cannot? The side topic [9b](09b-tool-rl.md) runs it.

## In practice

- **The format belongs to the model.** Each family of models is trained on its
  own way of listing tools and writing calls, such as Qwen's `<tool_call>`
  tags. Serving software translates between that form and an API's `tools` and
  `tool_calls`. A model that is shown another family's format may call badly.
- **Calls are learned from many examples.** The training data of chat models
  contains conversations with tools of many kinds, collected or generated.
  Calls appear in them where they help and are absent where they do not.
  Toolformer (Schick et al., 2023) kept a call in its training text only where
  its result made the following text likelier.
- **Calls are often held to their schema** by constrained decoding, as in
  [4a](04a-structured-output.md), so that a call always parses. What the
  arguments mean is still up to the model.
- **The loop is the application.** The program that runs the model executes
  the calls. It also decides which tools are allowed, limits how many calls
  may be made, and hands back errors. Agent frameworks are this loop with more
  tools and longer conversations. ReAct (Yao et al., 2022) interleaves
  reasoning, calls and results, as the conversations here do.
- **Reinforcement learning with tools** trains on whole conversations with the
  calls run, and rewards the final answer. That can teach when to call and
  what to do with a result. Stage 9's GRPO is one method for it, and
  [9b](09b-tool-rl.md) runs it from this note's model.
- **Costs.** The tool's description is in every prompt: here it makes the
  system prompt 190 tokens long instead of 16. A conversation with calls is
  also longer to train on. The 900 steps took 86 minutes here and 10 minutes
  in stage 6, and each batch had to be split into two parts to fit in memory.

## References

- Cobbe et al. (2021), [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). GSM8K, whose solutions mark every calculation for a calculator, and the calculator that ran them during sampling.
- Schick et al. (2023), [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761). A model that learns where to insert calls to a calculator and other tools, from text in which calls that helped were kept.
- Yao et al. (2022), [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). Reasoning interleaved with actions and their observations, the shape of an agent's loop.
- Qin et al. (2023), [ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](https://arxiv.org/abs/2307.16789). Training data for tool use generated at scale, over thousands of real APIs.
- Patil et al. (2023), [Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334). A model fine-tuned to write correct calls to many APIs, and how often calls are wrong.
- Qwen Team (2024), [Qwen2.5-0.5B-Instruct chat template](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json). The format of tool lists, calls and results that the model was trained on.
