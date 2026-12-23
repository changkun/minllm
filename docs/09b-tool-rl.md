# 9b. Reinforcement learning with a tool

Code: [`minllm/tools.py`](../minllm/tools.py) (`rollout`),
[`minllm/rl.py`](../minllm/rl.py) ·
Script: [`scripts/grpo.py`](../scripts/grpo.py) (`--task gsm8k-tools`) ·
Tests: [`tests/test_tools.py`](../tests/test_tools.py),
[`tests/test_rl.py`](../tests/test_rl.py) ·
Results: [`runs/rlvr/`](../runs/rlvr/)

This is a side topic of [stage 9](09-rlvr.md), not a step of the pipeline.
Give a model a calculator, let it solve a math problem with it, and reward it
when the final number is right. This note does that with the 0.5B model and
GSM8K, a set of school math problems. Published models such as Search-R1 and
ReTool learned to use their tools in this way. Here it does not raise the
score, and the note looks at what changed instead.

The model comes from [6a](06a-tool-calling.md). There it was fine-tuned on
GSM8K's solutions with every calculation turned into a call to a calculator.
It learned to call 3.4 times a problem, always in the right format, and
solved no more problems than before. It chose the wrong things to calculate,
and a calculator cannot fix that. Fine-tuning showed the model where calls
go, but never whether a call helped.

GRPO, the reinforcement learning of stage 9, does give that signal. It
samples several replies to a problem and makes those with a higher reward
more likely. Here the calls run while the replies are sampled. The reward
then judges the whole conversation: what the model wrote, what it asked the
tool, and what it made of the result.

## A reply in several turns

A sampled reply now has several turns. The model writes up to a call, the
tool returns a result, and the model goes on, until it answers without a
call. The notes on the right say who wrote each part:

```
<|im_start|>assistant
Natalia sold 48/2 =
<tool_call>
{"name": "calculate", "arguments": {"expression": "48/2"}}
</tool_call><|im_end|>                       the model's tokens
<|im_start|>user
<tool_response>
24
</tool_response><|im_end|>                   the tool's, and the format's
<|im_start|>assistant
24 clips in May. ...                         the model's again
```

`tools.rollout` samples a batch of such conversations at once. In each round
it generates the next turn of every open conversation, runs the calls in it
and writes the results back. A conversation without a call is finished. Two
things differ from 6a's `tools.run`, which is used for evaluation:

- **The token ids are kept as sampled.** `run` stores each turn as text and
  encodes the whole conversation again for the next round. That can change
  the ids. For example, the model may write a space and a word as two tokens,
  and encoding the text again gives one. The policy gradient has to be
  computed on the tokens the model really chose. So `rollout` appends the
  sampled ids, and encodes only the tool's turn.
- **Every id is marked as the model's or not.** The model reads the tool's
  results and the chat format around them, but is never trained on them. It
  did not choose them, and training on them would teach it to predict the
  calculator's output. `rl.batch` takes these marks and sets the other
  targets to -100, the value the loss ignores, as stage 6 does for the
  prompt.

`test_rollout_keeps_the_sampled_ids` compares the result with the
conversation as `tools.encode` writes it. The ids are the same, and the
marked tokens are exactly those that fine-tuning would learn.

## GRPO from 6a's model

The run has the settings of stage 9 and starts from 6a's model. It makes 60
iterations, each with 8 training problems and 8 sampled replies to each. It
trains LoRA adapters, small added matrices, without a KL penalty. The reward
is 1 for the right final number and 0 otherwise. The median iteration took
3.6 minutes, against 20 seconds in stage 9. This run shared the GPU with two
others, so the time says little about the cost of the tool.

![Held-out score, sampled replies that are right, and calls per reply over 60 iterations, against stage 9's run](figures/tool-rl-curves.svg)

**The training reward rises as in stage 9.** The share of sampled replies
that are right went from 32% in the first 20 iterations to 51% in the last
20. In stage 9 it went from 31% to 52%. Both runs drew the same 8 problems at
every iteration, and with so few, the share depends a lot on which problems
came up.

The held-out score comes from 200 problems that are never trained on. In
stage 9 it rose from 46.5% to 54%, and here it went from 47.5% to 43.5%. On
200 problems, either change could be noise. The test set decides:

![GSM8K test problems solved before and after GRPO, with the tool and without it](figures/tool-rl-test.svg)

```
out/sft-gsm8k-tools-lora       37.5% ± 2.6%
out/grpo-gsm8k-tools           38.2% ± 2.6%
difference +0.8%, 95% interval -1.7% to +3.2%: within noise
```

**GRPO did not move the score.** The two starting models are a point apart,
36.6% and 37.5%. Stage 9's model gained 5.9 points, with an interval of 3.2
to 8.5, and this one gained 0.8. Afterwards the model without the tool is
ahead by 4.3 points, with an interval of 1.5 to 7.2. The run did change which
problems the model solves: 133 turned right and 123 turned wrong. In stage 9
these were 200 and 122.

**The calculator had not already fixed what GRPO fixes.** One guess is that
stage 9's GRPO taught the model to compute more carefully, which a model with
a calculator does not need. The replies speak against it. Stage 9's GRPO
turned 200 problems right. In 28 of them the reply before had a calculation
written wrong, and in the other 172 `tools.written_calculations` finds none.
So the gain was mostly in choosing what to calculate, where a calculator does
not help. One run of each kind cannot say why GRPO gained less with the tool.

**The model learned to call less.** Calls per test problem fell from 3.38 to
3.11, and problems with a call from 98.6% to 97.3%. The model's own part of a
reply became shorter in training, from 173 tokens in the first 20 iterations
to 150 in the last 20. In stage 9 it went from 103 to 99 on the same
problems. The calculations it writes out are as often right as before: 47 of
2,250 are wrong, against 49 of 2,517. It still depends on the tool. When
every call fails, it solves 9.7%, 28.5 points less.

## Run it

The first command trains 6a's model and can be skipped if you have it. The
last one also needs the evaluations of stage 9.

```sh
uv run scripts/finetune.py --task gsm8k-tools --lora 16 --accumulate 2   # 6a: the model that calls
uv run scripts/grpo.py --task gsm8k-tools                                # 60 iterations, 5.8 hours beside two other runs
uv run scripts/evaluate_tools.py --model out/grpo-gsm8k-tools
uv run scripts/evaluate_tools.py --model out/grpo-gsm8k-tools --no-execute
uv run scripts/analyze_tools.py                                          # the comparisons, problem by problem
```

## Exercises

1. Charge a small cost for every call in the reward. Does the model call
   less, and which calls does it give up?
2. Start GRPO from the published model with the tool in its prompt, without
   6a's fine-tuning. In 6a that model called in 5.9% of the problems, with
   the markers written as Qwen's tokenizer writes them. Can reinforcement
   learning alone teach it to call?
3. Train on the tool's tokens too, without the marks. What does the model
   learn to predict, and what does it do when a call fails?
4. Let the calculator fail on a tenth of its calls during training. Does the
   model learn to recover from an error?
5. Give the reward for the right final number only when every calculation
   written in the reply is also right, as `tools.written_calculations`
   checks them. Does it change what the model calls?

## In practice

- **Other tools work the same way.** Search-R1 runs a search engine while the
  replies are sampled, and ReTool a program that executes code. The reward
  comes at the end, and the tool's output is left out of the loss, as here.
- **Format first, then reinforcement learning.** In ReTool, as here, the model
  learns the form of a call from fine-tuning. Reinforcement learning then
  teaches it when to call and what to make of the result.
- **Tools have to run in parallel.** A training step waits for every tool call
  of every reply. So the tools run in many sandboxes, closed-off places on a
  machine, at the same time. Sampling and training are often on separate
  machines.
- **One reward covers many turns.** The reward judges the whole conversation,
  and every token the model wrote shares it. When the final answer is many
  steps away, single steps can be rewarded too, by a program or a model.

## References

- Shao et al. (2024), [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). GRPO.
- Schick et al. (2023), [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761). Calls kept in the training text where their results helped.
- Yao et al. (2022), [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). Reasoning, calls and their results interleaved in one reply.
- Qian et al. (2025), [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958). Reinforcement learning for tool calls, and what to reward.
- Jin et al. (2025), [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516). A search engine called while the replies are sampled, with its results left out of the loss.
- Feng et al. (2025), [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536). Code run while the replies are sampled, after fine-tuning on calls first, as here.
