# Changelog

What changed in each update, the latest first.

## December 23, 2026

Release v1.2.0. Every note is easier to read, and statements that went further
than their measurements or sources are corrected.

- **Corrected:** The exercise on vocabulary sizes in [stage 1](01-tokenizer.md)
  replaced the tokenizer that later stages use. Its commands now write to files
  of their own. [Stage 2](02-model.md) said that the MLPs hold about the same
  share of the parameters in large models. The share is similar or higher.
- **Corrected:** [2a](02a-moe.md) tied the 31% of dropped work to the block
  with two overloaded experts. That share is over all eight blocks. In block 3,
  which has the two experts, more than half is dropped.
- **Corrected:** [2b](02b-context.md) defined the gain from the first copy of a
  passage with the wrong sign. It is the loss after a different passage, minus
  the loss on the second copy.
- **Corrected:** [2c](02c-latent-attention.md) called multi-query attention
  hardly faster than full multi-head attention. It is a quarter faster.
- **Corrected:** [3b](03b-data.md) said that FineWeb's models got worse when
  copies were removed across all its crawls. They hardly gained. They gained
  clearly when copies were removed within each crawl only.
- **Corrected:** 3b also took all five rules for a page from MassiveText. The
  test for plain ASCII letters was added here. The page said that each model is
  best on the text it was trained on. It now says this only of the model trained
  on raw pages.
- **Corrected:** [3c](03c-scaling.md) said that every size was trained at every
  budget. It was 20 of the 32 combinations. Attention over the window adds 9 to
  18 percent to the cost, where the page said a few percent. The lowest possible
  loss of 1.16 comes from the fitted law, and the lowest measured one is 1.433.
- **Corrected:** 3c also tied the largest misses of the law to short training.
  Short training alone does not explain them. In the third exercise the law
  picks a run that reads the text 1.9 times, where the page said several times.
- **Corrected:** [Stage 4](04-inference.md) said that the cache changes nothing
  for one sequence on the GPU. It does not help, and the run with it took 19
  percent longer. With 64 sequences each one runs at about half speed. The page
  said that each slows down a little.
- **Corrected:** [4b](04b-speculative.md) said at the start that the text is
  exactly what the model alone would write. On a GPU in 16-bit floats, rounding
  can still change a reply.
- **Corrected:** [Stage 5](05-pretrained.md) described a published model as
  three files. It has three parts, and the tokenizer comes in two files. The
  output layer takes a large part of the remaining training memory, where the
  page said all of it. In [stage 6](06-finetuning.md) LoRA takes a little over
  half the memory, where the page said half.
- **Corrected:** [Stage 7](07-evaluation.md) said that `lm-evaluation-harness`
  has several hundred benchmarks. It has more than 60, with hundreds of
  subtasks.
- **Corrected:** [7a](07a-multiple-choice.md) said that MMLU's subjects start at
  high school. They start at elementary mathematics. The two corrections for the
  length and the wording of an option add 2.4 and 3.4 points. The page said a
  point or two.
- **Corrected:** [Stage 8](08-rlhf.md) said that reward and taste are higher
  without the penalty. That holds for most of the run. The page also said that
  real comparisons are at least as noisy as the simulated ones. It now gives a
  measured number: InstructGPT's annotators agreed on about 73% of them.
- **Corrected:** [8a](08a-safety.md) was corrected and extended, mostly in the
  sections "What is measured" and "In practice".
- **Corrected:** [8b](08b-dpo.md) said that the loss falls to 0.05 and that the
  model separates all pairs. Over the last five steps the loss averages 0.11,
  and nearly all pairs are separated. The option of `trl` that adds the right
  reply's loss is now `loss_type=["sigmoid", "sft"]`, where the page named
  `rpo_alpha`.
- **Corrected:** [Stage 9](09-rlvr.md) said that its KL penalty is that of stage
  8. It has half the weight. The published model's replies are three to four
  times as long, where the page said four.
- **Corrected:** [9c](09c-reasoning.md) said that its first run follows the
  training of DeepSeek-R1. It is close to that of DeepSeek-R1-Zero. The finding
  that imitation beats reinforcement learning comes from two copies of one 32B
  model, where the page spoke of small models.
- **Corrected:** [10a](10a-quantization.md) said that a model falls apart below
  4 bits. That holds for the 0.5B model. The 14M model loses only 0.079 at 3
  bits. Groups of 16 are never the best by more than noise, where the page said
  that they never win.
- **Corrected:** Several statements about "every" or "most" models, servers and
  tools now cover fewer of them. They are in stages 2 and 10, 4c, 7a, 7b and
  [9b](09b-tool-rl.md).
- **New:** 3b says how FineWeb tested its filters, and that it kept three of its
  own 16. [6a](06a-tool-calling.md) counts the wrong replies in which every
  calculation is right, 710 of 836. [7b](07b-judge.md) says how often GPT-4
  agreed with human experts, 85%, and the experts with each other, 81%.
- **New:** The section on running a note names the models it needs from earlier
  notes. 4b lists the download of the 7B model.
- **Wording:** All notes are written in plainer sentences. Most open with what
  they do and find, and terms are explained at their first use. A line before
  many tables says what a row is.
- **Figures and films:** Labels stand clear of lines, and small shares have a
  decimal. The comparison in 8b now says that self-training learned from replies
  to 960 problems, where it said 480. The captions of the films of stages 4, 5,
  6 and 10 agree with the corrected notes.

## December 6, 2026

- **New:** The book has a Chinese edition: the landing page, all ten stages and
  all 18 side topics. The plots and the interactive figures have Chinese labels.
  The films are on the English pages only.

## December 5, 2026

Release v1.1.4.

- **New:** The site carries the book's name, *A Language Model from Scratch*. It
  is also at changkun.de/minllm.

## October 16, 2026

Release v1.1.3.

- **New:** [2c](02c-latent-attention.md) gives the scores that DeepSeek-V2
  published for the kinds of attention. It also says what latent attention would
  need to gain on a laptop.
- **New:** [4c](04c-continuous-batching.md) says what would let the running
  batch end sooner, and how a reply can be made independent of its batch. It
  also gives the gains that Orca, vLLM and Sarathi-Serve measured.

## October 15, 2026

Release v1.1.2.

- **New:** Side topic [4c](04c-continuous-batching.md), with a film: requests
  join and leave a batch while it runs. The server of [stage 10](10-stack.md)
  now answers in this way.

## October 14, 2026

Releases v0.5.5 to v1.1.1, with v1.0.0 among them. Five side topics came out on
this day, and the earlier notes were corrected.

- **Corrected:** [2b](02b-context.md) gave the gain from seeing a passage once
  as about 0.2 for the story model. It is 0.33 when the passage returns after 64
  tokens.
- **Corrected:** [Stage 3](03-pretraining.md) said that Adam steps by the ratio
  of its two averages. It divides by the square root of the second. The
  plain version runs at 32.5k to 32.6k tokens per second and the default at
  122.5k to 125.5k. The page gave 23k to 28k and 91k to 120k. The losses of the
  check after 300 steps are 2.4977 and 2.4960, where it gave 2.5092 and 2.5101.
- **Corrected:** [3a](03a-distillation.md) said that the teacher spreads its
  prediction over 6 tokens. It gives more than 1% to 6 tokens on average. The
  stories that stage 3 uses were written by GPT-4 alone.
- **Corrected:** [3c](03c-scaling.md) called its three budgets a decade apart.
  Together they span one decade.
- **Corrected:** [Stage 4](04-inference.md) said that a prompt gives the same
  output alone and in a batch. That holds in 32-bit floats on the CPU. In 16-bit
  floats on the GPU a reply can change.
- **Corrected:** [4a](04a-structured-output.md) gave all intervals as about 2.5
  points. They are 1.1 to 2.7 points.
- **Corrected:** [Stage 5](05-pretrained.md) said that Qwen3-0.6B differs from
  Qwen2.5 in two ways. There is a third: it has no bias on queries, keys and
  values. In [stage 6](06-finetuning.md) the memory pool grows to 17.6 GB after
  10 steps and 22.3 GB after 50. The page said 14 GB after 10 and 25 GB
  after 60.
- **Corrected:** [6a](06a-tool-calling.md) said that the published model calls
  the calculator in 0.5% of the problems and solves 40.2%. That is with the
  markers spelled out. With the model's own markers it calls it in 5.9% and
  solves 41.5%.
- **Corrected:** [Stage 7](07-evaluation.md) now says that its interval does not
  cover batching. In two runs with different batches, one model solved 48.6% and
  46.6% of the same 500 problems.
- **Corrected:** [7a](07a-multiple-choice.md) said that written replies and
  letters score the same on the questions that can be read. The letter is right
  on 54.2% of them, and the written reply on 48.3%.
- **Corrected:** [7b](07b-judge.md) now gives the length preference of the 1.5B
  judge too. It picks the longer story in 53% of the pairs.
- **Corrected:** [Stage 8](08-rlhf.md) said that reward models are now used only
  as judges. They also give the reward for a round of training after DPO.
  In [8a](08a-safety.md) the sections "What is measured" and "Refusals mixed back
  in" were corrected.
- **Corrected:** [9a](09a-self-training.md) said that STaR trains on all replies
  kept so far. It trains each round on the replies of that round. The two rounds
  on math took 77 and 79 steps, where the page said 77 each.
- **Corrected:** In [stage 10](10-stack.md) the merged model takes 2.0 GB, where
  the page said 1.9. MLX writes 1,854 tokens per second, where it said 669. On
  macOS vLLM runs on the CPU only, where the page said that it does not run
  natively. In [10a](10a-quantization.md) `Q4_K_M` keeps some matrices at 6 bits
  and the rest at 4.
- **New:** Five side topics, each with a film. [2c](02c-latent-attention.md) is
  on latent attention, and [4b](04b-speculative.md) on speculative decoding.
  [8b](08b-dpo.md) uses DPO on math problems, and [9b](09b-tool-rl.md) uses
  reinforcement learning with a tool. [9c](09c-reasoning.md) is on reasoning
  models.
- **New:** The table of tools in stage 10 has a row for every side topic.
- **New:** The commands of all notes run from a fresh copy of the code. Your
  results go to a folder of their own, and the published ones stay as they are.

## October 13, 2026

Releases v0.5.0 to v0.5.4.

- **New:** Six side topics, each with a film. [2b](02b-context.md) stretches the
  model past the length it was trained on. [3c](03c-scaling.md) fits scaling
  laws to small runs. [4a](04a-structured-output.md) holds replies to a form.
  [6a](06a-tool-calling.md) teaches the model to use a calculator.
  [7b](07b-judge.md) measures a model as a judge. [8a](08a-safety.md) is about
  safety.

## October 12, 2026

Release v0.4.0.

- **New:** Two side topics, each with a film. [3b](03b-data.md) cleans web pages
  for pretraining, and [7a](07a-multiple-choice.md) measures the model on
  multiple-choice questions.

## October 11, 2026

First publication, in releases v0.1.0 to v0.3.1, with ten stages and the four
side topics 2a, 3a, 9a and 10a. The site had interactive figures, a model that
runs in the browser, the code as pages, and a film for every note.
