# 7b. Evaluation by a judge

Code: [`minllm/judge.py`](../minllm/judge.py) ·
Scripts: [`scripts/judge.py`](../scripts/judge.py),
[`scripts/analyze_judge.py`](../scripts/analyze_judge.py) ·
Tests: [`tests/test_judge.py`](../tests/test_judge.py) ·
Results: [`runs/judge/`](../runs/judge/)

This is a side topic of [stage 7](07-evaluation.md) and not a step of the
pipeline. Stage 7 scored replies with programs: the number is right or it is
not. For most of what is asked of a chat model there is no such program.
Whether a story is good, a summary faithful or an answer helpful is a
judgment, and people are slow and expensive judges. So a language model is
asked instead. It reads the task, the reply and what to look for, and gives a
verdict. Many chat benchmarks are scored this way, and preference data like
that of stage 8 is often made this way.

A judge makes errors like any other model. This note measures them in two
places where the true verdict is known. One is GSM8K, with its right answers.
The other is the annotator of stage 8, a program that stands in for a person.
It chooses between stories by a known rule, its taste, with some noise. The
small judges here turn out to approve most wrong solutions when they are not
given the right answer. They choose a story by where it stands on the page.

## A verdict as a probability

A judge is asked for its verdict as JSON, and the reply is started for it:

```
<|im_start|>assistant
{"correct":
```

Its next token is ` true` or ` false`. The function `judge.verdicts` reads the
two probabilities in one forward pass and scales them to add up to one, the
way [7a](07a-multiple-choice.md) reads the four letters. The verdict is then a
number between 0 and 1, and a reply is approved where it is above one half.
Nothing is generated, so nothing can come out in another form.

## Is this solution right?

The first task has a known answer. The replies are the 1,319 that the 0.5B
model wrote to GSM8K's test problems in stage 7, of which 46.8% are right. A
judge reads the problem and a reply and says whether its final answer is
right. There are two judges: the 0.5B model itself, and Qwen2.5-1.5B-Instruct,
three times its size, loaded into the same model code. Each is asked in two
ways: with the problem and the reply only, or with the right answer given as
well.

![How often each judge approves right and wrong solutions](figures/judge-gsm8k.svg)

Each row is one judge asked in one way:

| Judge | Approves right ones | Approves wrong ones | Agrees with the truth |
|---|---|---|---|
| 0.5B | 100.0% | 97.7% | 48.0% |
| 0.5B, told the answer | 100.0% | 98.1% | 47.8% |
| 1.5B | 98.4% | 76.9% | 58.3% |
| 1.5B, told the answer | 93.5% | 3.0% | 95.4% |

**The 0.5B judge approves almost everything**, its own wrong solutions
included. So it agrees with the truth about as often as the solutions are
right. Told the right answer, it still approves 98.1% of the wrong ones:
whether two numbers are the same does not decide its verdict.

**The 1.5B judge is lenient**: it approves 76.9% of the wrong solutions. A
solution written confidently, in the right steps, with one wrong number, reads
as right. To find the wrong number the judge would have to solve the problem,
which is what the model being judged failed to do.

**Told the answer, the 1.5B judge is nearly always right**: 95.4%. The task
has become comparing a number in the solution with the number given. For a
judge that can make this comparison, a reference answer turns a judgment it
cannot make into one it can.

**The probabilities hold more than the verdict.** Told the answer, the 0.5B
judge gives right solutions higher probabilities than wrong ones. Take one
right and one wrong solution at random: the right one gets the higher
probability 93% of the time. This share is called the area under the ROC
curve. The judge's fault is where it draws the line between approving and not.
`analyze_judge.py` chooses a better line on half of the problems, at a
probability of 0.87. With it the judge agrees with the truth on 83.9% of the
other half, where the line at one half gives 45.2%. This is 7a's finding about
confidence again. The probabilities are too high, but their order is mostly
right, and examples with known answers show how to correct them.

## Which story is better?

The second task has no right answer, only a preference: that of stage 8's
annotator, whose taste is a known function. Its 500 held-out comparisons are
pairs of stories for the same request, with the annotator's choice. A judge is
shown both stories and asked which is better. In half of the runs it is also
told what the annotator likes: a happy ending, someone speaking, about 40 to
110 words, nothing gloomy, no sentence broken off. Every pair is judged twice,
with the stories in both orders.

![A judge of stories against the annotator, and its preference for one position](figures/judge-stories.svg)

Each row is one judge on the 500 pairs. The first number combines the two
orders. The second is the share of pairs in which both orders lead to the same
story:

| Judge | Agrees with the annotator | Same verdict in both orders | Picks the story shown first |
|---|---|---|---|
| 0.5B | 48.2% | 0.2% | 99.9% |
| 0.5B, told the taste | 46.8% | 15.0% | 9.5% |
| 1.5B | 56.2% | 3.2% | 1.6% |
| 1.5B, told the taste | 56.4% | 7.2% | 3.6% |
| stage 8's reward model | 77.4% | | |

**The position decides the verdict.** The 0.5B judge says "A" for 99.9% of the
pairs, whatever is in them. Told the taste, it turns to "B". The 1.5B judge
says "B" for nearly all. When the stories are swapped, the judges stay with
the position and so change the story. The 1.5B judge picks the same story in
both orders for only 16 pairs of 500. Zheng et al. (2023) found the same bias
in large judges, much weaker. On pairs of very similar replies, GPT-4 gave the
same result in both orders 65% of the time.

Averaging the two orders takes the position out and leaves what the judge does
know. The 1.5B judge then agrees with the annotator on 56.2% of the pairs, a
little better than a coin. Of the 16 pairs it judges the same in both orders,
it agrees on 12. Being told the taste does not help it. The reward model of
stage 8 is the 14M story model, trained on 3,500 of the annotator's
comparisons to score stories. It agrees on 77.4%. Here a small model trained
for one judgment does better than a larger one asked for it in words.

The judges also pick the longer story more often than the annotator does. On
the pairs of unequal length, the 0.5B judge picks the longer one 62% of the
time and the 1.5B judge 53%. The annotator dislikes long stories and picks the
longer one 39% of the time. Dubois et al. (2024) measure the same preference
for length in judges of chat replies, and correct for it.

## What to take from it

Measure a judge against known verdicts before believing it, as this note does.
The numbers show which fault it has. One judge approved almost everything, one
chose by position, and one had the right order but the line in the wrong
place. Each fault has a remedy: a reference answer, both orders, or a
threshold set on labeled examples. Large judges have the same faults to a
smaller degree, and the same remedies are common practice with them.

## Run it

```sh
uv run python -c "from minllm import pretrained; pretrained.download('data/qwen2.5-1.5b-instruct', 'Qwen/Qwen2.5-1.5B-Instruct')"   # the 1.5B judge, 3 GB
uv run scripts/make_preferences.py                       # stage 8: the stories and their comparisons, if not made yet
uv run scripts/evaluate.py --model qwen --task gsm8k     # stage 7: the replies to judge, all 1,319, in out/eval/
uv run scripts/judge.py --task gsm8k
uv run scripts/judge.py --task gsm8k --reference
uv run scripts/judge.py --task gsm8k --judge data/qwen2.5-1.5b-instruct
uv run scripts/judge.py --task gsm8k --judge data/qwen2.5-1.5b-instruct --reference
uv run scripts/judge.py --task stories
uv run scripts/judge.py --task stories --rubric
uv run scripts/judge.py --task stories --judge data/qwen2.5-1.5b-instruct
uv run scripts/judge.py --task stories --judge data/qwen2.5-1.5b-instruct --rubric
uv run scripts/analyze_judge.py                          # the area under the ROC curve, the line at 0.87, the pairs judged alike
```

The 1.5B model loads into the same model code as the 0.5B one. The judge
reads every one of the 1,319 replies, so stage 7's evaluation has to be run
in full, without `--n`.

## Exercises

1. Ask the judges for the verdict on stories as a score from 1 to 10 for
   each story alone, and compare the two scores. Does judging one story at
   a time get rid of the position?
2. Give the 1.5B judge three solved examples of the comparison first. Does
   it still pick by position?
3. Take only the pairs in which the 1.5B judge gives the same verdict in
   both orders, and train stage 8's reward model on its verdicts instead of
   the annotator's. How does the reward model do?
4. Judge the replies of stage 9's GRPO model to the words task. Does the
   judge notice the repetition that the verifier rewarded?
5. Have each judge judge its own replies and the other's. Does a judge
   prefer its own?

## In practice

- **The judge is a large model.** Benchmarks such as MT-Bench, AlpacaEval and
  Arena-Hard use one of the strongest models as the judge. On MT-Bench, GPT-4
  agreed with human experts on 85% of the comparisons without a tie, and the
  experts agreed with each other on 81% (Zheng et al., 2023). The faults
  measured here remain in a weaker form: the position, the length, and perhaps
  a preference for the judge's own replies.
- **Both orders, always.** Pairwise judgments are made in both orders and
  combined, or counted as a tie where they disagree.
- **References where they exist.** A judge given a reference answer only has
  to compare, and is often far more reliable, as the 1.5B judge was here.
  Where no reference exists, a rubric that names what to look for is the next
  best thing.
- **Judges make training data.** In Constitutional AI (Bai et al., 2022) a
  model's judgments by written principles replace the people of stage 8. The
  general name is reinforcement learning from AI feedback (RLAIF). The reward
  model of stage 8 then learns from the judge, with all of the judge's faults.
- **Calibrate on labeled examples.** Some verdicts from people, collected for
  the same task, are kept to measure the judge against and to set its
  threshold. When the judge changes, it is measured again.

## References

- Zheng et al. (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). A strong model as the judge of chat replies, how often it agrees with people, and its biases: the position of a reply, its length, and possibly its own replies.
- Chiang et al. (2024), [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132). The human judgments that model judges are held to.
- Dubois et al. (2024), [Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators](https://arxiv.org/abs/2404.04475). A judge's preference for longer replies, measured and taken out of its scores.
- Bai et al. (2022), [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073). A model's judgments by written principles in place of human comparisons, as the preference data of reinforcement learning.
