# 10. The practitioner's stack

Code: [`minllm/export.py`](../minllm/export.py) ·
Scripts: [`scripts/export.py`](../scripts/export.py),
[`scripts/check_export.py`](../scripts/check_export.py),
[`scripts/serve.py`](../scripts/serve.py)

The nine stages before this one wrote everything by hand, to see how it
works. In practice people use shared libraries for it. This stage writes the
models of this repository in the file format that those libraries read. One
of them then loads our story model and writes the same story as our own code,
four times as fast. The stage also puts a model behind a web address that
other programs can call. A table at the end names, for each stage, the tools
used in practice.

## Export

Stage 5 read the files of a published model. Export writes such files. The
names in them are those of Hugging Face's `transformers`, the library that
most other tools follow. `scripts/export.py` writes a directory with:

- **`model.safetensors`**, the weights, in a file format that holds only
  named arrays. LoRA adapters, the small added matrices of stage 6, are first
  added into the weights they belong to. The result is an ordinary model.
- **`config.json`**, the shape of the model: its sizes and the name of its
  architecture. The architecture of stage 2 is called `LlamaForCausalLM`
  there. With biases on the query, key and value projections it is
  `Qwen2ForCausalLM`. So for other tools, the model trained in stage 3 is a
  very small Llama. (With experts in place of the MLP it is a
  `MixtralForCausalLM`: see [2a](02a-moe.md).)
- **`tokenizer.json`**, the tokenizer of stage 1 in the format of the Hugging
  Face `tokenizers` library. It holds the same merges and the same split
  pattern. The file `tokenizer_config.json` beside it holds the chat format
  as a template.

For a fine-tuned Qwen, the tokenizer and configuration are copied unchanged
from the download, and only the weights are new.

The commands below need `out/sft-words` and `out/sft-gsm8k-lora` from
[stage 6](06-finetuning.md):

```sh
uv run scripts/export.py --model out/sft-words
uv run --with transformers scripts/check_export.py --model out/sft-words
```

```
tokenizer: identical ids on 3 texts
chat template: identical prompt
logits: largest difference 1.18e-05 over 102,400 values
generation: identical for 24 tokens: 'Once upon a time, there was a little kitten named Fluffy. […]'
```

The check loads the exported directory with `transformers` and compares it
with this repository's own code. The logits, the model's raw scores for the
next token, differ by rounding only. As in stage 5, `transformers` is
installed for that one command and is not a dependency.

A fine-tuned 0.5B model exports the same way. 35 MB of LoRA adapters are
added into the weights, and the result is a complete model of 2.0 GB in
32-bit floats:

```sh
uv run scripts/export.py --model out/sft-gsm8k-lora
uv run --with transformers scripts/check_export.py --model out/sft-gsm8k-lora
```

```
tokenizer: identical ids on 3 texts
chat template: identical prompt
logits: largest difference 1.81e-04 over 4,710,016 values
generation: identical for 24 tokens: 'The kitten curled up on the windowsill, its fur a soft, golden brown. […]'
```

## Running it elsewhere

**MLX**, Apple's library for computing on its own chips, runs the exported
directory as it is:

```sh
uv run --with mlx-lm python -m mlx_lm generate --model out/export/sft-words \
    --prompt "Write a short story using these words: garden, kitten." --temp 0
```

```
Once upon a time, there was a little kitten named Fluffy. Fluffy was a very
happy kitten. She loved to play in the garden with her friends. […]
Generation: 100 tokens, 1853.896 tokens-per-sec
```

This is the same story, token for token, as this repository writes at
temperature 0. It arrives faster: 1,854 tokens per second for one sequence,
against 461 in stage 4. (This is mlx-lm 0.32, writing its default of 100
tokens.) One reason is that mlx-lm sends each step to the GPU before it has
read back the last token, so the GPU does not wait for Python. How much of
the difference this explains was not measured. The outputs of the checks and
of MLX are saved in `runs/export/`.

Two other programs can use the export. Neither was tried here:

- **vLLM** is a server for many requests at once. On a Linux machine with an
  NVIDIA GPU, `vllm serve out/export/sft-words` serves the directory. On
  macOS, vLLM itself runs only on the CPU, in an experimental build from
  source. A separate plugin, vllm-metal, uses Apple's GPU through MLX.
- **llama.cpp** runs models on ordinary computers. It needs one more
  conversion, to its own GGUF file, with the `convert_hf_to_gguf.py` script
  of its repository.

Models that run on a laptop are often stored in 4 to 8 bits per weight. The
side topic [10a](10a-quantization.md) writes such a file and runs it in MLX.

## Serving

Other programs can use a model through an HTTP API: they send a request to a
web address and get the reply back. Many of them speak the same one, OpenAI's
chat completions. `scripts/serve.py` implements it in 130 lines, with the
HTTP server of Python's standard library:

```sh
uv run scripts/serve.py --model out/sft-words
curl localhost:8000/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Write a short story using these words: garden, kitten."}],
  "stream": true}'
```

```
data: {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "Once"}}], …}
data: {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": " upon"}}], …}
data: [DONE]
```

Each `data` line carries the next piece of the reply. Any client library for
the OpenAI API can be used with this server.

Requests that arrive together are answered in one batch, because stage 4
measured that a second sequence in the batch is almost free. A request joins
the running batch between two steps and leaves it when its reply ends. This
is continuous batching, which the side topic
[4c](04c-continuous-batching.md) builds and measures.

A production server such as vLLM adds more around the same loop. It stores
the KV cache, the saved keys and values of earlier tokens, in small blocks.
So it reserves no memory for text that is never written. This is called paged
attention. If several requests begin with the same prompt text, they share
that part of the cache.

## The map

Each row is a stage or a side topic, with the files used here and the tools
used for it in practice. A kernel in the right column is a routine written
for the GPU:

| Stage | Here | In practice |
|---|---|---|
| 1 Tokenizer | `tokenizer.py` | `tokenizers`, `tiktoken`, SentencePiece |
| 2 Model | `model.py` | the model classes of `transformers` |
| 2a Mixture of experts | `MoE` in `model.py` | the Mixtral, Qwen3-MoE and DeepSeek classes of `transformers`; grouped kernels for the experts in training frameworks |
| 2b Longer context | `rope_table` in `model.py`, `context.py` | continued pretraining on long text, with a larger theta or YaRN; FlashAttention kernels; needle-in-a-haystack tests |
| 2c Latent attention | `LatentAttention` in `model.py` | the DeepSeek classes of `transformers`; FlashMLA's kernels for decoding, in vLLM and SGLang |
| 3 Pretraining | `scripts/train.py` | custom loops over many GPUs, with `accelerate` or plain PyTorch; `datasets` for the data |
| 3a Distillation | `distill.py`, `train.py --teacher` | a distillation loss in a custom loop; more often, fine-tuning on text that a larger model wrote |
| 3b Data preparation | `prepare.py`, `scripts/prepare_data.py` | trafilatura for the text, fastText for the language, quality classifiers; filters tested by training, as for FineWeb and DataComp-LM |
| 3c Scaling laws | `scaling.py`, `scripts/scaling.py` | laws fitted to small runs before the large one; µP, so that the learning rate carries over with width |
| 4 Inference | `inference.py` | vLLM, SGLang, llama.cpp, MLX |
| 4a Structured output | `constrain.py`, `automaton.py`, `schema.py` | Outlines, XGrammar, llama.cpp's GBNF grammars; guided decoding in vLLM and SGLang |
| 4b Speculative decoding | `speculative.py` | vLLM, SGLang, TensorRT-LLM, llama.cpp; Medusa and EAGLE drafts built into the model |
| 4c Continuous batching | `batching.py`, `scripts/serve.py` | the schedulers of vLLM, SGLang, TensorRT-LLM and TGI, with the cache in pages |
| 5 Pretrained weights | `pretrained.py` | `from_pretrained`, the Hugging Face Hub, `safetensors` |
| 6 Fine-tuning | `scripts/finetune.py`, `lora.py` | `peft`, `trl`'s `SFTTrainer`, Unsloth |
| 6a Tool calling | `tools.py`, `scripts/evaluate_tools.py` | each family's own call format, which serving software translates to an API's `tools` and `tool_calls` |
| 7 Evaluation | `evaluate.py`, `tasks.py` | `lm-evaluation-harness`, Inspect |
| 7a Multiple choice | `choice.py`, `scripts/evaluate_choice.py` | `lm-evaluation-harness` and its `loglikelihood` requests |
| 7b Evaluation by a judge | `judge.py`, `scripts/judge.py` | a large model as the judge, as in MT-Bench, AlpacaEval and Arena-Hard |
| 8 RLHF | `reward.py`, `scripts/ppo.py`, `scripts/dpo.py` | `trl` (`DPOTrainer`, reward modeling), OpenRLHF |
| 8a Safety | `safety.py`, `scripts/evaluate_safety.py`, `scripts/make_refusals.py` | refusals in the fine-tuning and preference data; XSTest for refusing too much |
| 8b DPO on math problems | `dpo.py`, `scripts/make_preferences.py --task gsm8k` | `trl`'s `DPOTrainer` on a model's own replies checked by a program, as in Qwen2.5's offline stage, with online reinforcement learning after it |
| 9 RLVR | `rl.py`, `scripts/grpo.py` | verl, OpenRLHF, `trl`'s `GRPOTrainer` |
| 9a Self-training | `selftrain.py`, `scripts/self_train.py` | no library of its own: an inference engine for the samples, a filter, and the fine-tuning of stage 6 |
| 9b Reinforcement learning with a tool | `rollout` in `tools.py`, `scripts/grpo.py --task gsm8k-tools` | tools run in sandboxes during the rollouts, their output masked out of the loss (Search-R1, ReTool) |
| 9c Reasoning | `reasoning.py`, `scripts/test_time.py`, `scripts/make_traces.py` | DeepSeek-R1's recipe: long chains of thought, reinforcement learning on checked answers, small models distilled from its thinking |
| 10 Serving | `scripts/serve.py` | vLLM, an OpenAI-compatible endpoint |
| 10a Quantization | `quantize.py` | llama.cpp's GGUF files, `mlx_lm.convert -q`, bitsandbytes; GPTQ and AWQ for smarter rounding |

The libraries add speed, more models and years of fixed bugs. In most rows,
the computation at the center is the one written here.

Reinforcement learning is organized differently for large models. In this
repository, sampling and training happen in the same process on the same
weights. In a framework such as verl they are separate systems. An inference
engine such as vLLM samples the replies, and a trainer updates the model.
Weights and samples have to move between the two at every step.

## Exercises

1. Export the model of stage 3 (`--model out/base`) and generate a story with
   `mlx_lm`. It has no chat training. What prompt do you have to give it?
2. Use an OpenAI client library with `scripts/serve.py` and hold a
   conversation with Qwen through it.
3. Start the server with `--slots 16`, the number of requests it answers at
   once, and send it 32 requests together. Do the same with `--slots 1`. How
   long does the last request wait for its first token in each case?
4. Change one line of `config_json` so that the export is wrong in a way that
   still loads: `rope_theta`, or `rms_norm_eps`. Which line of
   `check_export.py` catches it?

## References

- Wolf et al. (2019), [HuggingFace's Transformers: State-of-the-art Natural Language Processing](https://arxiv.org/abs/1910.03771). The transformers library: the reference implementations and the layout of a model directory.
- Hugging Face, [safetensors](https://github.com/huggingface/safetensors). The weight file format.
- Kwon et al. (2023), [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). vLLM, the inference server.
- Yu et al. (2022), [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), OSDI. Continuous batching.
- Apple, [mlx-lm](https://github.com/ml-explore/mlx-lm). Language models on MLX, which runs the exported directory.
- Gerganov et al., [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). The file format of llama.cpp.
- OpenAI, [Chat completions API reference](https://platform.openai.com/docs/api-reference/chat). The HTTP interface that `scripts/serve.py` speaks.
- Hugging Face, [trl](https://github.com/huggingface/trl). Trainers for the post-training stages.
