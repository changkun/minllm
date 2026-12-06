// The shape of the site, which is the shape of the repository: ten stages in
// a chain, and side topics that hang off the stage they change. The header,
// the landing page and the previous/next links are all drawn from this; the
// short name of each page and the labels of the phases are words, in
// src/words.js.

export const REPO = "https://github.com/changkun/minllm";

export const stages = [
  { n: "1", slug: "01-tokenizer" },
  { n: "2", slug: "02-model", leaves: [{ n: "2a", slug: "02a-moe" }, { n: "2b", slug: "02b-context" }, { n: "2c", slug: "02c-latent-attention" }] },
  { n: "3", slug: "03-pretraining", leaves: [{ n: "3a", slug: "03a-distillation" }, { n: "3b", slug: "03b-data" }, { n: "3c", slug: "03c-scaling" }] },
  { n: "4", slug: "04-inference", leaves: [{ n: "4a", slug: "04a-structured-output" }, { n: "4b", slug: "04b-speculative" }, { n: "4c", slug: "04c-continuous-batching" }] },
  { n: "5", slug: "05-pretrained" },
  { n: "6", slug: "06-finetuning", leaves: [{ n: "6a", slug: "06a-tool-calling" }] },
  { n: "7", slug: "07-evaluation", leaves: [{ n: "7a", slug: "07a-multiple-choice" }, { n: "7b", slug: "07b-judge" }] },
  { n: "8", slug: "08-rlhf", leaves: [{ n: "8a", slug: "08a-safety" }, { n: "8b", slug: "08b-dpo" }] },
  { n: "9", slug: "09-rlvr", leaves: [{ n: "9a", slug: "09a-self-training" }, { n: "9b", slug: "09b-tool-rl" }, { n: "9c", slug: "09c-reasoning" }] },
  { n: "10", slug: "10-stack", leaves: [{ n: "10a", slug: "10a-quantization" }] },
];

// Every page in reading order: a stage, then its side topics.
export const pages = stages.flatMap((s) => [{ ...s, kind: "stage" }, ...(s.leaves || []).map((l) => ({ ...l, kind: "leaf", parent: s }))]);

// Where the first four stages end and the post-training ones begin.
export const phases = [
  { from: 0, to: 4 },
  { from: 4, to: 10 },
];
