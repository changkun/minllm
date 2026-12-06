// The interactive figures: which note each belongs to, and where it goes:
// after a figure, or before a heading, at the end of the section above it. A
// lab is a module in src/labs/ whose default export fills an element, reading
// what it shows from the logged runs. Its title is given in each language,
// and the module picks the words of the page's language itself.

export const labs = [
  { note: "01-tokenizer", before: "three-things-the-real-version-adds", name: "tokenizer", title: { en: "Tokenize your own text", zh: "给你自己的文本分词" } },
  { note: "02-model", after: "model-attention.svg", name: "attention", title: { en: "See what a token reads", zh: "看一个 token 读取什么" } },
  { note: "02a-moe", after: "moe-routing.svg", name: "routing", title: { en: "Look into each expert", zh: "看看每个专家" } },
  { note: "03-pretraining", after: "pretraining-loss.svg", name: "run", title: { en: "Read the run off, step by step", zh: "逐步查看这次运行" } },
  { note: "03a-distillation", after: "distill-targets.svg", name: "temperature", title: { en: "Turn the teacher's temperature", zh: "调节教师模型的温度" } },
  { note: "04-inference", before: "picking-a-token", name: "generate", title: { en: "Run the model in your browser", zh: "在浏览器里运行模型" } },
  { note: "04-inference", before: "the-cache", name: "sampling", title: { en: "Turn the three knobs of sampling", zh: "调节采样的三个参数" } },
  { note: "04-inference", after: "inference-work.svg", name: "cache", title: { en: "Count the work, token by token", zh: "逐个 token 计算工作量" } },
  { note: "07-evaluation", before: "results", name: "bootstrap", title: { en: "Resample the real scores", zh: "对真实得分重新抽样" } },
  { note: "09-rlvr", after: "rlvr-loop.svg", name: "advantage", title: { en: "Work out a group's advantages", zh: "算出一组回答的优势" } },
  { note: "10a-quantization", after: "quant-levels.svg", name: "quantize", title: { en: "Round this row yourself", zh: "亲手舍入这一行权重" } },
];
