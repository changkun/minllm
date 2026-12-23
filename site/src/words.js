// The words of the site, one table per language with the same keys: what
// the build writes around the notes (src/layout.mjs, src/landing.mjs and
// build.mjs) and what the page's script writes (site.js). It is a plain
// module, read by the build in Node and served beside site.js, so that both
// take their words from here. The interactive figures keep their own words
// in a table of the same kind at the top of each module (labs/*.js), and the
// code pages and the films stay in English, as one set for both editions.
//
// A value is a string, or a function when the words carry a number or a
// link, because Chinese puts them in another place. null marks what the
// Chinese edition does not have: the films, which carry English text.
//
// The Chinese edition's title and subtitle are written here and nowhere
// else in the site; README.zh.md opens with the same two lines, and the
// build stops when they differ (src/landing.mjs).

export const LANGS = ["en", "zh"];
// The value of <html lang> and of hreflang for each edition.
export const CODE = { en: "en", zh: "zh-CN" };

export const WORDS = {
  en: {
    // The book's name on its two lines in the header; joined by `space`
    // everywhere else.
    title: ["A Language Model", "from Scratch"],
    space: " ",
    subtitle: "The Whole Pipeline, on a Laptop",
    // The pipeline in the header and on the map of the landing page.
    short: {
      "01-tokenizer": "Tokenizer",
      "02-model": "Model",
      "02a-moe": "Experts",
      "02b-context": "Context",
      "02c-latent-attention": "Latent attention",
      "03-pretraining": "Pretraining",
      "03a-distillation": "Distillation",
      "03b-data": "Data",
      "03c-scaling": "Scaling",
      "04-inference": "Inference",
      "04a-structured-output": "Structured output",
      "04b-speculative": "Speculative",
      "04c-continuous-batching": "Batching",
      "05-pretrained": "Weights",
      "06-finetuning": "Fine-tuning",
      "06a-tool-calling": "Tool calling",
      "07-evaluation": "Evaluation",
      "07a-multiple-choice": "Multiple choice",
      "07b-judge": "Judge",
      "08-rlhf": "RLHF",
      "08a-safety": "Safety",
      "08b-dpo": "DPO",
      "09-rlvr": "RLVR",
      "09a-self-training": "Self-training",
      "09b-tool-rl": "Tool RL",
      "09c-reasoning": "Reasoning",
      "10-stack": "Export",
      "10a-quantization": "Quantization",
    },
    // The two phases above the map, in the order of structure.mjs.
    phases: ["From scratch: a 14M model, trained here", "Post-training: that model, and an open 0.5B one"],
    header: {
      home: (book) => `${book}, to the start`,
      pipeline: "The pipeline",
      films: "Films",
      code: "Code",
      theme: "Change the theme",
      themes: { light: "Light", dark: "Dark", auto: "Auto" },
      repo: "GitHub",
      // The button to the same page in the other edition.
      other: { label: "中文", title: "Read this page in Chinese" },
    },
    footer: {
      about: (runs) => `minllm is a minimal pipeline for making a language model, written to be read. Every number on this site comes from a run that is logged in the <a href="${runs}">repository</a>.`,
      code: "Code on GitHub",
      license: "MIT license",
    },
    author: "Changkun Ou",
    byline: (author, company) => `By ${author}, ${company}`,
    viewer: { label: "A figure, enlarged", hint: "Drag to move, scroll or pinch to zoom", out: "Zoom out", in: "Zoom in", fit: "Fit", close: "Close" },
    figure: { enlarge: "Enlarge", open: "Open this figure large" },
    lab: {
      try: "Try it",
      enlarge: "Enlarge",
      close: "Close",
      noscript: "This figure is interactive and needs JavaScript.",
      failed: (message) => `This figure could not be loaded: ${message}`,
    },
    note: {
      stage: (n, total) => `Stage ${n} of ${total}`,
      parent: (n, title) => `stage ${n}, ${title}`,
      leaf: (link) => `Side topic of ${link}`,
      back: "Back to the stage",
      previous: "Previous stage",
      sideTopic: "Side topic of this stage",
      next: "Next stage",
      ways: "Where to go from here",
      toc: "On this page",
      description: (title, book) => `${title}: part of ${book}, the whole pipeline for making a language model, on a laptop.`,
    },
    // The labels of the first paragraph of a note, the list of its code
    // under the title. The notes write them; the build holds a Chinese note
    // to the Chinese ones (build.mjs, panel).
    files: { code: "Code", script: "Script", scripts: "Scripts", tests: "Tests", logs: "Logs", results: "Results", reference: "Log of the reference run" },
    interactive: {
      title: "Interactive figures",
      intro: "The figures of this site that can be tried, in the order of the pipeline. Each reads what it shows from the runs logged in the repository.",
    },
    notFound: {
      title: "Not found",
      body: (home) => `There is no page at this address. <a href="${home}">The pipeline</a> lists all of them.`,
    },
    landing: {
      title: (name, subtitle) => `${name}: ${subtitle}`,
      description: "From raw text to a tokenizer, a pretrained model, inference, fine-tuning, RLHF and RLVR, on a laptop and written to be read.",
      start: "Start at stage 1",
      films: "Watch the films",
      run: "Run the model here",
      code: "Read the code",
      updated: (date) => `last updated ${date}`,
      repo: "GitHub",
      mapNote: "Ten stages in order. A side topic hangs below the stage it changes, and the chain does not depend on it.",
      labNote: "What the pipeline makes: the model of stages 1 to 3, here in the 4-bit file of 10a, with the sampler of stage 4.",
      tries: "Interactive figures",
      triesTitle: "Try it in the browser",
      all: "All on one page",
      // The headings of the parts of the README shown below the map.
      parts: ["What gets built", "What came out", "Quick start", "Two models", "Related work"],
    },
  },

  zh: {
    title: ["从零实现", "语言模型"],
    space: "",
    subtitle: "从分词器到强化学习",
    short: {
      "01-tokenizer": "分词器",
      "02-model": "模型",
      "02a-moe": "混合专家",
      "02b-context": "长上下文",
      "02c-latent-attention": "潜在注意力",
      "03-pretraining": "预训练",
      "03a-distillation": "蒸馏",
      "03b-data": "数据",
      "03c-scaling": "缩放定律",
      "04-inference": "推理",
      "04a-structured-output": "结构化输出",
      "04b-speculative": "投机解码",
      "04c-continuous-batching": "连续批处理",
      "05-pretrained": "权重",
      "06-finetuning": "微调",
      "06a-tool-calling": "工具调用",
      "07-evaluation": "评估",
      "07a-multiple-choice": "多项选择",
      "07b-judge": "裁判",
      "08-rlhf": "RLHF",
      "08a-safety": "安全",
      "08b-dpo": "DPO",
      "09-rlvr": "RLVR",
      "09a-self-training": "自训练",
      "09b-tool-rl": "带工具的强化学习",
      "09c-reasoning": "推理模型",
      "10-stack": "导出",
      "10a-quantization": "量化",
    },
    phases: ["从零开始：本书自己训练的 14M 模型", "后训练：这个模型，以及公开的 0.5B 模型"],
    header: {
      home: (book) => `${book}，回到首页`,
      pipeline: "流水线",
      films: null,
      code: "代码",
      theme: "切换主题",
      themes: { light: "浅色", dark: "深色", auto: "自动" },
      repo: "GitHub",
      other: { label: "EN", title: "阅读本页的英文版" },
    },
    footer: {
      about: (runs) => `minllm 是制作语言模型的一条最小流水线，写得便于阅读。本站的每个数都来自<a href="${runs}">仓库</a>里记录的一次运行。`,
      code: "GitHub 上的代码",
      license: "MIT 许可证",
    },
    author: "欧长坤",
    byline: (author, company) => `作者：${author}，${company}`,
    viewer: { label: "放大的图", hint: "拖动可以移动，滚动或双指捏合可以缩放", out: "缩小", in: "放大", fit: "适应窗口", close: "关闭" },
    figure: { enlarge: "放大", open: "放大查看这张图" },
    lab: {
      try: "试一试",
      enlarge: "放大",
      close: "关闭",
      noscript: "这张图可以交互，需要 JavaScript。",
      failed: (message) => `这张图未能加载：${message}`,
    },
    note: {
      stage: (n, total) => `第 ${n} 阶段，共 ${total} 个阶段`,
      parent: (n, title) => `第 ${n} 阶段（${title}）`,
      leaf: (link) => `${link}的支线`,
      back: "回到所属阶段",
      previous: "上一阶段",
      sideTopic: "本阶段的支线",
      next: "下一阶段",
      ways: "接下来读什么",
      toc: "本页内容",
      description: (title, book) => `${title}：《${book}》中的一篇笔记。这本书在一台笔记本电脑上走完制作语言模型的整条流水线。`,
    },
    files: { code: "代码", script: "脚本", scripts: "脚本", tests: "测试", logs: "日志", results: "结果", reference: "参考运行的日志" },
    interactive: {
      title: "交互式图",
      intro: "本站可以动手试的图，按流水线的次序排列。每张图显示的内容，都读自仓库里记录的运行。",
    },
    notFound: {
      title: "找不到页面",
      body: (home) => `这个地址上没有页面。<a href="${home}">流水线</a>列出了所有页面。`,
    },
    landing: {
      title: (name, subtitle) => `${name}：${subtitle}`,
      description: "从原始文本到分词器、预训练模型、推理、微调、RLHF 与 RLVR，在一台笔记本电脑上完成，写得便于阅读。",
      start: "从第 1 阶段开始",
      films: null,
      run: "在这里运行模型",
      code: "阅读代码",
      updated: (date) => `最近更新于 ${date}`,
      repo: "GitHub",
      mapNote: "十个阶段依次相接。支线挂在它所改动的阶段下面，主线不依赖支线。",
      labNote: "流水线做出的东西：第 1 至 3 阶段的模型，这里用的是支线 10a 的 4 位文件，配上第 4 阶段的采样器。",
      tries: "交互式图",
      triesTitle: "在浏览器里试一试",
      all: "全部放在一页上",
      parts: ["构建了什么", "结果", "快速开始", "两个模型", "相关工作"],
    },
  },
};

// The book's name in one language: its two lines joined.
export const bookName = (lang) => WORDS[lang].title.join(WORDS[lang].space);

// The language of a page as these tables name it, from <html lang>.
export const pageLang = (code) => (String(code || "").startsWith("zh") ? "zh" : "en");
