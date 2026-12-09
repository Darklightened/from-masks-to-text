// Display positions are one-indexed. Step numbers retain the source's indexing.
function makeTokens(steps, words) {
  return steps.map((step, index) => ({
    position: index + 1,
    step,
    word: words[index + 1] ?? null,
  }));
}

const nldSteps = [null, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 2, 3, 3, 3, 4, 6, 5, 6, 8, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7];
const lladaSteps = [
  37, 44, 2, 25, 33, 20, 7, 56, 29, 61, 35, 26, 28, 15, 34, 51,
  8, 19, 42, 21, 30, 16, 13, 17, 24, 27, 1, 49, 43, 53, 63, 46,
  48, 6, 22, 9, 38, 18, 12, 58, 62, 36, 41, 57, 50, 5, 40, 60,
  54, 23, 4, 39, 47, 14, 31, 3, 55, 52, 64, 32, 11, 10, 45, 59,
];

export const TRACES = [
  {
    title: 'NLD-3B · GSM8K math problem',
    model: 'NLD-3B',
    tokens: makeTokens(nldSteps, {
      1: 'point', 2: '.', 3: 'His', 4: 'second', 5: 'stop', 6: 'is', 7: ' ',
      8: '1', 9: '5', 10: 'miles', 11: 'before', 12: 'the', 13: 'end',
      14: 'of', 15: 'the', 16: 'trip', 17: ',', 18: 'so',
    }),
    finding: 'At step 0, “miles” at position 10 appears before the digits “1” and “5” at positions 8 and 9. Six tokens commit together at step 0 and eight at step 7.',
    provenance: 'A 32-position block from GSM8K test item 28, recorded with the threshold sampler in Figure 1. “point” was supplied before the first diffusion step. Filled dots mark positions whose token text is omitted here.',
    url: 'https://arxiv.org/pdf/2611.20693v1#page=2',
    source: 'Makarov et al., Figure 1',
  },
  {
    title: 'LLaDA · authors’ sample log',
    model: 'LLaDA',
    tokens: makeTokens(lladaSteps, {
      1: 'Artificial', 2: 'intelligence', 3: '(', 4: 'AI', 5: ')', 6: 'refers',
      7: 'to', 8: 'the', 9: 'technology', 10: 'used', 11: 'in', 12: 'computer',
      13: 'systems', 14: 'that', 15: 'are', 16: 'programmed', 17: 'to',
      18: 'perceive', 27: ',',
    }),
    finding: 'The first commit is a comma at position 27. Position 1, “Artificial”, stays masked until step 37. This run filled one position per step.',
    provenance: 'The authors’ log records 64 positions across 64 saved steps. Each step shown is the first visible frame for that position. Filled dots mark positions whose token text is omitted here.',
    url: 'https://github.com/ML-GSAI/LLaDA/blob/57a3a4f96eccf7736415e528e481d32a4f94f7a8/visualization/sample_process.txt',
    source: 'LLaDA authors’ saved trace',
  },
];

export function traceEvents(tokens) {
  const steps = [...new Set(tokens.flatMap(({ step }) => step === null ? [] : [step]))];
  return [null, ...steps.sort((left, right) => left - right)];
}
