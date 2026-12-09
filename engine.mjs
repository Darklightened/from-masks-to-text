export const MASK = '[MASK]';

export const CORPUS = Object.freeze([
  { tokens: ['The', 'cat', 'eats', 'fish'], probability: 0.45 },
  { tokens: ['The', 'cat', 'eats', 'tuna'], probability: 0.15 },
  { tokens: ['The', 'dog', 'eats', 'kibble'], probability: 0.30 },
  { tokens: ['The', 'dog', 'eats', 'treats'], probability: 0.10 },
].map(({ tokens, probability }) => Object.freeze({
  tokens: Object.freeze(tokens),
  probability,
})));

const length = CORPUS[0].tokens.length;
const vocabulary = CORPUS[0].tokens.map((_, position) => (
  [...new Set(CORPUS.map(({ tokens }) => tokens[position]))]
));

export function makeRng(seed = 42) {
  let state = Number(seed) >>> 0;

  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let value = Math.imul(state ^ (state >>> 15), state | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

export function maskUniforms(seed = 42, size = length) {
  const random = makeRng(seed);
  return Array.from({ length: size }, random);
}

export function maskProbability(t, schedule = 'linear') {
  const time = Math.max(0, Math.min(1, t));
  return schedule === 'quadratic' ? time * time : time;
}

export function forward(tokens, t, uniforms, schedule = 'linear') {
  const probability = maskProbability(t, schedule);
  return tokens.map((token, position) => uniforms[position] < probability ? MASK : token);
}

export function support(tokens) {
  if (tokens.length !== length) return [];
  return CORPUS.filter((row) => tokens.every((token, position) => (
    token === MASK || token === row.tokens[position]
  )));
}

function ranked(probabilities) {
  return probabilities.sort((left, right) => right.probability - left.probability);
}

export function conditional(tokens, position) {
  const matching = support(tokens);
  if (!vocabulary[position] || matching.length === 0) return [];

  const total = matching.reduce((mass, row) => mass + row.probability, 0);
  const weights = new Map();
  for (const row of matching) {
    const token = row.tokens[position];
    weights.set(token, (weights.get(token) || 0) + row.probability);
  }
  return ranked([...weights].map(([token, mass]) => ({ token, probability: mass / total })));
}

export function entropy(options) {
  return -options.reduce((sum, { probability }) => (
    probability > 0 ? sum + probability * Math.log2(probability) : sum
  ), 0) || 0;
}

function sample(options, random) {
  let remaining = random() * options.reduce((mass, option) => mass + option.probability, 0);

  for (const option of options) {
    remaining -= option.probability;
    if (remaining < 0) return option;
  }
  return options.at(-1);
}

function softmax(logits) {
  const maximum = Math.max(...logits);
  const scores = logits.map((logit) => Math.exp(logit - maximum));
  const denominator = scores.reduce((total, score) => total + score, 0);
  return scores.map((score) => score / denominator);
}

const validationCases = CORPUS.flatMap(({ tokens, probability }) => (
  Array.from({ length: (1 << length) - 1 }, (_, index) => {
    const pattern = index + 1;
    const masked = tokens.map((token, position) => (pattern & (1 << position)) ? MASK : token);
    const positions = masked.flatMap((token, position) => token === MASK ? [position] : []);
    let weight = 1 / length;
    for (let i = 1; i < positions.length; i++) {
      // Integral of t^(k-1)(1-t)^(L-k), including the loss's 1/t factor.
      weight *= i / (length - i);
    }
    return { tokens, masked, positions, weight: weight * probability };
  })
));

export function createDenoiser(seed = 42) {
  const random = makeRng(seed);
  const models = new Map();
  let steps = 0;
  let lastExample = null;

  function modelKey(tokens, position) {
    return JSON.stringify([position, tokens]);
  }

  function probabilities(tokens, position) {
    const model = models.get(modelKey(tokens, position));
    const size = vocabulary[position].length;
    return model ? softmax(model.logits) : Array(size).fill(1 / size);
  }

  function predict(tokens, position) {
    const words = vocabulary[position];
    if (!words) return [];
    if (tokens[position] !== MASK) return [{ token: tokens[position], probability: 1 }];

    const prediction = probabilities(tokens, position);
    return ranked(words.map((token, i) => ({ token, probability: prediction[i] })));
  }

  function evaluate() {
    let loss = 0;
    for (const example of validationCases) {
      for (const position of example.positions) {
        const target = vocabulary[position].indexOf(example.tokens[position]);
        loss -= example.weight * Math.log(probabilities(example.masked, position)[target]);
      }
    }
    return loss;
  }

  function update(tokens, masked, t, schedule) {
    if (!(t > 0 && t <= 1)) return 0;

    let loss = 0;
    const weight = (schedule === 'quadratic' ? 2 : 1) / t;

    for (let position = 0; position < length; position++) {
      if (masked[position] !== MASK) continue;

      const words = vocabulary[position];
      const target = words.indexOf(tokens[position]);
      if (target === -1) continue;

      const key = modelKey(masked, position);
      let model = models.get(key);
      if (!model) {
        model = { logits: words.map(() => 0), squaredGradients: words.map(() => 0) };
        models.set(key, model);
      }
      const prediction = softmax(model.logits);
      loss -= weight * Math.log(prediction[target]);

      for (let i = 0; i < words.length; i++) {
        const gradient = weight * (prediction[i] - Number(i === target));
        model.squaredGradients[i] += gradient * gradient;
        // AdaGrad keeps rare, high-weight examples from destabilizing the logits.
        model.logits[i] -= 0.45 * gradient / Math.sqrt(model.squaredGradients[i] + 1e-8);
      }
    }

    steps++;
    lastExample = { tokens: [...tokens], masked: [...masked], t, schedule, loss };
    return loss;
  }

  function trainOn(tokens, masked, t, schedule = 'linear') {
    const loss = update(tokens, masked, t, schedule);
    return { steps, loss, validationLoss: evaluate() };
  }

  function train(count = 1) {
    const samples = Math.max(0, Math.trunc(count));
    let loss = 0;
    for (let i = 0; i < samples; i++) {
      const { tokens } = sample(CORPUS, random);
      const t = 1 - random();
      const masked = forward(tokens, t, Array.from({ length }, random));
      loss += update(tokens, masked, t, 'linear');
    }
    return { steps, loss: samples ? loss / samples : 0, validationLoss: evaluate() };
  }

  return {
    predict,
    train,
    trainOn,
    evaluate,
    get steps() { return steps; },
    get lastExample() { return lastExample; },
  };
}

function maskedPositions(tokens) {
  return tokens.flatMap((token, position) => token === MASK ? [position] : []);
}

function frame(tokens, t, revealed, unlockProbability, predict) {
  const probabilities = tokens.map((_, position) => predict(tokens, position));
  const entropies = probabilities.map((options) => options.length ? entropy(options) : null);
  const positions = maskedPositions(tokens);
  const values = positions.map((position) => entropies[position]);

  return {
    tokens: [...tokens],
    t,
    revealed,
    probabilities,
    entropy: entropies,
    meanEntropy: values.includes(null)
      ? null
      : values.reduce((sum, value) => sum + value, 0) / (positions.length || 1),
    supported: support(tokens).length > 0,
    unlockProbability,
    maskCount: positions.length,
  };
}

function orderPositions(positions, previous, order, random) {
  if (order === 'left') return positions;
  if (order === 'confidence') {
    return positions.sort((left, right) => (
      (previous.probabilities[right][0]?.probability || 0)
      - (previous.probabilities[left][0]?.probability || 0)
    ));
  }
  for (let i = positions.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [positions[i], positions[j]] = [positions[j], positions[i]];
  }
  return positions;
}

export function reverseTrajectory({
  seed = 42,
  steps = 8,
  schedule = 'linear',
  mode = 'joint',
  order = 'random',
  batchSize = 1,
  denoiser,
} = {}) {
  const random = makeRng(seed);
  const group = Math.max(1, Math.trunc(batchSize) || 1);
  const ordered = mode === 'ordered';
  const predict = denoiser && (mode === 'learned' || ordered) ? denoiser.predict : conditional;
  const rounds = ordered ? Math.ceil(length / group) : Math.max(1, Math.trunc(steps) || 1);
  const frames = [frame(Array(length).fill(MASK), 1, [], null, predict)];

  for (let round = 1; round <= rounds; round++) {
    const previous = frames.at(-1);
    const tokens = [...previous.tokens];
    const positions = maskedPositions(tokens);
    const t = ordered ? Math.max(0, positions.length - group) / length : (rounds - round) / rounds;
    const unlock = ordered ? null : 1 - maskProbability(t, schedule) / maskProbability(previous.t, schedule);
    const selected = ordered
      ? orderPositions(positions, previous, order, random).slice(0, group)
      : positions.filter(() => random() < unlock);
    const completion = mode === 'joint' && selected.length ? sample(support(tokens), random) : null;

    for (const position of selected) {
      tokens[position] = completion
        ? completion.tokens[position]
        : sample(previous.probabilities[position], random).token;
    }

    const next = frame(tokens, t, selected, unlock, predict);
    frames.push(next);
    if (!next.supported && predict === conditional) break;
  }

  return frames;
}

export function parallelComparison() {
  const context = ['The', MASK, 'eats', MASK];
  const subjects = conditional(context, 1);
  const objects = conditional(context, 3);
  const pairs = subjects.flatMap((subject) => objects.map((object) => {
    const tokens = ['The', subject.token, 'eats', object.token];
    const sequential = support(tokens).reduce((mass, row) => mass + row.probability, 0);
    return {
      subject: subject.token,
      object: object.token,
      parallel: subject.probability * object.probability,
      sequential,
      supported: sequential > 0,
    };
  }));
  const parallelMismatch = pairs.reduce((sum, pair) => pair.supported ? sum : sum + pair.parallel, 0);
  return { context, subjects, objects, pairs, sequentialMismatch: 0, parallelMismatch };
}
