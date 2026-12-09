import { CORPUS, MASK, conditional, entropy } from './engine.mjs';

export const ORDER_CONTEXT = Object.freeze(['The', MASK, 'eats', MASK]);

const SUBJECT = 1;
const FOOD = 3;

function examine(first, predict) {
  const second = first === SUBJECT ? FOOD : SUBJECT;
  const choices = predict(ORDER_CONTEXT, first);
  const branches = choices.filter(({ probability }) => probability > 0).map(({ token, probability }) => {
    const context = [...ORDER_CONTEXT];
    context[first] = token;
    const next = predict(context, second);
    return { token, probability, next, entropy: entropy(next) };
  });

  return {
    first,
    second,
    confidence: branches.reduce((maximum, branch) => Math.max(maximum, branch.probability), 0),
    remainingEntropy: branches.reduce((mean, branch) => mean + branch.probability * branch.entropy, 0),
    branches,
  };
}

function choose(policy, predict) {
  if (policy === 'subject') return examine(SUBJECT, predict);
  if (policy === 'food') return examine(FOOD, predict);

  const subject = examine(SUBJECT, predict);
  const food = examine(FOOD, predict);
  if (policy === 'information') {
    return food.remainingEntropy < subject.remainingEntropy ? food : subject;
  }
  return food.confidence > subject.confidence ? food : subject;
}

export function compareOrder(policy = 'confidence', predict = conditional) {
  const plan = choose(policy, predict);
  const outputs = new Map(CORPUS.map(({ tokens, probability }) => [
    JSON.stringify(tokens),
    { tokens, probability: 0, reference: probability, supported: true },
  ]));

  for (const branch of plan.branches) {
    for (const option of branch.next) {
      const probability = branch.probability * option.probability;
      if (probability === 0) continue;

      const tokens = [...ORDER_CONTEXT];
      tokens[plan.first] = branch.token;
      tokens[plan.second] = option.token;
      const key = JSON.stringify(tokens);
      const output = outputs.get(key);
      if (output) output.probability += probability;
      else outputs.set(key, { tokens, probability, reference: 0, supported: false });
    }
  }

  const distribution = [...outputs.values()];
  const outsideMass = distribution.reduce((mass, row) => mass + (row.supported ? 0 : row.probability), 0);
  const totalVariation = distribution.reduce((distance, { probability, reference }) => (
    distance + Math.abs(probability - reference)
  ), 0) / 2;

  return {
    ...plan,
    outsideMass,
    totalVariation: totalVariation < Number.EPSILON ? 0 : totalVariation,
    distribution,
  };
}
