import {
  CORPUS, MASK, conditional, createDenoiser, forward, makeRng, maskProbability,
  maskUniforms, parallelComparison, reverseTrajectory, support,
} from './engine.mjs';
import { initHero } from './scene.mjs';
import { compareOrder } from './ordering.mjs';
import { initTracePlayer } from './trace-player.mjs';

const byId = (id) => document.getElementById(id);
const text = (id, value) => { byId(id).textContent = value; };
const number = (value) => value.toFixed(2);
const percent = (value, digits = 0) => (100 * value).toFixed(digits) + '%';
const length = CORPUS[0].tokens.length;
const phases = ['forward', 'training', 'reverse', 'ordering', 'compare'];
const forwardState = { seed: 6, selected: 1 };
const training = { selected: 3, example: null, model: createDenoiser(55), history: [] };
const reverse = { selected: 3, seed: 8, index: 0, frames: [], timer: null };
const ordering = { a: null, b: null };
const comparison = { details: parallelComparison(), showSubject: false, distribution: 'parallel', runs: 0 };

function node(tag, className, content) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (content !== undefined) element.textContent = content;
  return element;
}

function updateRange(input, fraction) {
  input.style.setProperty('--progress', percent(fraction, 2));
}

function tokensInto(id, tokens, selected, revealed = []) {
  const target = byId(id);
  if (!target.children.length) {
    tokens.forEach((_, index) => {
      const button = node('button', 'token');
      button.type = 'button';
      button.dataset.index = index;
      button.append(node('span'), node('small', '', String(index + 1).padStart(2, '0')));
      target.append(button);
    });
  }
  tokens.forEach((token, index) => {
    const button = target.children[index];
    const isMasked = token === MASK;
    if (button.firstChild.textContent !== token) button.firstChild.textContent = token;
    button.dataset.masked = isMasked;
    button.dataset.revealed = revealed.includes(index);
    button.setAttribute('aria-label', 'Position ' + (index + 1) + ': ' + (isMasked ? 'masked' : token));
    button.setAttribute('aria-pressed', selected === index);
  });
}

function onToken(id, select) {
  byId(id).addEventListener('click', (event) => {
    const button = event.target.closest('button[data-index]');
    if (button) select(Number(button.dataset.index));
  });
}

function barsInto(id, distribution, exact = null) {
  const container = byId(id);
  if (!distribution.length) {
    container.replaceChildren(node('p', 'empty', 'No compatible token distribution for this state.'));
    return;
  }
  const exactMap = new Map(exact?.map(({ token, probability }) => [token, probability]));
  container.classList.toggle('has-exact', exact !== null);
  const existing = new Map([...container.children].map((row) => [row.dataset.token, row]));
  for (const { token, probability } of distribution) {
    const previous = existing.get(token);
    const row = previous ?? node('div', 'bar-row');
    if (!previous) {
      row.dataset.token = token;
      const track = node('span', 'bar-track');
      track.setAttribute('aria-hidden', 'true');
      track.append(node('b'), node('i'));
      row.append(node('span', '', token), track, node('span', 'bar-value'));
    }
    const track = row.children[1];
    const labels = row.children[2];
    track.firstChild.style.setProperty('--width', percent(probability, 3));
    const exactValue = exactMap.get(token) ?? 0;
    track.lastChild.hidden = exact === null;
    track.lastChild.style.setProperty('--width', percent(exactValue, 3));
    labels.replaceChildren(document.createTextNode(percent(probability, 1)));
    if (exact !== null) labels.append(document.createTextNode(' · '), node('em', '', percent(exactValue, 1)));
    container.append(row);
    existing.delete(token);
  }
  for (const remaining of existing.values()) remaining.remove();
}

function drawPlot(canvas, points, { limitX = 1, limitY = 1, color = '#c4a0ff', point = null } = {}) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(width * scale)) canvas.width = Math.round(width * scale);
  if (canvas.height !== Math.round(height * scale)) canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const left = 29;
  const top = 8;
  const right = width - 8;
  const bottom = height - 9;
  const x = (value) => left + (right - left) * value / limitX;
  const y = (value) => bottom - (bottom - top) * value / limitY;
  ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.fillStyle = '#afa2c3';
  ctx.strokeStyle = '#403251';
  for (let line = 0; line <= 2; line++) {
    const value = limitY * line / 2;
    const level = y(value);
    ctx.fillText(Number(value.toFixed(2)).toString(), 2, level + 3);
    ctx.beginPath();
    ctx.moveTo(left, level);
    ctx.lineTo(right, level);
    ctx.stroke();
  }
  if (points.length > 1) {
    const fill = ctx.createLinearGradient(0, top, 0, bottom);
    fill.addColorStop(0, color + '46');
    fill.addColorStop(1, color + '06');
    ctx.beginPath();
    ctx.moveTo(x(points[0][0]), bottom);
    points.forEach(([a, b]) => ctx.lineTo(x(a), y(b)));
    ctx.lineTo(x(points.at(-1)[0]), bottom);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.beginPath();
    points.forEach(([a, b], i) => i ? ctx.lineTo(x(a), y(b)) : ctx.moveTo(x(a), y(b)));
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  if (point) {
    ctx.beginPath();
    ctx.arc(x(point[0]), y(point[1]), 4, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = '#f1e5ff';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function getForward() {
  const clean = CORPUS[Number(byId('sentence').value)].tokens;
  const t = Number(byId('noise').value) / 100;
  const schedule = byId('schedule').value;
  const uniforms = maskUniforms(forwardState.seed, length);
  const probability = maskProbability(t, schedule);
  return { clean, t, schedule, uniforms, probability, masked: forward(clean, t, uniforms, schedule) };
}

function drawSchedule() {
  const { schedule, probability, t } = getForward();
  const points = Array.from({ length: 41 }, (_, index) => {
    const value = index / 40;
    return [value, maskProbability(value, schedule)];
  });
  drawPlot(byId('schedule-chart'), points, { point: [t, probability] });
}

function renderForward() {
  const { clean, t, probability, masked, uniforms } = getForward();
  const masks = masked.filter((token) => token === MASK).length;
  const index = forwardState.selected;
  text('noise-value', number(t));
  text('mask-probability', percent(probability, 1));
  text('expected-masks', number(length * probability));
  text('forward-mask-count', masks + ' / ' + length + ' masked');
  tokensInto('forward-tokens', masked, index);
  updateRange(byId('noise'), t);
  text('forward-detail', 'Position ' + (index + 1) + ' · ' + clean[index] + ' drew u = ' + uniforms[index].toFixed(3) + '. It ' + (masked[index] === MASK ? 'is masked because u < m(t).' : 'stays visible because u ≥ m(t).'));
  drawSchedule();
}

function drawLoss() {
  const points = training.history;
  if (!points.length) return;
  drawPlot(byId('loss-chart'), points, {
    limitX: Math.max(1, points.at(-1)[0]),
    limitY: Math.max(2.5, Math.ceil(Math.max(...points.map((pair) => pair[1])) * 2) / 2),
    point: points.at(-1),
  });
}

function renderTraining() {
  const { clean, masked, t, schedule } = training.example;
  const position = training.selected;
  const isMasked = masked[position] === MASK;
  const learned = training.model.predict(masked, position);
  const exact = conditional(masked, position);
  const numerator = schedule === 'quadratic' ? 2 : 1;
  const probability = learned.find(({ token }) => token === clean[position])?.probability ?? 0;
  const masks = masked.filter((value) => value === MASK).length;
  const loss = training.history.at(-1)[1];
  tokensInto('training-tokens', masked, position);
  text('training-context', 't = ' + number(t) + ' · ' + masks + ' masked');
  text('training-target', isMasked ? 'Target · ' + clean[position] : 'Visible · ' + clean[position]);
  text('weight-numerator', numerator);
  byId('training-formula').setAttribute('aria-label', numerator + ' over t times the sum of negative log probability for masked positions');
  if (!masks) text('training-detail', 'This input has no masked positions, so it contributes zero loss. Bring in a masked example or run the random batch.');
  else if (!isMasked) text('training-detail', 'The selected token is already visible. Its contribution to the masked-token loss is zero.');
  else text('training-detail', 'Selected target · ' + percent(probability, 1) + ' probability. Cross-entropy ' + number(-Math.log(probability)) + ' nats × ' + number(numerator / t) + ' = ' + number(-Math.log(probability) * numerator / t) + ' weighted nats.');
  text('train-updates', training.model.steps.toLocaleString('en'));
  text('validation-loss', number(loss) + ' nats');
  byId('train-one').disabled = !masks || t <= 0;
  barsInto('training-bars', learned, exact);
  drawLoss();
}

function pickTraining(example) {
  training.example = example;
  const masks = example.masked;
  const last = masks.lastIndexOf(MASK);
  training.selected = last < 0 ? 0 : last;
  renderTraining();
}

function stopReverse() {
  if (reverse.timer !== null) window.clearInterval(reverse.timer);
  reverse.timer = null;
  text('reverse-play', 'Play');
}

function drawEntropy() {
  if (!reverse.frames.length) return;
  const frame = reverse.frames[reverse.index];
  const points = reverse.frames.slice(0, reverse.index + 1).flatMap((item, index) => (
    item.meanEntropy === null ? [] : [[index, item.meanEntropy]]
  ));
  drawPlot(byId('entropy-chart'), points, {
    limitX: Math.max(1, reverse.frames.length - 1),
    limitY: 2,
    color: '#bcf5dc',
    point: frame.meanEntropy === null ? null : [reverse.index, frame.meanEntropy],
  });
}

function renderRevealMap() {
  const target = byId('reveal-map');
  const last = reverse.frames[reverse.index];
  target.style.setProperty('--columns', reverse.frames.length);
  target.setAttribute('aria-label', 'Token reveal map through step ' + reverse.index + '. ' + last.tokens.map((token, position) => (
    'Position ' + (position + 1) + (token === MASK ? ' is masked.' : ' is ' + token + ', visible since step ' + reverse.frames.findIndex((frame) => frame.revealed.includes(position)) + '.')
  )).join(' '));
  if (target.firstElementChild?.childElementCount !== reverse.frames.length + 1) {
    const rows = Array.from({ length }, (_, position) => {
      const row = node('div', 'reveal-row');
      row.setAttribute('aria-hidden', 'true');
      row.append(node('span', '', String(position + 1).padStart(2, '0')), ...reverse.frames.map(() => node('i')));
      return row;
    });
    target.replaceChildren(...rows);
  }
  for (let position = 0; position < length; position++) {
    reverse.frames.forEach((frame, index) => {
      const cell = target.children[position].children[index + 1];
      cell.toggleAttribute('data-past', index <= reverse.index);
      cell.toggleAttribute('data-current', index === reverse.index);
      cell.toggleAttribute('data-visible', index <= reverse.index && frame.tokens[position] !== MASK);
      cell.toggleAttribute('data-reveal', index <= reverse.index && frame.revealed.includes(position));
    });
  }
}

function renderReverse(announce = false, followMasks = false) {
  const frame = reverse.frames[reverse.index];
  const mode = byId('reverse-mode').value;
  const max = reverse.frames.length - 1;
  const options = byId('timeline');
  const ticks = byId('trajectory-ticks');
  if (followMasks && frame.tokens[reverse.selected] !== MASK) {
    const nextMasked = frame.tokens.lastIndexOf(MASK);
    if (nextMasked !== -1) reverse.selected = nextMasked;
  }
  const selectedToken = frame.tokens[reverse.selected];
  options.max = max;
  options.value = reverse.index;
  updateRange(options, max ? reverse.index / max : 0);
  if (ticks.children.length !== reverse.frames.length) {
    ticks.replaceChildren(...reverse.frames.map(() => node('i')));
  }
  reverse.frames.forEach(({ revealed }, index) => {
    ticks.children[index].toggleAttribute('data-revealed', Boolean(revealed.length));
    ticks.children[index].toggleAttribute('data-current', index === reverse.index);
  });
  tokensInto('reverse-tokens', frame.tokens, reverse.selected, frame.revealed);
  text('reverse-time', mode === 'ordered' ? 'Ordered reveal' : 't = ' + number(frame.t));
  text('reverse-count', frame.maskCount + ' masked · seed ' + reverse.seed);
  text('timeline-value', reverse.index + ' / ' + max);
  text('reverse-entropy', frame.meanEntropy === null ? '—' : number(frame.meanEntropy) + ' bits');
  text('reverse-support', support(frame.tokens).length + ' / ' + CORPUS.length);
  text('reverse-target', 'Position ' + (reverse.selected + 1) + ' · ' + (selectedToken === MASK ? 'candidates' : selectedToken));
  text('reverse-formula', mode === 'ordered' ? 'Choose positions, then sample words' : 'P(reveal at s | masked at t) = 1 − s/t');
  let explanation = 'Every position starts masked. The exact sampler draws from one compatible sentence per step, preserving dependencies between tokens revealed together.';
  if (!frame.supported) explanation = 'No sentence in the toy distribution matches these visible tokens. With independent draws, words can be sampled together even when the pair has zero joint probability.';
  else if (frame.maskCount === 0) explanation = 'All positions are visible. This sentence is in the toy distribution.';
  else if (reverse.index) explanation = frame.revealed.length + ' newly visible. ' + (frame.unlockProbability === null ? 'The reveal order selects the next positions.' : 'Each previously masked position had a ' + percent(frame.unlockProbability, 1) + ' chance of being revealed in this step.');
  else if (mode === 'learned') explanation = 'This sampler uses the Training Lab model after ' + training.model.steps.toLocaleString('en') + ' examples. It draws tokens independently within each step.';
  else if (mode === 'ordered') explanation = 'The selected ordering rule chooses which masks to reveal. Tokens chosen at the same step use the same context.';
  text('reverse-detail', explanation);
  byId('reverse-prev').disabled = reverse.index === 0;
  byId('reverse-next').disabled = reverse.index === max;
  renderRevealMap();
  barsInto('reverse-bars', frame.probabilities[reverse.selected]);
  drawEntropy();
  if (announce) text('reverse-status', 'Step ' + reverse.index + ' of ' + max + '. ' + frame.tokens.join(' ') + '. ' + explanation);
}

function buildReverse(keepPosition = false) {
  stopReverse();
  const mode = byId('reverse-mode').value;
  const ordered = mode === 'ordered';
  byId('order-control').hidden = !ordered;
  byId('batch-control').hidden = !ordered;
  byId('schedule-steps').hidden = ordered;
  reverse.frames = reverseTrajectory({
    seed: reverse.seed,
    steps: Number(byId('reverse-steps').value),
    mode,
    batchSize: Number(byId('batch-size').value),
    order: byId('reverse-order').value,
    denoiser: mode === 'learned' ? training.model : undefined,
  });
  reverse.index = keepPosition ? Math.min(reverse.index, reverse.frames.length - 1) : 0;
  if (!keepPosition) reverse.selected = 3;
  renderReverse();
}

function reverseStep(index, announce = false) {
  reverse.index = Math.max(0, Math.min(reverse.frames.length - 1, index));
  renderReverse(announce, true);
  if (reverse.index === reverse.frames.length - 1) stopReverse();
}

function togglePlayback() {
  if (reverse.timer !== null) {
    stopReverse();
    return;
  }
  if (reverse.index === reverse.frames.length - 1) reverseStep(0);
  text('reverse-play', 'Pause');
  reverse.timer = window.setInterval(() => reverseStep(reverse.index + 1), 680);
}

function orderPosition(position) {
  return position === 1 ? 'subject' : 'food';
}

function renderOrderingBranch(side) {
  const result = ordering[side];
  const reveal = byId('order-branch-' + side).value;
  const branch = result.branches.find(({ token }) => token === reveal);
  text('order-next-' + side, 'Next ' + orderPosition(result.second) + ' distribution');
  barsInto('order-bars-' + side, branch?.next ?? []);
}

function renderOrderingPolicy(side, predict) {
  const policy = byId('order-policy-' + side).value;
  const result = compareOrder(policy, predict);
  ordering[side] = result;
  text('order-choice-' + side, 'Reveal ' + orderPosition(result.first) + ' first');
  text('order-confidence-' + side, percent(result.confidence, 1));
  text('order-entropy-' + side, result.remainingEntropy.toFixed(3) + ' bits');
  text('order-outside-' + side, percent(result.outsideMass, 1));
  text('order-tv-' + side, percent(result.totalVariation, 1));
  const select = byId('order-branch-' + side);
  const previous = select.value;
  select.replaceChildren(...result.branches.map(({ token, probability }) => {
    const option = node('option', '', token + ' · ' + percent(probability, 1));
    option.value = token;
    return option;
  }));
  if (result.branches.some(({ token }) => token === previous)) select.value = previous;
  renderOrderingBranch(side);
}

function renderOrdering() {
  const learned = byId('ordering-predictor').value === 'learned';
  const predict = learned ? training.model.predict : conditional;
  renderOrderingPolicy('a', predict);
  renderOrderingPolicy('b', predict);
  const { a, b } = ordering;
  const differences = new Map(a.distribution.map(({ tokens, probability }) => [tokens.join(' '), probability]));
  for (const { tokens, probability } of b.distribution) {
    const sentence = tokens.join(' ');
    differences.set(sentence, (differences.get(sentence) ?? 0) - probability);
  }
  const difference = [...differences.values()].reduce((sum, mass) => sum + Math.abs(mass), 0) / 2;
  const message = learned
    ? 'Model after ' + training.model.steps.toLocaleString('en') + ' training examples. The two policies’ final distributions differ by ' + percent(difference, 1) + ' in total variation.'
    : 'Both policies recover the same final distribution. Revealing a food fixes the subject in this corpus, while revealing a subject still leaves two possible foods.';
  text('order-insight', message);
}

function renderConditionalComparison() {
  const { context } = comparison.details;
  const selected = comparison.showSubject ? ['The', 'cat', 'eats', MASK] : context;
  const probabilities = conditional(selected, 3);
  const allOptions = comparison.details.objects.map(({ token }) => ({
    token, probability: probabilities.find((entry) => entry.token === token)?.probability ?? 0,
  }));
  const displayed = byId('compare-context');
  displayed.replaceChildren(...selected.flatMap((token, index) => [
    token === MASK ? node('mark', '', token) : document.createTextNode(token),
    document.createTextNode(index < selected.length - 1 ? ' ' : ''),
  ]));
  byId('show-subject').setAttribute('aria-pressed', comparison.showSubject);
  byId('hide-subject').setAttribute('aria-pressed', !comparison.showSubject);
  barsInto('compare-bars', allOptions);
  text('compare-insight', comparison.showSubject
    ? 'With cat visible, fish rises to 75%. The exact conditional distribution includes only the two cat sentences.'
    : 'With the subject hidden, fish carries 45% of the total probability. Reveal cat to condition on that context.');
}

function renderJointComparison() {
  const { subjects, objects, pairs } = comparison.details;
  const table = node('table');
  const caption = node('caption', 'sr-only', comparison.distribution === 'parallel' ? 'Independent parallel probability for each subject and object pair' : 'Sequential joint probability for each subject and object pair');
  const head = node('thead');
  const heading = node('tr');
  heading.append(node('th', '', 'Pair'));
  for (const { token } of objects) {
    const cell = node('th', '', token);
    cell.scope = 'col';
    heading.append(cell);
  }
  head.append(heading);
  const body = node('tbody');
  for (const { token } of subjects) {
    const row = node('tr');
    const label = node('th', '', token);
    label.scope = 'row';
    row.append(label);
    for (const pair of pairs.filter(({ subject }) => subject === token)) {
      const cell = node('td', '', percent(pair[comparison.distribution]));
      cell.dataset.inCorpus = pair.supported;
      cell.dataset.pair = pair.subject + ' ' + pair.object;
      cell.setAttribute('aria-label', cell.textContent + (pair.supported ? ', in corpus' : ', outside corpus'));
      row.append(cell);
    }
    body.append(row);
  }
  table.append(caption, head, body);
  byId('joint-grid').replaceChildren(table);
  byId('show-parallel').setAttribute('aria-pressed', comparison.distribution === 'parallel');
  byId('show-sequential').setAttribute('aria-pressed', comparison.distribution === 'sequential');
  const analysis = byId('exact-comparison');
  analysis.replaceChildren(node('strong', '', percent(comparison.details[comparison.distribution + 'Mismatch'])), document.createTextNode(' exact probability of a pair outside the corpus.'));
}

function drawFrom(items, value) {
  for (const item of items) {
    value -= item.probability;
    if (value < 0) return item.token;
  }
  return items.at(-1).token;
}

function runComparison() {
  comparison.runs++;
  const seed = 100 + comparison.runs;
  const random = makeRng(seed);
  const { context, subjects, objects } = comparison.details;
  const total = 1000;
  let parallelMisses = 0;
  let sequentialMisses = 0;
  let example = null;
  const objectsBySubject = new Map(subjects.map(({ token }) => (
    [token, conditional([context[0], token, context[2], MASK], 3)]
  )));
  for (let index = 0; index < total; index++) {
    const subject = drawFrom(subjects, random());
    const draw = random();
    const parallelObject = drawFrom(objects, draw);
    const sequentialObject = drawFrom(objectsBySubject.get(subject), draw);
    if (!support([context[0], subject, context[2], parallelObject]).length) {
      parallelMisses++;
      example ??= [subject, parallelObject];
    }
    if (!support([context[0], subject, context[2], sequentialObject]).length) sequentialMisses++;
  }
  const table = byId('joint-grid');
  for (const cell of table.querySelectorAll('[data-pair]')) {
    cell.toggleAttribute('data-active', comparison.distribution === 'parallel' && cell.dataset.pair === example?.join(' '));
  }
  text('comparison-count', '1,000 draws · seed ' + seed);
  byId('comparison-result').replaceChildren(
    node('strong', '', percent(parallelMisses / total, 1) + ' parallel · ' + percent(sequentialMisses / total) + ' sequential. '),
    document.createTextNode(example ? 'One parallel draw produced “The ' + example[0] + ' eats ' + example[1] + '”.' : ''),
  );
}

function updateModel(result, message) {
  training.history.push([result.steps, result.validationLoss]);
  renderTraining();
  text('training-status', message + ' Expected loss ' + number(result.validationLoss) + ' nats.');
  if (byId('reverse-mode').value === 'learned') buildReverse(true);
  if (byId('ordering-predictor').value === 'learned') renderOrdering();
}

function populateCorpus() {
  const select = byId('sentence');
  const list = byId('corpus-list');
  CORPUS.forEach(({ tokens, probability }, index) => {
    const sentence = tokens.join(' ');
    const option = node('option', '', sentence);
    option.value = index;
    select.append(option);
    list.append(node('dt', '', sentence), node('dd', '', percent(probability)));
  });
}

function setupMotion() {
  const motion = initHero(byId('hero-canvas'));
  const reduction = matchMedia('(prefers-reduced-motion: reduce)');
  let paused = false;
  const button = byId('motion');
  function render() {
    const label = paused ? 'Play illustration' : 'Pause illustration';
    motion.setPaused(paused);
    button.hidden = reduction.matches;
    button.setAttribute('aria-label', label);
    button.setAttribute('aria-pressed', paused);
    button.title = label;
    button.firstChild.textContent = paused ? '▶' : 'Ⅱ';
  }
  button.addEventListener('click', () => {
    paused = !paused;
    render();
  });
  reduction.addEventListener('change', render);
  render();
}

function setupNavigation() {
  function markPhase() {
    const active = phases.findLast((phase) => byId(phase).getBoundingClientRect().top <= 155);
    for (const link of document.querySelectorAll('.site-header nav a')) {
      if (link.hash === '#' + active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  }
  let scheduled = false;
  window.addEventListener('scroll', () => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      markPhase();
      scheduled = false;
    });
  }, { passive: true });
  markPhase();
}

populateCorpus();
setupMotion();
setupNavigation();
renderForward();
training.history.push([0, training.model.evaluate()]);
pickTraining(getForward());
buildReverse();
renderOrdering();
initTracePlayer();
renderConditionalComparison();
renderJointComparison();

const redraw = new ResizeObserver(() => {
  drawSchedule();
  drawLoss();
  drawEntropy();
});
for (const id of ['schedule-chart', 'loss-chart', 'entropy-chart']) redraw.observe(byId(id));

for (const id of ['sentence', 'schedule']) byId(id).addEventListener('change', renderForward);
byId('noise').addEventListener('input', renderForward);
byId('resample').addEventListener('click', () => {
  forwardState.seed++;
  renderForward();
});
onToken('forward-tokens', (index) => {
  forwardState.selected = index;
  renderForward();
});
byId('send-training').addEventListener('click', () => {
  pickTraining(getForward());
  window.location.hash = 'training';
  text('training-status', 'Forward example loaded.');
});
onToken('training-tokens', (index) => {
  training.selected = index;
  renderTraining();
});
byId('train-one').addEventListener('click', () => {
  const { clean, masked, t, schedule } = training.example;
  updateModel(training.model.trainOn(clean, masked, t, schedule), 'Trained on the current example.');
});
byId('train-many').addEventListener('click', () => {
  updateModel(training.model.train(250), 'Trained on 250 random examples.');
});
byId('train-reset').addEventListener('click', () => {
  training.model = createDenoiser(55);
  training.history = [];
  updateModel({ steps: 0, validationLoss: training.model.evaluate() }, 'Model reset.');
});
for (const id of ['reverse-mode', 'reverse-steps', 'reverse-order', 'batch-size']) {
  byId(id).addEventListener('change', () => buildReverse());
}
byId('timeline').addEventListener('input', (event) => {
  stopReverse();
  reverseStep(Number(event.target.value), true);
});
byId('reverse-play').addEventListener('click', togglePlayback);
byId('reverse-prev').addEventListener('click', () => {
  stopReverse();
  reverseStep(reverse.index - 1, true);
});
byId('reverse-next').addEventListener('click', () => {
  stopReverse();
  reverseStep(reverse.index + 1, true);
});
byId('reverse-seed').addEventListener('click', () => {
  reverse.seed++;
  buildReverse();
});
onToken('reverse-tokens', (index) => {
  reverse.selected = index;
  renderReverse();
});
for (const id of ['ordering-predictor', 'order-policy-a', 'order-policy-b']) {
  byId(id).addEventListener('change', renderOrdering);
}
for (const side of ['a', 'b']) {
  byId('order-branch-' + side).addEventListener('change', () => renderOrderingBranch(side));
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopReverse();
});
for (const type of ['hide', 'show']) {
  byId(type + '-subject').addEventListener('click', () => {
    comparison.showSubject = type === 'show';
    renderConditionalComparison();
  });
}
for (const type of ['parallel', 'sequential']) {
  byId('show-' + type).addEventListener('click', () => {
    comparison.distribution = type;
    renderJointComparison();
  });
}
byId('run-comparison').addEventListener('click', runComparison);
