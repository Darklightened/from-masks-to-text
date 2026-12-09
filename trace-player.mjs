import { TRACES, traceEvents } from './traces.mjs';

const element = (id) => document.getElementById(id);
const show = (id, value) => { element(id).textContent = value; };

function tokenText(word) {
  if (word === null) return '•';
  return word.trim() || '␣';
}

function spokenToken(word) {
  if (word === null) return 'token text omitted';
  return word.trim() || 'space';
}

export function initTracePlayer() {
  const picker = element('trace-example');
  const grid = element('trace-tokens');
  const slider = element('trace-timeline');
  const canvas = element('trace-plot');
  let trace;
  let events;
  let eventIndex = 0;
  let selected = null;
  let timer = null;

  function draw() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height || !trace) return;
    const dpi = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(width * dpi);
    const pixelHeight = Math.round(height * dpi);
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const firstStep = events[1];
    const lastStep = events.at(-1);
    const step = events[eventIndex];
    const left = 32;
    const right = width - 12;
    const top = 10;
    const bottom = height - 19;
    const x = (position) => left + (right - left) * (position - 1) / (trace.tokens.length - 1);
    const y = (batchStep) => bottom - (bottom - top) * (batchStep - firstStep) / (lastStep - firstStep);
    ctx.fillStyle = '#b9aeca';
    ctx.font = '11px Consolas, monospace';
    for (const tick of [firstStep, Math.round((firstStep + lastStep) / 2), lastStep]) {
      const row = y(tick);
      ctx.fillText(String(tick), 4, row + 4);
      ctx.strokeStyle = '#403251';
      ctx.beginPath();
      ctx.moveTo(left, row);
      ctx.lineTo(right, row);
      ctx.stroke();
    }
    ctx.fillText('1', left - 3, height - 2);
    ctx.fillText(String(trace.tokens.length), right - 12, height - 2);
    if (step === null) return;
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = '#bcf5dc80';
    ctx.beginPath();
    ctx.moveTo(left, y(step));
    ctx.lineTo(right, y(step));
    ctx.stroke();
    ctx.setLineDash([]);
    for (const token of trace.tokens) {
      if (token.step === null || token.step > step) continue;
      ctx.beginPath();
      ctx.arc(x(token.position), y(token.step), selected === token.position ? 5 : 3, 0, Math.PI * 2);
      ctx.fillStyle = token.step === step ? '#bcf5dc' : '#bf9af2';
      ctx.fill();
      if (selected === token.position) {
        ctx.strokeStyle = '#f3d6ff';
        ctx.stroke();
      }
    }
  }

  function render(announce = false) {
    const step = events[eventIndex];
    let visible = 0;
    let newCount = 0;
    for (const token of trace.tokens) {
      const button = grid.children[token.position - 1];
      const seed = token.step === null;
      const reveal = !seed && token.step === step;
      const masked = !seed && (step === null || token.step > step);
      if (!masked) visible++;
      if (reveal) newCount++;
      button.firstChild.textContent = masked ? '···' : tokenText(token.word);
      button.toggleAttribute('data-seed', seed);
      button.toggleAttribute('data-masked', masked);
      button.toggleAttribute('data-reveal', reveal);
      button.setAttribute('aria-pressed', selected === token.position);
      button.setAttribute('aria-label', 'Position ' + token.position + ', ' + (masked ? 'masked' : spokenToken(token.word)));
    }
    slider.value = eventIndex;
    slider.style.setProperty('--progress', eventIndex / (events.length - 1) * 100 + '%');
    slider.setAttribute('aria-valuetext', step === null ? 'Initial state' : 'Step ' + step);
    show('trace-visible', visible + ' / ' + trace.tokens.length + ' visible');
    show('trace-step', step === null ? 'Initial state' : 'Step ' + step);
    show('trace-batch', newCount);
    element('trace-back').disabled = eventIndex === 0;
    element('trace-next').disabled = eventIndex === events.length - 1;
    if (selected === null) {
      show('trace-selection', 'Select a position to inspect its token.');
    } else {
      const token = trace.tokens[selected - 1];
      const detail = token.step === null ? 'supplied before diffusion'
        : step === null || token.step > step ? 'still masked'
          : 'committed at step ' + token.step + ' · ' + spokenToken(token.word);
      show('trace-selection', 'Position ' + selected + ' · ' + detail);
    }
    canvas.setAttribute('aria-label', 'Commit step by output position. ' + visible + ' of ' + trace.tokens.length + ' positions visible.');
    draw();
    if (announce) show('trace-status', (step === null ? 'Initial state.' : 'Step ' + step + '.') + ' ' + newCount + ' newly revealed.');
  }

  function stop() {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    show('trace-play', 'Play');
  }

  function move(index, announce) {
    eventIndex = Math.min(events.length - 1, Math.max(0, index));
    render(announce);
    if (eventIndex === events.length - 1) stop();
  }

  function loadTrace() {
    stop();
    trace = TRACES[Number(picker.value)];
    events = traceEvents(trace.tokens);
    selected = null;
    eventIndex = 0;
    slider.max = events.length - 1;
    const stepCounts = new Map();
    const buttons = trace.tokens.map(({ position, step }) => {
      if (step !== null) stepCounts.set(step, (stepCounts.get(step) ?? 0) + 1);
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'trace-token';
      button.dataset.position = position;
      const index = document.createElement('small');
      index.textContent = String(position).padStart(2, '0');
      button.append(document.createElement('span'), index);
      return button;
    });
    grid.replaceChildren(...buttons);
    show('trace-model', trace.model);
    show('trace-last-step', 'Step ' + events.at(-1));
    show('trace-max-batch', Math.max(...stepCounts.values()));
    show('trace-finding', trace.finding);
    show('trace-provenance', trace.provenance);
    element('trace-source').href = trace.url;
    show('trace-source', trace.source);
    render();
  }

  TRACES.forEach(({ title }, index) => {
    const option = document.createElement('option');
    option.value = index;
    option.textContent = title;
    picker.append(option);
  });
  picker.addEventListener('change', loadTrace);
  grid.addEventListener('click', (event) => {
    const button = event.target.closest('.trace-token');
    if (!button) return;
    selected = Number(button.dataset.position);
    render();
  });
  slider.addEventListener('input', () => {
    stop();
    move(Number(slider.value), true);
  });
  for (const [id, target] of [
    ['trace-back', () => eventIndex - 1],
    ['trace-next', () => eventIndex + 1],
    ['trace-reset', () => 0],
  ]) {
    element(id).addEventListener('click', () => {
      stop();
      move(target(), true);
    });
  }
  element('trace-play').addEventListener('click', () => {
    if (timer !== null) {
      stop();
      return;
    }
    if (eventIndex === events.length - 1) move(0);
    show('trace-play', 'Pause');
    timer = window.setInterval(() => move(eventIndex + 1), 460);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
  const size = new ResizeObserver(draw);
  size.observe(canvas);
  loadTrace();
}
