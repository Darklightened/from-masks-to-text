const PALETTE = {
  violet: [150, 108, 255],
  iris: [192, 171, 255],
  white: [241, 233, 255],
  pink: [232, 135, 255],
  mint: [185, 255, 155],
};

const FACES = [
  [0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
  [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3],
];
const CORNERS = [
  [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
  [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1],
];
function rgba(color, alpha) {
  return `rgba(${color.join(",")},${alpha})`;
}

function randomFrom(seed) {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function buildScene() {
  const rng = randomFrom(94063);
  const nodes = [];
  const edges = [];
  const lattice = new Map();

  for (let x = 0; x < 5; x++) {
    for (let y = 0; y < 5; y++) {
      for (let z = 0; z < 5; z++) {
        const signal = rng();
        const boundary = [x, y, z].some(value => value === 0 || value === 4);
        if (x === 4 && signal < 0.30) continue;
        const isGem = rng() < (boundary ? 0.20 : 0.05);
        const index = nodes.length;
        nodes.push({
          x: (x - 2) * 0.57 - 0.39,
          y: (y - 2) * 0.57 + 0.06,
          z: (z - 2) * 0.57,
          size: isGem ? 0.11 + rng() * 0.075 : 0.012 + rng() * 0.026,
          pulse: rng() * 6.28,
          color: isGem ? (signal < 0.13 ? PALETTE.white : PALETTE.iris) : PALETTE.violet,
          gem: isGem,
          opacity: boundary ? 0.9 : 0.58,
        });
        for (const key of [`${x - 1}:${y}:${z}`, `${x}:${y - 1}:${z}`, `${x}:${y}:${z - 1}`]) {
          const adjacent = lattice.get(key);
          if (adjacent !== undefined) edges.push([adjacent, index, boundary ? 1 : 0.62]);
        }
        lattice.set(`${x}:${y}:${z}`, index);
      }
    }
  }

  // Four positions resolve into solid token blocks along one spatial lane.
  for (let slot = 0; slot < 4; slot++) {
    const index = nodes.length;
    nodes.push({
      x: 1.52 + slot * 0.40,
      y: -0.59,
      z: 0.29,
      size: 0.14 + rng() * 0.025,
      pulse: slot * 0.8,
      color: PALETTE.mint,
      gem: true,
      opacity: 1,
      output: true,
    });
    if (slot) edges.push([index - 1, index, 1.04, PALETTE.mint]);
  }

  const dust = Array.from({ length: 132 }, (_, i) => {
    const dustSide = i > 91 ? -1 : 1;
    const q = rng();
    return {
      x: (0.72 + q * 1.74) * dustSide,
      y: (rng() - 0.5) * (2.8 - q * 0.8),
      z: (rng() - 0.5) * (3 + q * 0.55),
      r: 0.65 + (1 - q) * rng() * 2.0,
      phase: rng() * 6.28,
      speed: 0.25 + rng() * 0.60,
      opacity: 0.10 + rng() * 0.57,
      color: q > 0.68 && dustSide === 1 ? PALETTE.mint : q < 0.38 ? PALETTE.iris : PALETTE.pink,
    };
  });

  const stars = Array.from({ length: 176 }, () => ({
    x: rng(), y: rng(), alpha: 0.08 + rng() * 0.29, radius: rng() < 0.09 ? 1.12 : 0.5,
  }));

  const flow = Array.from({ length: 3 }, (_, strand) => Array.from({ length: 46 }, (_, index) => {
    const u = index / 45;
    return [-2.4 + 5.15 * u, -0.64 + Math.sin(u * Math.PI * 1.62 + strand * 0.9) * 0.64,
      0.42 + Math.cos(u * Math.PI * 1.61 + strand * 0.45) * 0.88 - strand * 0.23];
  }));
  return { nodes, edges, dust, stars, flow };
}

function crosshair(ctx, x, y, radius, color, opacity) {
  ctx.strokeStyle = rgba(color, opacity);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x - radius, y);
  ctx.lineTo(x + radius, y);
  ctx.moveTo(x, y - radius);
  ctx.lineTo(x, y + radius);
  ctx.stroke();
}

function glow(ctx, x, y, radius, color, opacity) {
  const fill = ctx.createRadialGradient(x, y, 0, x, y, radius);
  fill.addColorStop(0, rgba(color, opacity));
  fill.addColorStop(0.46, rgba(color, opacity * 0.39));
  fill.addColorStop(1, rgba(color, 0));
  ctx.fillStyle = fill;
  ctx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
}

function frame(ctx, width, height, scene, seconds, pointer) {
  ctx.clearRect(0, 0, width, height);
  const extent = Math.min(width / 650, height / 490);
  const focal = 7.8;
  const unit = 109 * extent;
  const centerX = width * 0.49;
  const centerY = height * 0.50;
  const ay = -0.62 + Math.sin(seconds * 0.31) * 0.22 + pointer.x * 0.24;
  const ax = -0.31 + Math.sin(seconds * 0.33) * 0.11 + pointer.y * 0.14;
  const az = -0.12 + Math.sin(seconds * 0.21) * 0.04;
  const sy = Math.sin(ay);
  const cy = Math.cos(ay);
  const sx = Math.sin(ax);
  const cx = Math.cos(ax);
  const sz = Math.sin(az);
  const cz = Math.cos(az);

  function project(x, y, z) {
    const a = x * cy + z * sy;
    const b = z * cy - x * sy;
    const c = y * cx - b * sx;
    const depth = y * sx + b * cx;
    const scale = focal / (focal - depth);
    return {
      x: centerX + (a * cz - c * sz) * unit * scale,
      y: centerY + (a * sz + c * cz) * unit * scale,
      depth,
      scale,
    };
  }

  const haze = project(-0.54, 0.14, 0);
  const mintHaze = project(2.17, -0.59, 0.29);
  glow(ctx, haze.x, haze.y, unit * 2.62, [84, 37, 177], 0.39);
  glow(ctx, haze.x + unit * 0.29, haze.y + unit * 0.11, unit * 1.63, PALETTE.violet, 0.13);
  glow(ctx, mintHaze.x, mintHaze.y, unit * 1.32, PALETTE.mint, 0.09);

  for (const star of scene.stars) {
    const x = star.x * width;
    const y = star.y * height;
    const edgeFade = Math.min(1, star.x * 7, (1 - star.x) * 7, star.y * 7, (1 - star.y) * 7);
    ctx.fillStyle = rgba(PALETTE.iris, star.alpha * edgeFade);
    ctx.fillRect(x, y, star.radius, star.radius);
  }

  function drawPath(points, color, opacity, lineWidth = 1) {
    ctx.beginPath();
    points.forEach(([x, y, z], index) => {
      const p = project(x, y, z);
      if (index) ctx.lineTo(p.x, p.y);
      else ctx.moveTo(p.x, p.y);
    });
    ctx.strokeStyle = rgba(color, opacity);
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }

  // A stationary plane and orbit give the points a readable sense of depth.
  for (let i = -4; i <= 4; i++) {
    const h = i * 0.60;
    const alpha = i === 0 ? 0.22 : 0.12 - Math.abs(i) * 0.016;
    drawPath([[-2.76, 1.56, h], [2.76, 1.56, h]], PALETTE.violet, alpha);
    drawPath([[h, 1.56, -2.28], [h, 1.56, 2.28]], PALETTE.violet, alpha);
  }

  const orbit = Array.from({ length: 71 }, (_, i) => {
    const angle = (i / 70) * Math.PI * 2;
    return [2.47 * Math.cos(angle), 1.50 + 0.08 * Math.sin(angle * 2), 2.16 * Math.sin(angle)];
  });
  drawPath(orbit, PALETTE.iris, 0.21);

  scene.flow.forEach((strand, index) => drawPath(strand, index === 2 ? PALETTE.mint : PALETTE.iris, index === 2 ? 0.18 : 0.12));

  const nodePositions = scene.nodes.map(node => project(node.x, node.y, node.z));
  for (const [i, j, opacity, color = PALETTE.violet] of scene.edges) {
    const start = nodePositions[i];
    const end = nodePositions[j];
    const depth = (start.depth + end.depth) * 0.5;
    ctx.strokeStyle = rgba(color, opacity * (0.19 + Math.max(0, depth) * 0.064));
    ctx.lineWidth = color === PALETTE.mint ? 1.25 : 0.72;
    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.lineTo(end.x, end.y);
    ctx.stroke();
  }

  const entries = scene.nodes.map((node, index) => ({ node, point: nodePositions[index] }));
  for (const grain of scene.dust) {
    const drift = seconds * grain.speed + grain.phase;
    const point = project(grain.x + Math.sin(drift * 0.72) * 0.29,
      grain.y + Math.cos(drift) * 0.22, grain.z + Math.sin(drift * 1.4) * 0.26);
    entries.push({ grain, point });
  }
  entries.sort((left, right) => left.point.depth - right.point.depth);

  function drawGem(node, p, alpha) {
    const corners = CORNERS.map(([x, y, z]) => project(node.x + x * node.size,
      node.y + y * node.size, node.z + z * node.size));
    const faces = FACES.map((face, i) => ({
      vertices: face.map(index => corners[index]),
      shade: [0.08, 0.24, 0.18, 0.08, 0.13, 0.20][i],
      depth: face.reduce((sum, index) => sum + corners[index].depth, 0),
    })).sort((a, b) => a.depth - b.depth).slice(3);
    glow(ctx, p.x, p.y, unit * node.size * 2.7, node.color, alpha * (node.output ? 0.27 : 0.16));
    for (const { vertices, shade } of faces) {
      ctx.beginPath();
      ctx.moveTo(vertices[0].x, vertices[0].y);
      vertices.slice(1).forEach(vertex => ctx.lineTo(vertex.x, vertex.y));
      ctx.closePath();
      ctx.fillStyle = rgba(node.color, shade * alpha * (node.output ? 1.85 : 1));
      ctx.strokeStyle = rgba(node.color, alpha * (node.output ? 0.76 : 0.65));
      ctx.lineWidth = node.output ? 1.15 : 0.78;
      ctx.fill();
      ctx.stroke();
    }
  }

  for (const { node, grain, point } of entries) {
    if (grain) {
      const pulse = 0.81 + 0.19 * Math.sin(seconds * grain.speed * 2 + grain.phase);
      ctx.fillStyle = rgba(grain.color, grain.opacity * pulse);
      const d = grain.r * point.scale * extent;
      ctx.fillRect(point.x, point.y, d, d);
      if (grain.opacity > 0.53 && grain.r > 1.46) {
        crosshair(ctx, point.x, point.y, d * 1.62, grain.color, grain.opacity * 0.58);
      }
      continue;
    }
    const pulse = 0.83 + 0.17 * Math.sin(seconds * 1.13 + node.pulse);
    const alpha = node.opacity * pulse;
    if (node.gem) {
      drawGem(node, point, alpha);
    } else {
      const d = unit * node.size * point.scale * 1.05;
      ctx.fillStyle = rgba(node.color, alpha * 0.79);
      ctx.fillRect(point.x - d / 2, point.y - d / 2, d, d);
    }
  }

  const bracket = [
    [-1.55, -1.12, -1.14], [0.75, -1.12, -1.14], [-1.55, 1.20, -1.14],
    [-1.55, -1.12, 1.14], [0.75, -1.12, 1.14],
  ];
  bracket.forEach(([x, y, z]) => {
    const point = project(x, y, z);
    crosshair(ctx, point.x, point.y, 4.4 * extent, PALETTE.iris, 0.62);
  });

}

export function initHero(canvas) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return { setPaused() {}, destroy() {} };

  const scene = buildScene();
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const pointer = { x: 0, y: 0 };
  const target = { x: 0, y: 0 };
  let visible = true;
  let paused = false;
  let raf = 0;
  let width = 0;
  let height = 0;
  let seconds = 0;
  let previousTime = null;

  function paint() {
    if (width && height) frame(ctx, width, height, scene, seconds, pointer);
  }

  function sync() {
    if (visible && !document.hidden && !paused && !motion.matches) {
      if (!raf) raf = requestAnimationFrame(tick);
      return;
    }
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    previousTime = null;
    paint();
  }

  function tick(now) {
    if (previousTime !== null) seconds += Math.min((now - previousTime) / 1000, 0.05);
    previousTime = now;
    pointer.x += (target.x - pointer.x) * 0.05;
    pointer.y += (target.y - pointer.y) * 0.05;
    paint();
    raf = requestAnimationFrame(tick);
  }

  function resize() {
    const rect = canvas.getBoundingClientRect();
    width = Math.ceil(rect.width);
    height = Math.ceil(rect.height);
    if (!width || !height) return;
    const density = Math.min(devicePixelRatio || 1, 1.75);
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    paint();
    sync();
  }

  function pointAt(event) {
    if (event.pointerType === "touch") return;
    const rect = canvas.getBoundingClientRect();
    target.x = ((event.clientX - rect.left) / rect.width - 0.5) * 2;
    target.y = ((event.clientY - rect.top) / rect.height - 0.5) * 2;
  }

  function recenter() {
    target.x = 0;
    target.y = 0;
  }

  const resizeObserver = new ResizeObserver(resize);
  const visibilityObserver = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  });
  const stage = canvas.parentElement ?? canvas;
  resizeObserver.observe(canvas);
  visibilityObserver.observe(canvas);
  stage.addEventListener("pointermove", pointAt);
  stage.addEventListener("pointerleave", recenter);
  document.addEventListener("visibilitychange", sync);
  motion.addEventListener("change", sync);
  resize();

  return {
    setPaused(value) {
      paused = Boolean(value);
      sync();
    },
    destroy() {
      if (raf) cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      visibilityObserver.disconnect();
      stage.removeEventListener("pointermove", pointAt);
      stage.removeEventListener("pointerleave", recenter);
      document.removeEventListener("visibilitychange", sync);
      motion.removeEventListener("change", sync);
    },
  };
}
