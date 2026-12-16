// The CT viewer. It loads three files made by scripts/export_web.py:
//   data/ct.jpg       every slice of the scan, laid out in a grid
//   data/masks.png    the same grid, with the results hidden in the colours
//                     (red = lungs, green = candidate rank, blue = doctors' outline)
//   data/results.json the scan size and the table of candidates
// Then it draws one slice at a time, with the layers you switch on.

const COLOURS = {
  lungs: [56, 189, 248],     // sky blue
  candidates: [250, 204, 21], // yellow
  picked: [244, 114, 182],    // pink
  truth: [74, 222, 128],      // green
};

// Each step of the pipeline, and which layers it turns on.
const STEPS = [
  {
    name: 'Scan',
    layers: [],
    text: 'This is a real chest CT scan, seen from the feet up. Dark means air, bright means tissue or bone. The lungs are the two big dark areas.',
  },
  {
    name: 'Lungs',
    layers: ['lungs'],
    text: 'Step 1: keep the air inside the body, take the two biggest pockets, then smooth and fill them so anything inside the lungs counts too.',
  },
  {
    name: 'Blobs',
    layers: ['lungs', 'candidates'],
    text: 'Step 2: inside the lungs, keep the bright parts, on each slice rub away anything thinner than a 5 mm disk (most blood vessels), and group what is left into blobs 5 to 80 mm wide. These are the candidates.',
  },
  {
    name: 'Picks',
    layers: ['candidates', 'picked'],
    text: 'Step 3: measure each blob (size, roundness, brightness, how much it hugs the lung wall). A random forest that learned from 62 other scans votes on each one. Blobs with 25% or more of the votes are picked.',
  },
  {
    name: 'Answer',
    layers: ['picked', 'truth'],
    // Filled in from the results once they load, so it fits any scan.
    text: 'Step 4: compare with the tumour outline drawn by experts (green).',
  },
];

const LAYERS = [
  { key: 'lungs', label: 'Lungs' },
  { key: 'candidates', label: 'Candidates' },
  { key: 'picked', label: 'Picked nodules' },
  { key: 'truth', label: "Experts' outline" },
];

const state = {
  info: null,
  slice: 0,
  step: 0,
  layers: new Set(),
  selected: null,   // rank of the blob picked in the list, if any
  playing: false,
};

const $ = (id) => document.getElementById(id);
const canvas = $('canvas');
const ctx = canvas.getContext('2d');

// A hidden canvas where we read the mask colours of one slice.
const maskCanvas = document.createElement('canvas');
const maskCtx = maskCanvas.getContext('2d', { willReadFrequently: true });
// A hidden canvas where we paint the coloured layers before scaling them up.
const layerCanvas = document.createElement('canvas');
const layerCtx = layerCanvas.getContext('2d');

let ctImage = null;
let maskImage = null;

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Could not load ${src}`));
    img.src = src;
  });
}

async function start() {
  try {
    const [info, ct, masks] = await Promise.all([
      fetch('data/results.json').then((r) => r.json()),
      loadImage('data/ct.jpg'),
      loadImage('data/masks.png'),
    ]);
    state.info = info;
    ctImage = ct;
    maskImage = masks;
  } catch (err) {
    $('loading').textContent = 'Sorry, the scan did not load. Please refresh the page.';
    return;
  }
  $('loading').hidden = true;

  const { info } = state;
  canvas.width = info.cols * 3;
  canvas.height = info.rows * 3;
  maskCanvas.width = layerCanvas.width = info.cols;
  maskCanvas.height = layerCanvas.height = info.rows;
  $('screen').style.aspectRatio = `${info.cols} / ${info.rows}`;
  $('slider').max = info.slices - 1;
  $('scan-name').textContent = info.name;

  buildSteps();
  buildLayerButtons();
  buildSidePanel();

  // Start on the slice where our top pick is, so there is something to see.
  const top = info.candidates[0];
  state.slice = top ? top.slice : Math.floor(info.slices / 2);
  setStep(0);
  hookUpControls();
}

function buildSteps() {
  const nav = $('steps');
  STEPS.forEach((step, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.innerHTML = `<span class="num">${i}</span>${step.name}`;
    button.addEventListener('click', () => setStep(i));
    nav.appendChild(button);
  });
}

function buildLayerButtons() {
  const box = $('layers');
  for (const layer of LAYERS) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'chip';
    button.dataset.layer = layer.key;
    const [r, g, b] = COLOURS[layer.key];
    button.style.setProperty('--dot', `rgb(${r},${g},${b})`);
    button.innerHTML = `<span class="dot"></span>${layer.label}`;
    button.addEventListener('click', () => {
      if (state.layers.has(layer.key)) state.layers.delete(layer.key);
      else state.layers.add(layer.key);
      refreshButtons();
      draw();
    });
    box.appendChild(button);
  }
}

function buildSidePanel() {
  const { summary, candidates } = state.info;
  const picked = candidates.filter((c) => c.is_nodule).length;
  const tumourBlob = candidates.find((c) => c.is_tumour);        // best ranked blob on the tumour
  const pickedTumour = candidates.find((c) => c.is_tumour && c.is_nodule);

  let rankText = '—';
  let rankClass = '';
  let verdict;
  if (!summary) {
    verdict = 'This scan has no expert outline to compare with.';
  } else if (summary.tumours === 0) {
    verdict = 'This scan has no tumour outlined, so there is nothing to find.';
  } else if (pickedTumour) {
    rankText = `#${pickedTumour.rank}`;
    rankClass = pickedTumour.rank === 1 ? 'good' : '';
    verdict = pickedTumour.rank === 1
      ? 'The real tumour is our number one pick.'
      : `The real tumour is our number ${pickedTumour.rank} pick.`;
  } else if (tumourBlob) {
    rankText = `#${tumourBlob.rank}`;
    verdict = `The real tumour was found as blob #${tumourBlob.rank}, but it did not get enough votes to be picked.`;
  } else {
    verdict = 'This time the pipeline missed the tumour.';
  }
  if (summary && summary.tumours > 1) {
    verdict += ` (${summary.found_as_nodule} of ${summary.tumours} outlined tumours were picked.)`;
  }

  $('funnel').innerHTML = `
    <div class="stage"><b>${candidates.length}</b><span>candidate blobs</span></div>
    <div class="arrow" aria-hidden="true">→</div>
    <div class="stage"><b>${picked}</b><span>picked as nodules</span></div>
    <div class="arrow" aria-hidden="true">→</div>
    <div class="stage ${rankClass}"><b>${rankText}</b><span>rank of the real tumour</span></div>`;
  $('verdict').textContent = verdict;

  // The last step's text says how it went on this scan.
  const answer = STEPS[STEPS.length - 1];
  if (pickedTumour) {
    answer.text += pickedTumour.rank === 1
      ? ' Our top pick, #1, sits right on it.'
      : ` Our pick #${pickedTumour.rank} sits on it.`;
  } else if (summary && summary.tumours > 0) {
    answer.text += ' None of our picks land on it this time.';
  }

  const list = $('picks');
  for (const c of candidates.slice(0, 6)) {
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.rank = c.rank;
    button.innerHTML = `
      <span class="rank">#${c.rank}</span>
      <span class="what">${c.diameter_mm} mm · roundness ${c.roundness.toFixed(2)}
        ${c.is_nodule ? '<em class="tag pick">picked</em>' : ''}
        ${c.is_tumour ? '<em class="tag">real tumour</em>' : ''}</span>
      <span class="score">${Math.floor(c.score * 100)}%</span>`;
    button.addEventListener('click', () => {
      state.selected = state.selected === c.rank ? null : c.rank;
      if (state.selected) {
        state.slice = c.slice;
        state.layers.add(c.is_nodule ? 'picked' : 'candidates');
      }
      refreshButtons();
      draw();
    });
    item.appendChild(button);
    list.appendChild(item);
  }
}

function setStep(i) {
  state.step = i;
  state.layers = new Set(STEPS[i].layers);
  $('step-text').textContent = STEPS[i].text;
  refreshButtons();
  draw();
}

function refreshButtons() {
  [...$('steps').children].forEach((b, i) => b.classList.toggle('on', i === state.step));
  for (const b of $('layers').children) {
    const on = state.layers.has(b.dataset.layer);
    b.classList.toggle('on', on);
    b.setAttribute('aria-pressed', on);
  }
  for (const b of $('picks').querySelectorAll('button')) {
    b.classList.toggle('on', Number(b.dataset.rank) === state.selected);
  }
}

// Where slice i sits inside the grid pictures.
function tile(i) {
  const { rows, cols, columns } = state.info;
  return { x: (i % columns) * cols, y: Math.floor(i / columns) * rows };
}

function draw() {
  const { info } = state;
  if (!info) return;
  const { rows, cols, candidates } = info;
  const { x, y } = tile(state.slice);
  const scale = canvas.width / cols;

  // 1. The CT slice itself.
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(ctImage, x, y, cols, rows, 0, 0, canvas.width, canvas.height);

  // 2. The coloured layers, worked out pixel by pixel from the mask picture.
  if (state.layers.size) {
    maskCtx.clearRect(0, 0, cols, rows);
    maskCtx.drawImage(maskImage, x, y, cols, rows, 0, 0, cols, rows);
    const mask = maskCtx.getImageData(0, 0, cols, rows).data;
    const out = layerCtx.createImageData(cols, rows);
    paintLayers(mask, out.data, cols, rows);
    layerCtx.putImageData(out, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(layerCanvas, 0, 0, canvas.width, canvas.height);
  }

  // 3. Rings and rank numbers around picked nodules on this slice.
  if (state.layers.has('picked') || state.selected) {
    for (const c of candidates) {
      const chosen = c.rank === state.selected;
      const show = (c.is_nodule && state.layers.has('picked')) || chosen;
      if (!show || state.slice < c.first_slice || state.slice > c.last_slice) continue;
      const radius = Math.max(10, (c.diameter_mm / info.spacing_mm[1]) * scale * 0.8);
      const cx = (c.col + 0.5) * scale;
      const cy = (c.row + 0.5) * scale;
      ctx.lineWidth = chosen ? 4 : 2;
      ctx.strokeStyle = chosen ? '#ffffff' : 'rgba(244,114,182,0.95)';
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = `bold ${Math.round(canvas.width / 28)}px system-ui, sans-serif`;
      ctx.fillStyle = chosen ? '#ffffff' : '#f9a8d4';
      ctx.textAlign = 'left';
      ctx.fillText(`#${c.rank}`, cx + radius * 0.75, cy - radius * 0.75);
    }
  }

  $('slider').value = state.slice;
  $('slice-badge').textContent = `Slice ${state.slice + 1} / ${info.slices}`;
}

// Turn the mask colours into see-through coloured layers.
// Lungs and the experts' outline are drawn as outlines, blobs are filled in.
function paintLayers(mask, out, cols, rows) {
  const { candidates } = state.info;
  const show = state.layers;
  const at = (r, c) => (r * cols + c) * 4;

  // Is this pixel on the edge of a region? (inside, but a neighbour is outside)
  const isEdge = (r, c, channel, inside) => {
    if (!inside(mask[at(r, c) + channel])) return false;
    if (r === 0 || c === 0 || r === rows - 1 || c === cols - 1) return true;
    return !inside(mask[at(r - 1, c) + channel]) || !inside(mask[at(r + 1, c) + channel])
      || !inside(mask[at(r, c - 1) + channel]) || !inside(mask[at(r, c + 1) + channel]);
  };
  const on = (v) => v > 127;
  const set = (i, colour, alpha) => {
    out[i] = colour[0]; out[i + 1] = colour[1]; out[i + 2] = colour[2]; out[i + 3] = alpha;
  };

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = at(r, c);
      const rank = mask[i + 1];
      if (show.has('truth') && isEdge(r, c, 2, on)) { set(i, COLOURS.truth, 255); continue; }
      // Some privacy browsers change read-back colours a tiny bit. A rank
      // whose blob isn't on this slice is just noise, so we skip it.
      const blob = rank > 0 ? candidates[rank - 1] : null;
      const real = blob && state.slice >= blob.first_slice && state.slice <= blob.last_slice;
      const chosen = rank === state.selected;
      if (real && ((show.has('picked') && blob.is_nodule) || chosen)) {
        set(i, chosen ? [255, 255, 255] : COLOURS.picked, chosen ? 140 : 190);
        continue;
      }
      if (real && show.has('candidates')) { set(i, COLOURS.candidates, 170); continue; }
      if (show.has('lungs')) {
        if (isEdge(r, c, 0, on)) set(i, COLOURS.lungs, 255);
        else if (on(mask[i])) set(i, COLOURS.lungs, 38);
      }
    }
  }
}

function moveSlice(by) {
  const last = state.info.slices - 1;
  state.slice = Math.min(last, Math.max(0, state.slice + by));
  draw();
}

function hookUpControls() {
  $('slider').addEventListener('input', (e) => {
    state.slice = Number(e.target.value);
    draw();
  });

  // Mouse wheel or trackpad over the picture moves through slices.
  let wheelLeftover = 0;
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    wheelLeftover += e.deltaY;
    const steps = Math.trunc(wheelLeftover / 40);
    if (steps) { wheelLeftover -= steps * 40; moveSlice(steps); hideHint(); }
  }, { passive: false });

  // Dragging sideways with a finger or the mouse also moves through slices.
  // Up and down drags are left alone so the page can still scroll on phones.
  let dragX = null;
  const stopDrag = () => { dragX = null; };
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return; // only the main mouse button, or a finger
    dragX = e.clientX;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointerup', stopDrag);
  canvas.addEventListener('pointercancel', stopDrag);
  canvas.addEventListener('lostpointercapture', stopDrag);
  canvas.addEventListener('pointermove', (e) => {
    if (dragX === null) return;
    if (e.pointerType === 'mouse' && e.buttons === 0) { stopDrag(); return; }
    const steps = Math.trunc((e.clientX - dragX) / 8);
    if (steps) { dragX += steps * 8; moveSlice(steps); hideHint(); }
  });

  // Arrow keys move through slices when the picture has focus (click or Tab
  // to it). Elsewhere they scroll the page as usual.
  canvas.addEventListener('keydown', (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'ArrowUp' || e.key === 'ArrowRight') { moveSlice(1); e.preventDefault(); }
    if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') { moveSlice(-1); e.preventDefault(); }
  });

  // Play runs through all the slices like a little film, over and over.
  let timer = null;
  $('play').addEventListener('click', () => {
    state.playing = !state.playing;
    $('play').textContent = state.playing ? '❚❚' : '▶';
    $('play').setAttribute('aria-label', state.playing ? 'Pause' : 'Play');
    clearInterval(timer);
    if (state.playing) {
      hideHint();
      timer = setInterval(() => {
        state.slice = (state.slice + 1) % state.info.slices;
        draw();
      }, 70);
    }
  });
}

function hideHint() {
  $('hint').classList.add('gone');
}

start();
