const byId = id => document.getElementById(id);
const picture = byId('photo');
const overlay = byId('overlay');
const status = byId('status');
const run = byId('run');
const prediction = byId('prediction');
const annotation = byId('annotation');
const ns = 'http://www.w3.org/2000/svg';
let catalog, active, worker, busy = false, version = 0, uploadURL;

function drawPose(points, color, hollow) {
  const group = document.createElementNS(ns, 'g');
  group.setAttribute('stroke', color);
  const unit = Math.max(active.width, active.height) / 480;
  function shape(tag, attributes) {
    const el = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
    group.append(el);
    return el;
  }
  for (const [a, b] of catalog.skeleton) {
    shape('line', {x1: points[a][0], y1: points[a][1], x2: points[b][0], y2: points[b][1],
      'stroke-width': unit * 2, 'stroke-dasharray': hollow ? [5*unit, 3*unit].join(' ') : 'none'});
  }
  for (const [x, y] of points) {
    shape('circle', {cx: x, cy: y, r: unit * (hollow ? 4 : 3), fill: hollow ? 'none' : color,
      stroke: hollow ? color : '#162a20', 'stroke-width': unit * 1.3});
  }
  overlay.append(group);
}

function redraw() {
  overlay.replaceChildren();
  if (!active) return;
  overlay.setAttribute('viewBox', '0 0 ' + active.width + ' ' + active.height);
  if (prediction.checked && active.predicted) drawPose(active.predicted, '#c8ff60', false);
  if (annotation.checked && active.annotation) drawPose(active.annotation, '#64def7', true);
}

async function select(item) {
  const ticket = ++version;
  active = null;
  run.disabled = true;
  overlay.replaceChildren();
  for (const btn of byId('samples').children) btn.setAttribute('aria-pressed', String(btn.dataset.file === item.file));
  picture.src = item.file;
  picture.alt = item.title;
  byId('caption').textContent = item.title;
  byId('origin').textContent = item.predicted ? 'Saved test prediction' : 'Your photograph';
  status.textContent = 'Opening photograph…';
  annotation.disabled = !item.annotation;
  if (!item.annotation) annotation.checked = false;
  try {
    await picture.decode();
    if (ticket !== version) return;
    active = {...item, width: picture.naturalWidth, height: picture.naturalHeight};
    redraw();
    run.disabled = busy;
    status.textContent = busy ? 'Finishing the previous prediction…' : '';
  } catch {
    if (ticket === version) status.textContent = 'This image could not be opened. Choose a JPEG, PNG or WebP photograph.';
  }
}

function finish() {
  busy = false;
  run.disabled = !active;
}

function startWorker() {
  worker = new Worker(new URL('inference.js', import.meta.url), {type: 'module'});
  worker.onmessage = ({data}) => {
    if (data.type === 'progress') {
      if (data.ticket === version) status.textContent = data.message;
      return;
    }
    finish();
    if (data.ticket !== version || !active) {
      if (active) status.textContent = '';
      return;
    }
    if (data.type === 'error') {
      status.textContent = 'Inference failed. Check your connection and try again. ' + data.message;
      return;
    }
    const detected = data.score >= 0.3;
    active.predicted = detected ? data.points.map(([x, y]) => [x * active.width, y * active.height]) : null;
    prediction.checked = true;
    redraw();
    byId('origin').textContent = 'Browser inference';
    status.textContent = detected ? 'Detection score ' + data.score.toFixed(3) + ' · 17 landmarks' : 'No confident primate detection. Try a closer view.';
  };
  worker.onerror = () => {
    worker.terminate();
    worker = null;
    finish();
    status.textContent = 'The browser inference worker could not start. Reload the page or try a current browser.';
  };
}

run.addEventListener('click', () => {
  if (!active || busy) return;
  busy = true;
  run.disabled = true;
  status.textContent = 'Preparing image…';
  try {
    const side = 384;
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = side;
    const context = canvas.getContext('2d', {willReadFrequently: true});
    context.drawImage(picture, 0, 0, side, side);
    const pixels = context.getImageData(0, 0, side, side).data;
    if (!worker) startWorker();
    worker.postMessage({ticket: version, pixels}, [pixels.buffer]);
  } catch {
    finish();
    status.textContent = 'Unable to prepare this photo for inference. Try another image.';
  }
});

byId('upload').addEventListener('change', event => {
  const file = event.target.files[0];
  if (!file) return;
  if (uploadURL) URL.revokeObjectURL(uploadURL);
  uploadURL = URL.createObjectURL(file);
  select({file: uploadURL, title: file.name});
  event.target.value = '';
});
prediction.addEventListener('change', redraw);
annotation.addEventListener('change', redraw);

async function init() {
  const response = await fetch('samples.json');
  if (!response.ok) throw Error('samples unavailable');
  catalog = await response.json();
  for (const sample of catalog.samples) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sample';
    btn.dataset.file = sample.file;
    btn.title = sample.title;
    btn.setAttribute('aria-label', sample.title);
    const thumb = new Image();
    thumb.src = sample.file;
    thumb.alt = '';
    btn.append(thumb);
    btn.addEventListener('click', () => select(sample));
    byId('samples').append(btn);
  }
  await select(catalog.samples[0]);
}
init().catch(() => { status.textContent = 'The samples could not be loaded. Refresh to try again.'; });
