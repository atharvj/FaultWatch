import { plot } from './plot.js';

const byId = id => document.getElementById(id);
const mode = byId('mode');
const engine = byId('engine');
const sensor = byId('sensor');
const seek = byId('seek');
const play = byId('play');
const restart = byId('restart');
const speed = byId('speed');
const message = byId('message');
const auth = byId('auth');
const lifeChart = byId('life-chart');
const sensorChart = byId('sensor-chart');

const sensors = [
  ['Fan inlet temperature', '°R'],
  ['Low-pressure compressor outlet temperature', '°R'],
  ['High-pressure compressor outlet temperature', '°R'],
  ['Low-pressure turbine outlet temperature', '°R'],
  ['Fan inlet pressure', 'psia'],
  ['Bypass duct pressure', 'psia'],
  ['High-pressure compressor outlet pressure', 'psia'],
  ['Fan speed', 'rpm'],
  ['Core speed', 'rpm'],
  ['Engine pressure ratio', ''],
  ['High-pressure compressor static outlet pressure', 'psia'],
  ['Fuel flow / static outlet pressure', 'lb/s per psi'],
  ['Corrected fan speed', 'rpm'],
  ['Corrected core speed', 'rpm'],
  ['Bypass ratio', ''],
  ['Burner fuel-air ratio', ''],
  ['Bleed enthalpy', ''],
  ['Commanded fan speed', ''],
  ['Commanded corrected fan speed', ''],
  ['High-pressure turbine coolant bleed', 'lb/s'],
  ['Low-pressure turbine coolant bleed', 'lb/s'],
];
const lifeSeries = [
  { value: row => row.actual_rul_cycles, color: '#4b5492', dash: [6, 4] },
  { value: row => row.predicted_rul_cycles, color: '#006f60' },
];
const number = new Intl.NumberFormat('en', { maximumSignificantDigits: 7 });
const sensorValue = row => row.sensors[Number(sensor.value)];
const stored = () => mode.value === 'stored';

let catalog = null;
let rows = [];
let modelVersion = null;
let backend = null;
let storedCoverage = null;
let cursor = 0;
let hover = null;
let bearer = '';
let controller;
let playbackTimer;
let refreshTimer;
let storedEstimates = new Map();
let observedEngine;

sensors.forEach(([name], index) => sensor.add(new Option(`${index + 1} · ${name}`, index)));
sensor.value = '2';

function notice(text) {
  message.textContent = text;
  message.hidden = !text;
}

function stopPlayback() {
  clearInterval(playbackTimer);
  playbackTimer = undefined;
  play.textContent = 'Play';
}

function setCursor(index) {
  cursor = index;
  hover = null;
  seek.value = index + 1;
  byId('position').textContent = rows.length ? `Cycle ${rows[index].cycle} / ${rows.at(-1).cycle}` : '—';
  seek.setAttribute('aria-valuetext', byId('position').textContent);
  render();
}

function render() {
  const end = stored() ? rows.length - 1 : cursor;
  const visible = rows.slice(0, end + 1);
  const index = hover ?? cursor;
  const row = visible[index];
  const actual = row?.actual_rul_cycles;
  const estimate = row?.predicted_rul_cycles;
  const windowSize = catalog?.required_cycles ?? 20;
  const [sensorName, sensorUnit] = sensors[Number(sensor.value)];
  const formatSensor = value => sensorUnit ? `${number.format(value)} ${sensorUnit}` : number.format(value);

  byId('rul').textContent = estimate == null ? '—' : estimate.toFixed(1);
  byId('actual').textContent = actual == null ? '—' : actual;
  byId('actual-readout').hidden = stored();
  byId('forecast-note').textContent = modelVersion
    ? `${modelVersion} · ${backend ?? 'configured model'} · ${windowSize}-cycle input window`
    : `Estimates begin after ${windowSize} consecutive readings when a model is available.`;

  const hasTruth = rows[0]?.actual_rul_cycles != null;
  let lifeDetail = 'Use the replay position control to inspect any recorded cycle.';
  if (row) {
    if (estimate != null && actual != null) {
      const difference = estimate - actual;
      const rounded = Math.round(Math.abs(difference) * 10) / 10;
      lifeDetail = rounded === 0 ? `Cycle ${row.cycle} · Estimate matches the label to 0.1 cycles` :
        `Cycle ${row.cycle} · Estimate is ${rounded.toFixed(1)} cycles ${difference > 0 ? 'high' : 'low'}`;
    } else if (!stored() && row.cycle < windowSize) {
      lifeDetail = `Cycle ${row.cycle} · Waiting for ${windowSize} readings`;
    } else if (storedCoverage != null && row.cycle === rows.at(-1).cycle) {
      lifeDetail = `Cycle ${row.cycle} · ${storedCoverage} of ${windowSize} consecutive readings`;
    } else if (!modelVersion) {
      lifeDetail = `Cycle ${row.cycle} · Model unavailable. Run make train and restart the app.`;
    } else {
      lifeDetail = `Cycle ${row.cycle}`;
    }
    if (!stored() && !hasTruth) lifeDetail += ' · Actual labels unavailable';
  } else if (stored()) {
    lifeDetail = 'The chart includes estimates observed while this view is open.';
  }
  byId('life-detail').textContent = lifeDetail;
  byId('sensor-detail').textContent = row ? `Cycle ${row.cycle} · ${sensorName}: ${formatSensor(sensorValue(row))}` : '';

  let low = 0;
  let high = 100;
  if (rows.length) {
    const readings = rows.map(sensorValue);
    low = Math.min(...readings);
    high = Math.max(...readings);
    const padding = high === low ? Math.max(Math.abs(low) * 0.002, 0.01) : (high - low) * 0.09;
    low -= padding;
    high += padding;
  }
  const first = rows[0]?.cycle ?? 1;
  const last = rows.at(-1)?.cycle ?? 20;
  const maxLife = Math.max(1, ...rows.flatMap(
    row => [row.predicted_rul_cycles ?? 0, row.actual_rul_cycles ?? 0],
  ));
  const chartLife = Math.max(40, Math.ceil(maxLife / 40) * 40);
  lifeChart.locate = plot(lifeChart, visible, lifeSeries, { first, last, low: 0, high: chartLife }, index);
  sensorChart.locate = plot(
    sensorChart, visible, [{ value: sensorValue, color: '#28516a' }], { first, last, low, high }, index,
  );
}

function advance() {
  setCursor(Math.min(cursor + 1, rows.length - 1));
  if (cursor === rows.length - 1) {
    stopPlayback();
    byId('play-state').textContent = 'End of recording';
  }
}

function startPlayback() {
  if (cursor === rows.length - 1) setCursor(0);
  playbackTimer = setInterval(advance, 1000 / Number(speed.value));
  play.textContent = 'Pause';
  byId('play-state').textContent = 'Replaying';
}

function setOptions(engines) {
  const selected = engine.value;
  const ids = engines.map(item => String(item.engine_id));
  if (ids.length && ids.join(',') === Array.from(engine.options, item => item.value).join(',')) return;
  engine.replaceChildren(...engines.map(({engine_id}) =>
    new Option(`Engine ${String(engine_id).padStart(3, '0')}`, engine_id)));
  if (ids.includes(selected)) engine.value = selected;
  if (!engines.length) engine.add(new Option('No engines available', ''));
  engine.disabled = !engines.length;
}

function nextRequest() {
  controller?.abort();
  clearTimeout(refreshTimer);
  controller = new AbortController();
  return controller.signal;
}

async function get(path, signal, allowedStatus) {
  const headers = bearer ? { Authorization: `Bearer ${bearer}` } : {};
  const response = await fetch(path, { headers, signal });
  if (response.status === allowedStatus) return null;
  if (!response.ok) throw Object.assign(new Error(`HTTP ${response.status}`), { status: response.status });
  return response.json();
}

function showError(error) {
  const needsToken = error.status === 401 || error.status === 403;
  auth.hidden = !needsToken;
  notice(needsToken ? 'Enter a token with read access.' :
    error.status === 429 ? 'Request limit reached. Wait a moment and try again.' :
    'The dashboard could not load this data. Check that FaultWatch is running.');
}

function configureSource() {
  const isStored = stored();
  byId('source-title').textContent = isStored ? 'PostgreSQL' : 'NASA C-MAPSS FD001';
  byId('source-note').textContent = isStored
    ? 'Stored API readings · source supplied by sender' : 'Simulated C-MAPSS FD001 telemetry · replay';
  byId('playback').hidden = isStored;
  byId('timeline').hidden = isStored;
  setOptions(isStored ? [] : catalog.engines);
}

function presentReplay(run) {
  rows = run.readings;
  modelVersion = run.model_version;
  backend = run.backend;
  seek.max = rows.length;
  restart.disabled = play.disabled = seek.disabled = rows.length < 2;
  byId('play-state').textContent = 'Ready to play';
  setCursor(0);
}

async function loadStored(signal) {
  const engines = await get('/v1/engines', signal);
  if (signal.aborted) return;
  setOptions(engines);
  if (!engine.value) {
    byId('play-state').textContent = 'Waiting for readings';
    notice('Send data with make replay or the telemetry API.');
    return;
  }
  const path = `/v1/engines/${engine.value}`;
  const [history, prediction] = await Promise.all([
    get(`${path}/history`, signal),
    get(`${path}/prediction`, signal, 503),
  ]);
  if (signal.aborted) return;
  if (observedEngine !== engine.value) storedEstimates = new Map();
  observedEngine = engine.value;
  if (prediction?.status === 'ready') storedEstimates.set(prediction.cycle, prediction.predicted_rul_cycles);
  rows = history.map(row => ({ ...row, predicted_rul_cycles: storedEstimates.get(row.cycle) }));
  storedEstimates = new Map(rows.filter(row => row.predicted_rul_cycles != null)
    .map(row => [row.cycle, row.predicted_rul_cycles]));
  modelVersion = prediction?.model_version;
  storedCoverage = prediction?.status === 'insufficient_history' ? prediction.available_cycles : null;
  byId('play-state').textContent = 'Watching stored readings';
  setCursor(rows.length - 1);
}

async function loadEngine(refresh = false) {
  const signal = nextRequest();
  if (!refresh) {
    stopPlayback();
    rows = [];
    modelVersion = backend = null;
    storedCoverage = null;
    storedEstimates = new Map();
    restart.disabled = play.disabled = seek.disabled = true;
    byId('play-state').textContent = 'Loading engine…';
    setCursor(0);
  }
  notice('');
  try {
    if (stored()) await loadStored(signal);
    else if (engine.value) {
      const run = await get(`/v1/replay/${engine.value}`, signal);
      if (!signal.aborted) presentReplay(run);
    } else {
      notice('Run make train to prepare the NASA dataset, then restart FaultWatch.');
      byId('play-state').textContent = 'Replay unavailable';
    }
  } catch (error) {
    if (signal.aborted) return;
    if (error.status === 401 || error.status === 403) {
      rows = [];
      setCursor(0);
    }
    showError(error);
    byId('play-state').textContent = 'Data unavailable';
  } finally {
    if (!signal.aborted && stored() && auth.hidden) {
      refreshTimer = setTimeout(() => loadEngine(true), 2500);
    }
  }
}

async function initialize() {
  const signal = nextRequest();
  try {
    catalog = await get('/v1/replay', signal);
    if (signal.aborted) return;
    auth.hidden = true;
    mode.value = !catalog.engines.length && catalog.stored_telemetry ? 'stored' : 'replay';
    byId('mode-field').hidden = !(catalog.engines.length && catalog.stored_telemetry);
    configureSource();
    await loadEngine();
  } catch (error) {
    if (!signal.aborted) {
      showError(error);
      byId('play-state').textContent = 'Data unavailable';
    }
  }
}

auth.addEventListener('submit', event => {
  event.preventDefault();
  bearer = byId('token').value.trim();
  byId('token').value = '';
  initialize();
});
mode.addEventListener('change', () => {
  configureSource();
  loadEngine();
});
engine.addEventListener('change', () => loadEngine());
sensor.addEventListener('change', render);
play.addEventListener('click', () => {
  if (playbackTimer) {
    stopPlayback();
    byId('play-state').textContent = 'Paused';
  } else {
    startPlayback();
  }
});
restart.addEventListener('click', () => {
  stopPlayback();
  setCursor(0);
  byId('play-state').textContent = 'Ready to play';
});
speed.addEventListener('change', () => {
  if (playbackTimer) {
    stopPlayback();
    startPlayback();
  }
});
seek.addEventListener('input', () => {
  stopPlayback();
  setCursor(Number(seek.value) - 1);
  byId('play-state').textContent = 'Paused';
});
for (const chart of [lifeChart, sensorChart]) {
  chart.addEventListener('pointermove', event => {
    if (playbackTimer) return;
    hover = chart.locate?.(event.clientX - chart.getBoundingClientRect().left) ?? null;
    render();
  });
  chart.addEventListener('pointerleave', () => {
    hover = null;
    render();
  });
  new ResizeObserver(render).observe(chart);
}
render();
initialize();
