const form = document.querySelector('#analysis-form');
const sourceValue = document.querySelector('#source-value');
const sourceTabs = [...document.querySelectorAll('.source-tab')];
const sidebar = document.querySelector('.sidebar');
const uploadFields = document.querySelector('#upload-fields');
const mapFields = document.querySelector('#map-fields');
const fileInput = document.querySelector('#image-file');
const dropzone = document.querySelector('#dropzone');
const runButton = document.querySelector('#run-button');
const statusLine = document.querySelector('#form-status');
const colors = ['#347b55', '#e7795d', '#d3a83c', '#6889ad', '#8b6b9b', '#48a49a', '#bc6d45'];
let report = null;

document.querySelector('#report-date').textContent = new Intl.DateTimeFormat('en', { month: 'short', year: 'numeric' }).format(new Date()).toUpperCase();

function setSource(source) {
  sourceValue.value = source;
  uploadFields.hidden = source !== 'upload';
  mapFields.hidden = source !== 'map';
  sidebar.classList.toggle('map-mode', source === 'map');
  sourceTabs.forEach((tab) => {
    const active = tab.dataset.source === source;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
  });
  fileInput.required = source === 'upload';
  mapFields.querySelectorAll('input, select').forEach((field) => {
    field.disabled = source !== 'map';
    field.required = source === 'map' && ['latitude', 'longitude'].includes(field.name);
  });
  uploadFields.querySelectorAll('input').forEach((field) => {
    field.disabled = source !== 'upload';
  });
}

sourceTabs.forEach((tab) => tab.addEventListener('click', () => setSource(tab.dataset.source)));

fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  if (file) {
    document.querySelector('#file-title').textContent = file.name;
    document.querySelector('#file-meta').textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB · ${file.type || 'image'}`;
  }
});

dropzone.addEventListener('dragover', (event) => {
  event.preventDefault();
  dropzone.classList.add('dragover');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (event) => {
  event.preventDefault();
  dropzone.classList.remove('dragover');
  const [file] = event.dataTransfer.files;
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  fileInput.dispatchEvent(new Event('change'));
});

document.querySelector('#confidence').addEventListener('input', (event) => {
  document.querySelector('#confidence-value').value = Number(event.target.value).toFixed(2);
});
document.querySelector('#orientation-tolerance').addEventListener('input', (event) => {
  document.querySelector('#tolerance-value').value = `${event.target.value}°`;
});
document.querySelector('#azimuth-loss').addEventListener('input', updateEnergy);
document.querySelectorAll('.energy-input').forEach((input) => input.addEventListener('input', updateEnergy));

document.querySelector('#load-example').addEventListener('click', async () => {
  const button = document.querySelector('#load-example');
  button.disabled = true;
  try {
    const response = await fetch('/api/demo');
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not load example.');
    report = data;
    renderReport();
    statusLine.className = 'form-status';
    statusLine.textContent = 'Loaded saved local example; no external API was called.';
  } catch (error) {
    statusLine.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  statusLine.className = 'form-status loading';
  statusLine.textContent = sourceValue.value === 'map'
    ? 'Requesting map imagery and running the segmentation workflow…'
    : 'Uploading the image to the segmentation workflow…';
  runButton.disabled = true;
  runButton.querySelector('span').textContent = 'Analyzing site…';
  try {
    const response = await fetch('/api/analyze', { method: 'POST', body: new FormData(form) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Analysis failed.');
    report = data;
    renderReport();
    statusLine.className = 'form-status';
    statusLine.textContent = `Complete · ${data.detections.length} panel records received.`;
  } catch (error) {
    statusLine.className = 'form-status';
    statusLine.textContent = error.message || 'Could not reach the local analysis service.';
  } finally {
    runButton.disabled = false;
    runButton.querySelector('span').textContent = 'Run site analysis';
  }
});

function renderReport() {
  document.querySelector('#empty-state').hidden = true;
  document.querySelector('#results').hidden = false;
  document.querySelector('#metric-panels').textContent = report.detections.length.toLocaleString();
  document.querySelector('#metric-groups').textContent = report.groups.length.toString().padStart(2, '0');
  document.querySelector('#metric-mae').textContent = report.mae_deg == null ? '—' : `${report.mae_deg.toFixed(1)}°`;
  document.querySelector('#metric-reference').textContent = report.reference_azimuth == null ? 'set reference to compare' : `vs ${report.reference_azimuth.toFixed(0)}° reference`;
  document.querySelector('#group-count-label').textContent = `(${report.groups.length})`;
  document.querySelector('#row-count-label').textContent = `(${report.detections.length})`;
  document.querySelector('#image-dimensions').textContent = '';
  const image = document.querySelector('#overlay-image');
  image.src = report.overlay_url;
  image.hidden = false;
  document.querySelector('#image-placeholder').hidden = true;
  document.querySelector('#overlay-open').href = report.overlay_url;
  const rawLink = document.querySelector('#raw-link');
  rawLink.href = report.raw_url;
  rawLink.hidden = false;
  const warning = document.querySelector('#warning-banner');
  warning.textContent = report.warning || '';
  warning.hidden = !report.warning;
  renderCompass();
  renderGroups();
  renderRows();
  updateEnergy();
}

function renderCompass() {
  const canvas = document.querySelector('#compass');
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const center = width / 2;
  const radius = width * 0.36;
  ctx.clearRect(0, 0, width, width);
  ctx.strokeStyle = '#e2e7df';
  ctx.lineWidth = 1;
  for (const ring of [0.34, 0.67, 1]) {
    ctx.beginPath();
    ctx.arc(center, center, radius * ring, 0, Math.PI * 2);
    ctx.stroke();
  }
  for (let angle = 0; angle < 360; angle += 30) {
    const radians = (angle - 90) * Math.PI / 180;
    ctx.beginPath();
    ctx.moveTo(center + Math.cos(radians) * radius * 0.93, center + Math.sin(radians) * radius * 0.93);
    ctx.lineTo(center + Math.cos(radians) * radius * 1.02, center + Math.sin(radians) * radius * 1.02);
    ctx.stroke();
  }
  ctx.fillStyle = '#829083';
  ctx.font = '11px "DM Mono", monospace';
  ctx.textAlign = 'center';
  ctx.fillText('N', center, 18);
  ctx.fillText('S', center, width - 8);
  ctx.textAlign = 'left';
  ctx.fillText('E', width - 16, center + 4);
  ctx.textAlign = 'right';
  ctx.fillText('W', 16, center + 4);
  const maxCount = Math.max(1, ...report.groups.map((group) => group.count));
  report.groups.forEach((group, index) => {
    const radians = (group.azimuth_deg - 90) * Math.PI / 180;
    const pointRadius = radius * (0.5 + 0.43 * Math.sqrt(group.count / maxCount));
    const x = center + Math.cos(radians) * pointRadius;
    const y = center + Math.sin(radians) * pointRadius;
    const color = colors[index % colors.length];
    ctx.strokeStyle = `${color}70`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(center, center);
    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, Math.min(15, 6 + Math.sqrt(group.count)), 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#fff';
    ctx.font = '10px "DM Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(group.count), x, y);
  });
  const hasAngles = report.groups.length > 0;
  canvas.hidden = !hasAngles;
  document.querySelector('#compass-empty').hidden = hasAngles;
  document.querySelector('#compass-legend').innerHTML = report.groups.map((group, index) => `
    <div class="legend-row"><i class="legend-swatch" style="background:${colors[index % colors.length]}"></i>
    <span>Layout ${String(group.id).padStart(2, '0')}</span><strong>${group.azimuth_deg.toFixed(1)}°</strong><small>${group.count} panels</small></div>`).join('');
}

function renderGroups() {
  document.querySelector('#group-list').innerHTML = report.groups.map((group, index) => {
    const error = group.panel_indices.map((id) => report.detections[id].error_deg).filter(Number.isFinite);
    const mae = error.length ? `${(error.reduce((sum, value) => sum + value, 0) / error.length).toFixed(1)}° mean error` : 'No reference bearing';
    const confidence = group.mean_confidence == null ? '—' : `${(group.mean_confidence * 100).toFixed(0)}% avg confidence`;
    return `<article class="group-card"><div class="group-top"><span class="group-name"><i style="background:${colors[index % colors.length]}"></i>LAYOUT ${String(group.id).padStart(2, '0')}</span><small>${group.count} MODULES</small></div><div class="group-angle">${group.azimuth_deg.toFixed(1)}<small>°</small></div><div class="group-meta">${confidence} · ${mae}</div></article>`;
  }).join('') || '<div class="group-card">No mask-based orientation groups were returned.</div>';
}

function renderRows() {
  const query = document.querySelector('#table-search').value.trim().toLowerCase();
  const visible = report.detections.map((detection, index) => ({ detection, index })).filter(({ detection }) => {
    const text = `layout ${detection.orientation_id || ''} ${detection.azimuth_deg ?? ''} ${detection.class || ''}`.toLowerCase();
    return text.includes(query);
  });
  document.querySelector('#panel-rows').innerHTML = visible.slice(0, 1000).map(({ detection, index }) => {
    const groupIndex = Math.max(0, (detection.orientation_id || 1) - 1);
    const angle = Number.isFinite(detection.azimuth_deg) ? `${detection.azimuth_deg.toFixed(2)}°` : '—';
    const error = Number.isFinite(detection.error_deg) ? `${detection.error_deg.toFixed(2)}°` : '—';
    const confidence = Number.isFinite(detection.confidence) ? `${(detection.confidence * 100).toFixed(1)}%` : '—';
    return `<tr><td>${String(index + 1).padStart(3, '0')}</td><td><span class="table-group"><i style="background:${colors[groupIndex % colors.length]}"></i>${detection.orientation_id ? `L${String(detection.orientation_id).padStart(2, '0')}` : '—'}</span></td><td>${angle}</td><td>${error}</td><td>${confidence}</td><td>${Number.isFinite(detection.x) ? detection.x.toFixed(1) : '—'}</td><td>${Number.isFinite(detection.y) ? detection.y.toFixed(1) : '—'}</td><td>${Number.isFinite(detection.width) ? `${detection.width.toFixed(0)} × ${detection.height.toFixed(0)}` : '—'}</td></tr>`;
  }).join('');
  document.querySelector('#table-foot').textContent = `Showing ${Math.min(visible.length, 1000)} of ${visible.length} matching records · coordinates in input-image pixels`;
}

function updateEnergy() {
  if (!report) return;
  const moduleKw = Number(document.querySelector('#module-power').value) || 0;
  const specificYield = Number(document.querySelector('#specific-yield').value) || 0;
  const maxLoss = (Number(document.querySelector('#azimuth-loss').value) || 0) / 100;
  document.querySelector('#loss-value').value = `${Math.round(maxLoss * 100)}%`;
  const optimum = report.reference_azimuth ?? (report.latitude == null ? 0 : report.latitude >= 0 ? 180 : 0);
  const estimates = report.groups.map((group) => {
    const error = Math.abs((group.azimuth_deg - optimum + 180) % 360 - 180);
    const factor = 1 - maxLoss * (1 - Math.cos(error * Math.PI / 180)) / 2;
    const capacity = group.count * moduleKw;
    return { group, capacity, annual: capacity * specificYield * factor };
  });
  const totalKwh = estimates.reduce((sum, entry) => sum + entry.annual, 0);
  const capacity = estimates.reduce((sum, entry) => sum + entry.capacity, 0);
  document.querySelector('#metric-energy').textContent = totalKwh ? `${(totalKwh / 1000).toFixed(1)} M` : '—';
  document.querySelector('#energy-total').textContent = totalKwh ? `${Math.round(totalKwh).toLocaleString()} kWh` : '—';
  document.querySelector('#energy-capacity').textContent = `${capacity.toFixed(2)} kWp installed · reference ${optimum.toFixed(0)}°`;
  document.querySelector('#energy-breakdown').innerHTML = estimates.map((entry, index) => `
    <div class="energy-row"><span><i class="legend-swatch" style="display:inline-block;margin-right:7px;background:${colors[index % colors.length]}"></i>Layout ${String(entry.group.id).padStart(2, '0')} · ${entry.group.count} modules</span><strong>${Math.round(entry.annual).toLocaleString()} kWh</strong></div>`).join('') || '<div class="energy-row">No azimuth data available for an energy scenario.</div>';
}

document.querySelector('#table-search').addEventListener('input', renderRows);
document.querySelector('#csv-download').addEventListener('click', () => {
  if (!report) return;
  const columns = ['panel', 'orientation_id', 'azimuth_deg', 'error_deg', 'confidence', 'x', 'y', 'width', 'height'];
  const escape = (value) => `"${String(value ?? '').replaceAll('"', '""')}"`;
  const lines = [columns.join(','), ...report.detections.map((item, index) => [index + 1, ...columns.slice(1).map((key) => item[key])].map(escape).join(','))];
  const blob = new Blob([`\ufeff${lines.join('\r\n')}`], { type: 'text/csv;charset=utf-8' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = `solar-azimuth-${report.run_id}.csv`;
  link.click();
  URL.revokeObjectURL(link.href);
});

setSource('upload');