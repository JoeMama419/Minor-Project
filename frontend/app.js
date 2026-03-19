const API_BASE = 'http://localhost:8000';

/* ── State ── */
let state = { modality: null, files: [], model: null };

/* ── STEP 1: Modality Selection ── */
function selectModality(m) {
  state.modality = m;

  ['ct', 'ctpet'].forEach(id =>
    document.getElementById('card-' + id).classList.remove('selected')
  );
  document.getElementById('card-' + m).classList.add('selected');
  document.getElementById('num1').classList.add('active');

  // Unlock upload step
  document.getElementById('step2').classList.remove('locked');
  document.getElementById('num2').classList.add('active');

  // Update upload zone text based on modality
  document.getElementById('upload-sub').innerHTML =
    m === 'ct'
      ? 'Accepts .nii, .nii.gz, .dcm — single channel CT'
      : 'Accepts .nii, .nii.gz, .dcm — upload CT and PET files';

  document.getElementById('upload-title').textContent =
    m === 'ct' ? 'Drop CT scan here' : 'Drop CT + PET scans here';

  checkRunReady();
}

/* ── STEP 2: File Handling ── */
function handleDragOver(e) {
  e.preventDefault();
  document.getElementById('upload-zone').classList.add('drag-over');
}

function handleDragLeave() {
  document.getElementById('upload-zone').classList.remove('drag-over');
}

function handleDrop(e) {
  e.preventDefault();
  document.getElementById('upload-zone').classList.remove('drag-over');
  addFiles(Array.from(e.dataTransfer.files));
}

function handleFileSelect(e) {
  addFiles(Array.from(e.target.files));
}

function addFiles(newFiles) {
  newFiles.forEach(f => {
    if (!state.files.find(x => x.name === f.name)) state.files.push(f);
  });
  renderFileList();

  if (state.files.length > 0) {
    document.getElementById('step3').classList.remove('locked');
    document.getElementById('num3').classList.add('active');
  }
  checkRunReady();
}

function removeFile(name) {
  state.files = state.files.filter(f => f.name !== name);
  renderFileList();

  if (state.files.length === 0) {
    document.getElementById('step3').classList.add('locked');
  }
  checkRunReady();
}

function formatBytes(b) {
  if (b < 1024)    return b + ' B';
  if (b < 1048576) return (b / 1024).toFixed(1) + ' KB';
  return (b / 1048576).toFixed(1) + ' MB';
}

function renderFileList() {
  const list = document.getElementById('file-list');
  list.innerHTML = state.files.map(f => `
    <div class="file-item">
      <div class="file-icon">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <rect x="2" y="1" width="8" height="11" rx="1.5" stroke="#00d4b4" stroke-width="1.2"/>
          <path d="M5 4h4M5 6.5h4M5 9h2" stroke="#00d4b4" stroke-width="1" stroke-linecap="round"/>
        </svg>
      </div>
      <span class="file-name">${f.name}</span>
      <span class="file-size">${formatBytes(f.size)}</span>
      <button class="file-remove" onclick="removeFile('${f.name}')">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        </svg>
      </button>
    </div>
  `).join('');
}

/* ── STEP 3: Model Selection ── */
function selectModel(m) {
  state.model = m;

  ['detection', 'segmentation'].forEach(id =>
    document.getElementById('card-' + id).classList.remove('selected')
  );
  document.getElementById('card-' + m).classList.add('selected');
  checkRunReady();
}

/* ── Run Ready Check ── */
function checkRunReady() {
  const ready = state.modality && state.files.length > 0 && state.model;
  const rs = document.getElementById('run-section');

  rs.style.opacity      = ready ? '1' : '0.4';
  rs.style.pointerEvents = ready ? 'auto' : 'none';

  if (ready) {
    document.getElementById('run-hint').innerHTML =
      `Modality: <strong style="color:var(--accent)">${state.modality.toUpperCase()}</strong> · ` +
      `Model: <strong style="color:var(--accent2)">${state.model}</strong><br>` +
      `${state.files.length} file${state.files.length > 1 ? 's' : ''} queued`;
  }
}

/* ── Run Analysis (simulated) ── */


async function runAnalysis() {
  const sb = document.getElementById('status-bar');
  sb.className = 'status-bar visible processing';
  document.getElementById('status-spinner').style.display = '';
  setStatus('Uploading scan…', 'Sending to local server', 15);

  const formData = new FormData();
  formData.append('modality', state.modality);
  formData.append('model_type',    state.model);
  state.files.forEach(f => formData.append('files', f));

  try {
    setStatus('Running Ma3DSeg inference…', 'This may take a few minutes', 40);

    const response = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      body:   formData
    });

    const result = await response.json();

    if (result.status !== 'done') {
      throw new Error(result.detail || 'Server error');
    }

    setStatus('Analysis complete.', `Job: ${result.job_id}`, 100);
    document.getElementById('status-spinner').style.display = 'none';
    sb.className = 'status-bar visible done';
    renderResults(result);

  } catch (err) {
    setStatus('Error: ' + err.message, 'Check terminal for logs', 0);
    sb.className = 'status-bar visible error';
    document.getElementById('status-spinner').style.display = 'none';
  }
}

function setStatus(text, sub, pct) {
  document.getElementById('status-text').textContent = text;
  document.getElementById('status-sub').textContent  = sub;
  document.getElementById('progress-bar').style.width = pct + '%';
}

function renderResults(result) {
  document.getElementById('results-panel')?.remove();

  const panel = document.createElement('div');
  panel.id = 'results-panel';
  panel.style.cssText = `
    margin-top: 24px; padding: 24px;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; animation: slideIn 0.3s ease;
  `;

  panel.innerHTML = `
    <div style="font-family:'Syne',sans-serif;font-size:13px;font-weight:700;
                color:#fff;margin-bottom:16px;letter-spacing:0.04em;">
      Segmentation Results
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:20px;">
      ${statCard('Tumour Volume', result.stats.volume_cc + ' cm³', 'var(--accent)')}
      ${statCard('Voxel Count',  result.stats.voxel_count.toLocaleString(), 'var(--accent2)')}
    </div>
    <a href="${API_BASE}${result.download}" download
       style="display:inline-flex;align-items:center;gap:8px;padding:10px 20px;
              background:rgba(0,212,180,0.08);border:1px solid var(--accent);
              border-radius:6px;color:var(--accent);font-size:12px;
              text-decoration:none;font-family:'DM Mono',monospace;">
      ↓ Download NIfTI Mask
    </a>`;

  document.getElementById('run-section').after(panel);
}

function statCard(label, value, color) {
  return `
    <div style="padding:14px;background:var(--bg2);border:1px solid var(--border);border-radius:8px;">
      <div style="font-size:10px;color:var(--muted);letter-spacing:0.08em;
                  text-transform:uppercase;margin-bottom:6px;">${label}</div>
      <div style="font-family:'Syne',sans-serif;font-size:18px;
                  font-weight:700;color:${color};">${value}</div>
    </div>`;
}
