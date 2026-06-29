const form = document.getElementById('predictForm');
const resultArea = document.getElementById('resultArea');
const analyzeBtn = document.getElementById('analyzeBtn');

function gaugeColor(pct) {
  if (pct < 30) return 'var(--success)';
  if (pct < 60) return 'var(--warning)';
  return 'var(--danger)';
}

function renderResult(data) {
  const isBenign = data.label === 'benign';
  const pct = isBenign ? data.malignant_probability : data.malignant_probability; // always show malignant risk on gauge
  const color = gaugeColor(pct);
  const verdictClass = isBenign ? 'positive' : 'negative';
  const verdictText = isBenign ? 'Likely Benign' : 'Likely Malignant';

  resultArea.innerHTML = `
    <div class="gauge-wrap">
      <div class="gauge" style="--pct:${pct}; --gauge-color:${color};">
        <div class="gauge-inner">
          <div class="gauge-value">${pct}%</div>
          <div class="gauge-label">Malignant risk</div>
        </div>
      </div>
      <div class="verdict ${verdictClass}">${verdictText}</div>
      <div class="result-detail">
        <div class="result-row"><span>P(benign)</span><span>${data.benign_probability}%</span></div>
        <div class="result-row"><span>P(malignant)</span><span>${data.malignant_probability}%</span></div>
      </div>
    </div>
  `;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<span class="spinner"></span>Analyzing...';

  const formData = new FormData(form);
  const payload = {};
  for (const [key, value] of formData.entries()) {
    payload[key] = parseFloat(value);
  }

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    resultArea.innerHTML = `<div class="result-empty">Something went wrong reaching the model: ${err}</div>`;
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = 'Analyze';
  }
});

async function loadSample(kind) {
  const res = await fetch(`/sample/${kind}`);
  const data = await res.json();
  for (const [key, value] of Object.entries(data)) {
    const input = document.getElementById(key);
    if (input) input.value = value;
  }
}

document.getElementById('loadBenign').addEventListener('click', () => loadSample('benign'));
document.getElementById('loadMalignant').addEventListener('click', () => loadSample('malignant'));
