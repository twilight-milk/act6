document.addEventListener('DOMContentLoaded', function () {
  console.log("✅ JS Loaded Successfully");

  // ===== Charts: render simple model comparison only =====
  (function renderCharts() {
    const m = window.metrics || {};
    try {
      const l = (m.logistic_regression && Number(m.logistic_regression.accuracy)) || 0;
      const r = (m.random_forest && Number(m.random_forest.accuracy)) || 0;
      const g = (m.gradient_boost && Number(m.gradient_boost.accuracy)) || 0;
      const ctx = document.getElementById('modelComparisonChart');
      if (ctx && window.Chart) {
        new Chart(ctx, {
          type: 'doughnut',
          data: {
            labels: ['Logistic', 'Random Forest', 'Gradient Boost'],
            datasets: [{
              data: [l, r, g],
              backgroundColor: ['#4aa3ff', '#9b59b6', '#2ecc71'],
              borderColor: '#fff',
              borderWidth: 2
            }]
          },
          options: {
            responsive: true,
            plugins: {
              legend: { position: 'bottom' },
              tooltip: { callbacks: { label: ctx => `${ctx.label}: ${ctx.formattedValue}%` } }
            }
          }
        });
      }
    } catch (e) { console.warn('modelComparisonChart render failed', e); }
  })();

  const form = document.getElementById('fraudForm');
  const resultBox = document.getElementById('resultBox');

  form.addEventListener('submit', async function (e) {
    e.preventDefault(); // Stop page refresh

    const formData = new FormData(form);

    // Client-side validation
    const amountStr = formData.get('amount') ?? '';
    const originOldStr = formData.get('origin_old') ?? '';
    const originNewStr = formData.get('origin_new') ?? '';
    const destOldStr = formData.get('dest_old') ?? '';
    const destNewStr = formData.get('dest_new') ?? '';
    const stepStr = formData.get('step') ?? '';

    const floatSafe = (s) => {
      if (typeof s !== 'string') return NaN;
      // allow digits and optional decimal point only
      if (!/^\d+(\.\d+)?$/.test(s.trim())) return NaN;
      return Number(s);
    };

    const amount = floatSafe(amountStr);
    const origin_old = floatSafe(originOldStr);
    const origin_new = floatSafe(originNewStr);
    const dest_old = floatSafe(destOldStr);
    const dest_new = floatSafe(destNewStr);
    const step = floatSafe(stepStr);

    if (!Number.isFinite(amount) || !Number.isFinite(origin_old) || !Number.isFinite(origin_new)
        || !Number.isFinite(dest_old) || !Number.isFinite(dest_new) || !Number.isFinite(step)) {
      resultBox.innerHTML = `<p style="color:red;">❌ Please enter numeric values only (no letters or symbols).</p>`;
      return;
    }

    if (amount < 0 || amount > 9000000) {
      resultBox.innerHTML = `<p style="color:red;">❌ Amount must be between 0 and 9,000,000.</p>`;
      return;
    }

    try {
      const target = form.action || '/analyze';
      const method = (form.method || 'POST').toUpperCase();

      // Debug: show what we will send
      console.log("DEBUG: submitting form", { target, method, keys: Array.from(formData.keys()) });

      const response = await fetch(target, {
        method: method,
        body: formData
      });

      // always read text first to avoid "Unexpected end of JSON input"
      const text = await response.text();
      console.log("DEBUG: response", { status: response.status, statusText: response.statusText, contentType: response.headers.get('Content-Type'), bodyPreview: text && text.slice(0, 1000) });

      let data = null;

      if (text) {
        try {
          data = JSON.parse(text);
        } catch (parseErr) {
          resultBox.innerHTML = `<p style="color:red;">⚠️ Server returned invalid JSON:</p><pre>${text}</pre>`;
          return;
        }
      }

      if (!response.ok) {
        const errMsg = (data && data.error) ? data.error : (text || response.statusText);
        resultBox.innerHTML = `<p style="color:red;">❌ Error: ${errMsg}</p>`;
        return;
      }

      if (!data) {
        resultBox.innerHTML = `<p style="color:red;">⚠️ Empty JSON response from server.</p>`;
        return;
      }

      if (data.error) {
        resultBox.innerHTML = `<p style="color:red;">❌ Error: ${data.error}</p>`;
        return;
      }

      // Friendly, textual transaction summary
      const details = data.details || {};
      const fmt = (v) => {
        if (v === null || v === undefined) return 'N/A';
        const n = Number(v);
        return Number.isFinite(n) ? n.toLocaleString() : String(v);
      };

      // Extract numeric percent for bar width (strip % if present)
      const probNum = parseFloat(String(data.probability || '').replace('%', '')) || 0;

      resultBox.innerHTML = `
        <div class="result-summary">
          <h3 class="result-title">${data.result}</h3>

          <div class="prob-row">
            <div class="prob-label">Fraud Probability</div>
            <div class="prob-bar" aria-hidden="true">
              <div class="prob-fill" style="width:${probNum}%;"></div>
            </div>
            <div class="prob-value">${data.probability}</div>
          </div>

          ${data.adjusted ? `<p class="note">⚠️ Heuristic adjustment applied due to risk indicators.</p>` : ''}

          <div class="tx-details">
            <p><strong>Transaction Type:</strong> ${details['Transaction Type'] ?? 'N/A'}</p>
            <p><strong>Amount:</strong> $${fmt(details['Amount'])}</p>
            <p><strong>Origin Balance:</strong> $${fmt(details['Origin Old Balance'])} → $${fmt(details['Origin New Balance'])}</p>
            <p><strong>Destination Balance:</strong> $${fmt(details['Destination Old Balance'])} → $${fmt(details['Destination New Balance'])}</p>
            <p><strong>Step (time):</strong> ${fmt(details['Step'])}</p>
          </div>
        </div>
      `;
    } catch (err) {
      resultBox.innerHTML = `<p style="color:red;">⚠️ JavaScript Error: ${err.message}</p>`;
      console.error(err);
    }
  });
});
