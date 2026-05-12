/* ============================================
   ADVANCED PROMPT GENERATOR — FRONTEND JS
   Neo-brutalism UI controller
   ============================================ */

// ── CONFIG ───────────────────────────────────
const API_BASE_URL = '/api';  // API namespace for FastAPI

// ── DOM REFERENCES ───────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const els = {
    promptInput: $('#promptInput'),
    domainSelect: $('#domainSelect'),
    levelSelect: $('#levelSelect'),
    enhanceBtn: $('#enhanceBtn'),
    clearBtn: $('#clearBtn'),

    analysisCard: $('#analysisCard'),
    analysisBody: $('#analysisBody'),

    qualityBar: $('#qualityBar'),
    badgeQuality: $('#badgeQuality'),
    badgeReadability: $('#badgeReadability'),
    badgeConfidence: $('#badgeConfidence'),
    badgeTime: $('#badgeTime'),

    outputCard: $('#outputCard'),
    enhancedOutput: $('#enhancedOutput'),
    copyEnhancedBtn: $('#copyEnhancedBtn'),

    tabsWrapper: $('#tabsWrapper'),
    tabBtns: $$('.tab-btn'),
    tabPanels: $$('.tab-panel'),

    requirementsOutput: $('#requirementsOutput'),
    constraintsOutput: $('#constraintsOutput'),
    formatOutput: $('#formatOutput'),
    referencesOutput: $('#referencesOutput'),
    thoughtOutput: $('#thoughtOutput'),

    exportCard: $('#exportCard'),
    exportMdBtn: $('#exportMdBtn'),
    exportJsonBtn: $('#exportJsonBtn'),
    exportOutput: $('#exportOutput'),

    historyList: $('#historyList'),
    refreshHistoryBtn: $('#refreshHistoryBtn'),
    clearHistoryBtn: $('#clearHistoryBtn'),

    loadingOverlay: $('#loadingOverlay'),
    toast: $('#toast')
};

// ── STATE ────────────────────────────────────
let lastResult = null;

// ── INITIALIZATION ───────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    bindEvents();
    loadHistory();
});

function bindEvents() {
    els.enhanceBtn.addEventListener('click', handleEnhance);
    els.clearBtn.addEventListener('click', handleClear);
    els.copyEnhancedBtn.addEventListener('click', () => copyText(els.enhancedOutput.textContent));
    els.exportMdBtn.addEventListener('click', exportMarkdown);
    els.exportJsonBtn.addEventListener('click', exportJson);
    els.refreshHistoryBtn.addEventListener('click', loadHistory);
    els.clearHistoryBtn.addEventListener('click', handleClearHistory);

    els.tabBtns.forEach(btn => {
        btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    els.promptInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
            handleEnhance();
        }
    });
}

// ── API CALLS ────────────────────────────────

async function apiPost(path, body) {
    const res = await fetch(`${API_BASE_URL}${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
    }
    return res.json();
}

async function apiGet(path) {
    const res = await fetch(`${API_BASE_URL}${path}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
}

async function apiDelete(path) {
    const res = await fetch(`${API_BASE_URL}${path}`, { method: 'DELETE' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
}

// ── ENHANCE FLOW ─────────────────────────────

async function handleEnhance() {
    const prompt = els.promptInput.value.trim();
    if (!prompt) {
        showToast('Enter a prompt first', 'error');
        return;
    }

    showLoading(true);
    const startTime = performance.now();

    try {
        const options = {};
        if (els.domainSelect.value) {
            options.domain_hint = els.domainSelect.value;
        }

        const result = await apiPost('/enhance', { prompt, options });
        const duration = performance.now() - startTime;

        if (!result.success) {
            throw new Error(result.error || 'Enhancement failed');
        }

        lastResult = result;
        renderResult(result, duration);
        loadHistory();
        showToast('Prompt enhanced successfully', 'success');

    } catch (err) {
        console.error(err);
        showToast(err.message || 'Request failed', 'error');
    } finally {
        showLoading(false);
    }
}

function handleClear() {
    els.promptInput.value = '';
    els.domainSelect.value = '';
    hideOutputs();
    lastResult = null;
}

function hideOutputs() {
    els.analysisCard.style.display = 'none';
    els.qualityBar.style.display = 'none';
    els.outputCard.style.display = 'none';
    els.tabsWrapper.style.display = 'none';
    els.exportCard.style.display = 'none';
}

// ── RENDERING ────────────────────────────────

function renderResult(result, durationMs) {
    const analysis = result?.analysis ?? {};
    
    // Quality badges
    els.qualityBar.style.display = 'flex';
    els.badgeQuality.textContent = `Q: ${(analysis?.quality ?? 0).toFixed(1)}`;
    els.badgeReadability.textContent = `R: ${(analysis?.readability ?? 0).toFixed(1)}`;
    els.badgeConfidence.textContent = `C: ${(analysis?.confidence ?? 0).toFixed(1)}`;
    els.badgeTime.textContent = `${Math.round(result?.metadata?.processing_time_ms ?? durationMs)}ms`;

    // Enhanced prompt
    els.outputCard.style.display = 'block';
    els.enhancedOutput.textContent = result?.enhanced_prompt ?? '';

    // Tabs content
    els.tabsWrapper.style.display = 'block';

    const reqs = result?.requirements ?? [];
    els.requirementsOutput.innerHTML = reqs.length ? reqs
        .map(r => `<div class="list-item">${escapeHtml(r)}</div>`)
        .join('') : 'None';

    const constraints = result?.constraints ?? [];
    els.constraintsOutput.innerHTML = constraints.length ? constraints
        .map(c => `<div class="list-item">${escapeHtml(c)}</div>`)
        .join('') : 'None';

    els.formatOutput.textContent = result?.output_format ?? 'None';

    const refs = result?.references ?? [];
    els.referencesOutput.innerHTML = refs.length ? refs
        .map(ref => `<div class="list-item">${escapeHtml(ref)}</div>`)
        .join('') : 'None';

    // Thought process
    const thoughts = result?.thought_process ?? [];
    els.thoughtOutput.innerHTML = thoughts.length ? thoughts.map((task, i) => `
        <div class="thought-item">
            <div class="thought-header">
                <span class="thought-number">${i + 1}</span>
                <span>Subtask ${i + 1}</span>
            </div>
            <div class="thought-field">
                <div class="thought-field-label">Description</div>
                <div class="thought-field-value">${escapeHtml(task?.description ?? '')}</div>
            </div>
            <div class="thought-field">
                <div class="thought-field-label">Reasoning</div>
                <div class="thought-field-value">${escapeHtml(task?.reasoning ?? '')}</div>
            </div>
            <div class="thought-field">
                <div class="thought-field-label">Success Criteria</div>
                <div class="thought-field-value">${escapeHtml(task?.success_criteria ?? '')}</div>
            </div>
        </div>
    `).join('') : 'None';

    // Analysis panel
    els.analysisCard.style.display = 'block';
    renderAnalysis(analysis);

    // Export
    els.exportCard.style.display = 'block';
    els.exportOutput.value = '';
}

function renderAnalysis(analysis) {
    if (!analysis) return;
    const scoreClass = (v) => v >= 80 ? 'high' : v >= 60 ? 'medium' : 'low';

    const cScore = analysis?.complexity_score ?? 0;
    const cmpScore = analysis?.completeness_score ?? 0;
    const aScore = analysis?.ambiguity_score ?? 0;
    const invAScore = 100 - aScore;

    els.analysisBody.innerHTML = `
        <div class="analysis-grid">
            <div class="analysis-item">
                <div class="analysis-label">Domain</div>
                <div class="analysis-value">${formatDomain(analysis?.domain ?? 'unknown')}</div>
            </div>
            <div class="analysis-item">
                <div class="analysis-label">Intent</div>
                <div class="analysis-value">${formatIntent(analysis?.intent ?? 'unknown')}</div>
            </div>
            <div class="analysis-item">
                <div class="analysis-label">Words</div>
                <div class="analysis-value">${analysis?.word_count ?? 0}</div>
            </div>
            <div class="analysis-item">
                <div class="analysis-label">Sentences</div>
                <div class="analysis-value">${analysis?.sentence_count ?? 0}</div>
            </div>
            <div class="analysis-item">
                <div class="analysis-label">Style</div>
                <div class="analysis-value">${capitalize(analysis?.language_style ?? 'neutral')}</div>
            </div>
            <div class="analysis-item">
                <div class="analysis-label">Ambiguity</div>
                <div class="analysis-value">${aScore.toFixed(1)}%</div>
            </div>
        </div>

        <div class="metric-bar">
            <div class="metric-label">
                <span>Complexity</span>
                <span>${cScore.toFixed(1)}</span>
            </div>
            <div class="metric-track">
                <div class="metric-fill ${scoreClass(cScore)}" style="width:${cScore}%"></div>
            </div>
        </div>

        <div class="metric-bar">
            <div class="metric-label">
                <span>Completeness</span>
                <span>${cmpScore.toFixed(1)}</span>
            </div>
            <div class="metric-track">
                <div class="metric-fill ${scoreClass(cmpScore)}" style="width:${cmpScore}%"></div>
            </div>
        </div>

        <div class="metric-bar">
            <div class="metric-label">
                <span>Clarity (inverse ambiguity)</span>
                <span>${invAScore.toFixed(1)}</span>
            </div>
            <div class="metric-track">
                <div class="metric-fill ${scoreClass(invAScore)}" style="width:${invAScore}%"></div>
            </div>
        </div>

        <div style="margin-top:12px;">
            <div class="analysis-label">Keywords</div>
            <div class="keywords-list">
                ${(analysis?.keywords ?? []).slice(0, 10).map(k => `<span class="keyword-tag">${escapeHtml(k)}</span>`).join('')}
            </div>
        </div>

        ${(analysis?.missing_info ?? []).length ? `
        <div style="margin-top:12px;">
            <div class="analysis-label" style="color:#b91c1c;">Missing Information</div>
            <ul class="missing-list">
                ${analysis.missing_info.slice(0, 5).map(m => `<li>${escapeHtml(m)}</li>`).join('')}
            </ul>
        </div>
        ` : ''}

        ${(analysis?.ambiguity_markers ?? []).length ? `
        <div style="margin-top:12px;">
            <div class="analysis-label" style="color:#b91c1c;">Ambiguity Markers</div>
            <div class="keywords-list">
                ${analysis.ambiguity_markers.slice(0, 8).map(m => `<span class="keyword-tag" style="background:var(--accent-primary);">${escapeHtml(m)}</span>`).join('')}
            </div>
        </div>
        ` : ''}
    `;
}

// ── TABS ─────────────────────────────────────

function switchTab(tabId) {
    els.tabBtns.forEach(btn => {
        btn.classList.toggle('active', btn.dataset.tab === tabId);
    });
    els.tabPanels.forEach(panel => {
        panel.classList.toggle('active', panel.id === `tab-${tabId}`);
    });
}

// ── HISTORY ──────────────────────────────────

async function loadHistory() {
    try {
        const data = await apiGet('/history?limit=20');
        renderHistory(data.entries || []);
    } catch (err) {
        console.error('History load failed:', err);
        els.historyList.innerHTML = '<p class="empty-state">History unavailable</p>';
    }
}

function renderHistory(entries) {
    if (!entries || entries.length === 0) {
        els.historyList.innerHTML = '<p class="empty-state">No history yet</p>';
        return;
    }

    els.historyList.innerHTML = entries.map(entry => {
        const domain = entry?.analysis?.domain ?? entry?.domain ?? 'unknown';
        const score = entry?.analysis?.quality ?? entry?.quality_score ?? 0;
        return `
        <div class="history-item" data-id="${escapeHtml(entry?.id ?? '')}">
            <div class="history-meta">
                <span>${escapeHtml((entry?.timestamp ?? '').slice(0, 10))}</span>
                <span class="history-domain">${formatDomain(domain)}</span>
            </div>
            <div class="history-preview">${escapeHtml(entry?.prompt_preview ?? entry?.enhanced_prompt?.slice(0,50) ?? '')}</div>
            <div class="history-score">Q: ${score.toFixed(1)}</div>
        </div>
    `}).join('');
}

async function handleClearHistory() {
    if (!confirm('Clear all history?')) return;
    try {
        await apiDelete('/history');
        loadHistory();
        showToast('History cleared', 'success');
    } catch (err) {
        showToast('Failed to clear history', 'error');
    }
}

// ── EXPORT ───────────────────────────────────

function exportMarkdown() {
    if (!lastResult) {
        showToast('Nothing to export', 'error');
        return;
    }
    const enhancedPrompt = lastResult?.enhanced_prompt ?? '';
    const reqs = lastResult?.requirements ?? [];
    const constraints = lastResult?.constraints ?? [];
    const format = lastResult?.output_format ?? '';
    const refs = lastResult?.references ?? [];
    const thoughts = lastResult?.thought_process ?? [];

    const md = `# Enhanced Prompt

${enhancedPrompt}

## Requirements

${reqs.map(r => `- ${r}`).join('\n')}

## Constraints

${constraints.map(c => `- ${c}`).join('\n')}

## Output Format

${format}

## References

${refs.map(ref => `- ${ref}`).join('\n')}

## Thought Process

${thoughts.map((t, i) => `### Subtask ${i + 1}\n- **Description:** ${t?.description ?? ''}\n- **Reasoning:** ${t?.reasoning ?? ''}\n- **Success Criteria:** ${t?.success_criteria ?? ''}`).join('\n\n')}

---
*Generated by Advanced Prompt Generator v1.0.0*`;

    els.exportOutput.value = md;
    downloadFile(md, 'enhanced-prompt.md', 'text/markdown');
    showToast('Markdown exported', 'success');
}

function exportJson() {
    if (!lastResult) {
        showToast('Nothing to export', 'error');
        return;
    }
    const json = JSON.stringify(lastResult, null, 2);
    els.exportOutput.value = json;
    downloadFile(json, 'enhanced-prompt.json', 'application/json');
    showToast('JSON exported', 'success');
}

function downloadFile(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

// ── UTILITIES ────────────────────────────────

async function copyText(text) {
    if (!text) return;
    try {
        await navigator.clipboard.writeText(text);
        showToast('Copied to clipboard', 'success');
    } catch {
        showToast('Copy failed', 'error');
    }
}

function showToast(message, type = 'info') {
    els.toast.textContent = message;
    els.toast.style.display = 'block';
    els.toast.style.background = type === 'error' ? '#ef4444' : type === 'success' ? '#22c55e' : '#000000';
    els.toast.style.color = '#ffffff';

    clearTimeout(els.toast._timer);
    els.toast._timer = setTimeout(() => {
        els.toast.style.display = 'none';
    }, 3000);
}

function showLoading(show) {
    els.loadingOverlay.style.display = show ? 'flex' : 'none';
}

function escapeHtml(str) {
    if (!str) return '';
    return str
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function capitalize(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
}

function formatDomain(domain) {
    return capitalize(domain || 'general').replace(/_/g, ' ');
}

function formatIntent(intent) {
    return capitalize(intent || 'general').replace(/_/g, ' ');
}
