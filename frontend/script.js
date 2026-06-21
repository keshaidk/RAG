const API_URL = 'http://localhost:8000';
let isProcessing = false;

// ─────────────────────────────────────────────
// Upload
// ─────────────────────────────────────────────
async function uploadFile() {
    const input = document.getElementById('fileInput');
    const status = document.getElementById('uploadStatus');
    const btn = document.getElementById('uploadBtn');
    const fileInfo = document.getElementById('fileInfo');

    if (!input || !input.files || !input.files.length) {
        showStatus('выберите файл', 'error');
        return;
    }

    const file = input.files[0];
    const fd = new FormData();
    fd.append('file', file);

    btn.disabled = true;
    showStatus('загрузка ' + file.name + '...', 'loading');
    if (fileInfo) fileInfo.textContent = '';

    try {
        const r = await fetch(API_URL + '/ingest/file', {
            method: 'POST',
            body: fd
        });

        if (!r.ok) {
            const errorText = await r.text();
            throw new Error(errorText || 'ошибка загрузки');
        }

        const d = await r.json();

        let fileType = d.file_type || 'unknown';
        let typeLabel = fileType.toUpperCase().replace('.', '');

        showStatus('файл "' + file.name + '" загружен (' + typeLabel + ', ' + (d.chunks_added || 0) + ' частей)', 'success');
        if (fileInfo) {
            fileInfo.textContent = 'Размер: ' + (file.size / 1024).toFixed(1) + ' KB | Текст: ' + (d.text_length || 0) + ' символов';
        }
        input.value = '';
        await updateStats();
    } catch (e) {
        showStatus('ошибка: ' + e.message, 'error');
    } finally {
        btn.disabled = false;
    }
}

// ─────────────────────────────────────────────
// Ask Question
// ─────────────────────────────────────────────
async function askQuestion() {
    const input = document.getElementById('questionInput');
    const btn = document.getElementById('askBtn');

    if (!input) return;
    const q = input.value.trim();
    if (!q) {
        alert('введите вопрос');
        return;
    }
    if (isProcessing) return;

    isProcessing = true;
    btn.disabled = true;

    const section = document.getElementById('answerSection');
    const empty = document.getElementById('emptyState');
    if (section) section.classList.add('visible');
    if (empty) empty.style.display = 'none';

    const answerText = document.getElementById('answerText');
    const sourcesList = document.getElementById('sourcesList');
    const confidenceBadge = document.getElementById('confidenceBadge');
    const errorMsg = document.getElementById('errorMsg');

    if (answerText) answerText.innerHTML = '<div class="loading-spinner"></div> поиск в документах...';
    if (sourcesList) sourcesList.innerHTML = '';
    if (confidenceBadge) confidenceBadge.textContent = 'загрузка...';
    if (errorMsg) errorMsg.style.display = 'none';

    try {
        const startTime = performance.now();

        const r = await fetch(API_URL + '/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question: q, top_k: 5 })
        });

        if (!r.ok) {
            const errorText = await r.text();
            throw new Error(errorText || 'ошибка запроса');
        }

        const d = await r.json();
        const elapsed = (performance.now() - startTime) / 1000;

        displayAnswer(d, elapsed);
    } catch (e) {
        if (answerText) answerText.textContent = 'ошибка: ' + e.message;
        if (confidenceBadge) confidenceBadge.textContent = 'ошибка';
        showError(e.message);
    } finally {
        isProcessing = false;
        if (btn) btn.disabled = false;
    }
}

// ─────────────────────────────────────────────
// Display Answer
// ─────────────────────────────────────────────
function displayAnswer(d, elapsed) {
    const answerText = document.getElementById('answerText');
    const sourcesList = document.getElementById('sourcesList');
    const confidenceBadge = document.getElementById('confidenceBadge');
    const timeInfo = document.getElementById('timeInfo');

    if (answerText) {
        answerText.textContent = d.answer || 'нет ответа';
    }

    // Confidence
    let avgScore = 0;
    if (d.sources && d.sources.length) {
        avgScore = d.sources.reduce(function (sum, s) { return sum + (s.score || 0); }, 0) / d.sources.length;
    }

    if (confidenceBadge) {
        let level = 'low', label = 'низкая';
        if (avgScore > 0.7) { level = 'high'; label = 'высокая'; }
        else if (avgScore > 0.4) { level = 'medium'; label = 'средняя'; }

        confidenceBadge.className = 'confidence ' + level;
        confidenceBadge.textContent = 'уверенность: ' + (avgScore * 100).toFixed(0) + '% (' + label + ')';
    }

    // Sources
    if (sourcesList) {
        sourcesList.innerHTML = '';
        if (d.sources && d.sources.length) {
            d.sources.forEach(function (s) {
                const div = document.createElement('div');
                div.className = 'source-item';
                const sourceText = s.excerpt || s.text || '';
                div.innerHTML = '<span class="file-name">' + (s.id || 'источник') + '</span><span class="score">| ' + (s.score * 100).toFixed(0) + '%</span><div class="text">' + sourceText.substring(0, 200) + (sourceText.length > 200 ? '...' : '') + '</div>';
                sourcesList.appendChild(div);
            });
        } else {
            sourcesList.innerHTML = '<div style="color:#555;font-size:12px;">нет источников</div>';
        }
    }

    if (timeInfo) {
        timeInfo.textContent = (elapsed || 0).toFixed(2) + 'с';
    }
}

// ─────────────────────────────────────────────
// Stats
// ─────────────────────────────────────────────
async function updateStats() {
    try {
        const r = await fetch(API_URL + '/health');
        if (!r.ok) return;

        const d = await r.json();

        const chunksEl = document.getElementById('chunksCount');
        const docsEl = document.getElementById('docsCount');
        const lmEl = document.getElementById('lmStatus');
        const pdfEl = document.getElementById('pdfStatus');

        if (chunksEl) chunksEl.textContent = d.chroma_docs || 0;
        if (docsEl) docsEl.textContent = d.bm25_chunks || 0;

        if (lmEl) {
            const status = d.lmstudio || 'unavailable';
            lmEl.textContent = status === 'connected' ? '+' : 'x';
            lmEl.style.color = status === 'connected' ? '#8bc34a' : '#ef5350';
        }

        if (pdfEl) {
            pdfEl.textContent = d.pdf_support ? '+' : 'x';
            pdfEl.style.color = d.pdf_support ? '#8bc34a' : '#ef5350';
        }
    } catch (e) {
        console.log('Stats update failed:', e);
    }
}

// ─────────────────────────────────────────────
// Delete All Documents
// ─────────────────────────────────────────────
async function deleteAllDocs() {
    if (!confirm('удалить все документы?')) return;

    try {
        const listR = await fetch(API_URL + '/documents');
        if (!listR.ok) throw new Error('не удалось получить список');

        const list = await listR.json();
        let deleted = 0;

        if (list.documents && list.documents.length) {
            for (let i = 0; i < list.documents.length; i++) {
                const docId = list.documents[i];
                try {
                    await fetch(API_URL + '/documents', {
                        method: 'DELETE',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ doc_id: docId })
                    });
                    deleted++;
                } catch (e) {
                    console.log('Failed to delete ' + docId + ':', e);
                }
            }
        }

        showStatus('удалено ' + deleted + ' документов', 'success');

        const section = document.getElementById('answerSection');
        if (section) section.classList.remove('visible');

        const empty = document.getElementById('emptyState');
        if (empty) empty.style.display = 'block';

        const fileInfo = document.getElementById('fileInfo');
        if (fileInfo) fileInfo.textContent = '';

        await updateStats();
    } catch (e) {
        showStatus('ошибка: ' + e.message, 'error');
    }
}

// ─────────────────────────────────────────────
// Utilities
// ─────────────────────────────────────────────
function showStatus(msg, type) {
    const s = document.getElementById('uploadStatus');
    if (!s) return;
    s.textContent = msg;
    s.className = 'upload-status ' + type;
    if (type !== 'loading') {
        setTimeout(function () { s.className = 'upload-status'; }, 5000);
    }
}

function showError(msg) {
    const el = document.getElementById('errorMsg');
    if (!el) return;
    el.textContent = 'x ' + msg;
    el.style.display = 'block';
    setTimeout(function () { el.style.display = 'none'; }, 5000);
}

function setQuestion(t) {
    const input = document.getElementById('questionInput');
    if (input) {
        input.value = t;
        askQuestion();
    }
}

// ─────────────────────────────────────────────
// Init
// ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', function () {
    console.log('RAG фронтенд загружен');
    updateStats();
    setInterval(updateStats, 10000);

    // Проверка подключения к серверу
    fetch(API_URL + '/health')
        .then(function (r) { return r.json(); })
        .then(function (d) {
            console.log('Сервер доступен:', d);
            if (d.pdf_support) {
                document.querySelector('.badge').textContent = 'PDF / TXT / MD';
            }
        })
        .catch(function (e) {
            console.error('Сервер недоступен:', e);
            showError('Не удалось подключиться к серверу. Убедитесь что бекенд запущен.');
        });
});