const el = (id) => document.getElementById(id);
const video = el('film');
const seek = el('seek');
const kinds = { pass: 'Передача', shot: 'Удар' };
const rates = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3];
let source, api, points, positionKey, draftKey;
let frame = 0,
  pendingSeek = null,
  speed = 3,
  ready = false;
let events = new Map(),
  selected = null,
  filter = null;
const past = [],
  future = [];
let revision = 0,
  changed = 0,
  written = 0,
  saving = false,
  conflict = false;
let notification,
  lastRemember = 0;
const clamp = (n, max) => Math.min(max, Math.max(0, n));
const time = (i) => points[i] / 1e6;
const format = (seconds, precise = true) => {
  const ms = Math.round(seconds * 1000);
  const two = (n) => String(n).padStart(2, '0');
  return (
    two(Math.floor(ms / 60000)) +
    ':' +
    two(Math.floor(ms / 1000) % 60) +
    (precise ? `.${String(ms % 1000).padStart(3, '0')}` : '')
  );
};
function frameAt(seconds) {
  const micro = Math.round(seconds * 1e6);
  let lo = 0,
    hi = points.length;
  while (lo + 1 < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (points[mid] <= micro) lo = mid;
    else hi = mid;
  }
  return lo;
}
function error(text = '') {
  el('error').hidden = !text;
  el('error').textContent = text;
}
function flash(text, kind = '') {
  const item = el('toast');
  clearTimeout(notification);
  item.hidden = false;
  item.className = kind;
  item.textContent = text;
  notification = setTimeout(() => {
    item.hidden = true;
  }, 1100);
}
function stored(storage, key) {
  try {
    return JSON.parse(storage.getItem(key));
  } catch {
    return null;
  }
}
function remember() {
  if (!ready) return;
  try {
    localStorage.setItem(positionKey, JSON.stringify({ frame, speed }));
  } catch {}
}
function showFrame(i) {
  frame = i;
  seek.value = String(i);
  el('clock').textContent = format(time(i));
  el('frame').textContent = `Кадр ${i.toLocaleString('ru-RU')}`;
  el('move').disabled = selected === null || events.has(i);
  if (Date.now() - lastRemember > 3000) {
    remember();
    lastRemember = Date.now();
  }
}
function go(i) {
  if (!ready) return;
  video.pause();
  const next = clamp(i, points.length - 1);
  pendingSeek = next;
  // Seek inside the requested presentation interval to avoid rounding down at the boundary.
  const length = (points[next + 1] ?? Math.round(video.duration * 1e6)) - points[next];
  video.currentTime = (points[next] + Math.max(0, Math.min(length * 0.2, 2000))) / 1e6;
  showFrame(next);
  remember();
}
function toggle() {
  if (!ready) return;
  if (video.paused) video.play().catch(() => flash('Не удалось запустить видео'));
  else video.pause();
}
function playback() {
  el('play').setAttribute('aria-label', video.paused ? 'Воспроизвести' : 'Пауза');
  el('playIcon').setAttribute('d', video.paused ? 'M6 4l13 8-13 8z' : 'M5 5h4v14H5zM15 5h4v14h-4z');
  if (video.paused) remember();
}
function playbackRate(index) {
  speed = clamp(index, rates.length - 1);
  video.playbackRate = rates[speed];
  el('normal').textContent = `${rates[speed]}×`;
  el('slower').disabled = speed === 0;
  el('faster').disabled = speed === rates.length - 1;
  remember();
}
function onFrame(_, info) {
  if (ready && pendingSeek === null && !video.paused) showFrame(frameAt(info.mediaTime));
  video.requestVideoFrameCallback(onFrame);
}
function fallback() {
  if (ready && pendingSeek === null && !video.paused) showFrame(frameAt(video.currentTime));
  requestAnimationFrame(fallback);
}
function skip(s) {
  if (ready) go(frameAt(time(frame) + s));
}
function entries() {
  return Array.from(events, ([frame_id, event]) => ({ frame_id, event, ts: time(frame_id) })).sort(
    (a, b) => a.frame_id - b.frame_id,
  );
}
function payload() {
  return { match_id: source.match_id, title: source.title, sha256: source.sha256, revision, events: entries() };
}
function saveStatus(text, failed = false) {
  el('save').textContent = text;
  el('save').toggleAttribute('data-pending', written !== changed);
  el('retry').hidden = !failed || conflict;
  el('reload').hidden = !conflict;
  el('parquet').hidden = written !== changed;
  el('match').disabled = changed !== written;
}
function cacheDraft() {
  try {
    if (written === changed) sessionStorage.removeItem(draftKey);
    else sessionStorage.setItem(draftKey, JSON.stringify(payload()));
  } catch {}
}
async function save() {
  if (saving || conflict) return;
  saving = true;
  try {
    while (written !== changed) {
      saveStatus('Сохраняю…');
      const batch = changed;
      const response = await fetch(`${api}events`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload()),
        signal: AbortSignal.timeout?.(12000),
      });
      if (response.status === 409) {
        conflict = true;
        throw new Error(
          'Запись изменилась в другой вкладке. Скачайте свою копию в JSON. Существующие отметки защищены.',
        );
      }
      if (!response.ok) throw new Error();
      revision = (await response.json()).revision;
      written = batch;
      cacheDraft();
    }
    error();
    saveStatus('Сохранено');
  } catch (e) {
    video.pause();
    error(
      conflict
        ? e.message
        : 'Не удалось сохранить на диск. Проверьте запуск инструмента и повторите сохранение. Можно скачать копию в JSON.',
    );
    saveStatus('Не сохранено', true);
  } finally {
    saving = false;
  }
}
function draw() {
  if (!points) return;
  const canvas = el('marks');
  const w = Math.round(canvas.clientWidth * devicePixelRatio);
  canvas.width = w;
  canvas.height = 22;
  const ctx = canvas.getContext('2d');
  const palette = getComputedStyle(document.documentElement);
  const pass = palette.getPropertyValue('--pass');
  const shot = palette.getPropertyValue('--shot');
  for (const [i, kind] of events) {
    const x = Math.round((w * i) / (points.length - 1));
    ctx.fillStyle = kind === 'shot' ? shot : pass;
    ctx.fillRect(x, kind === 'shot' ? 0 : 16, Math.max(2, devicePixelRatio * 2), 6);
  }
}
function editPanel() {
  const kind = events.get(selected);
  el('edit').hidden = !kind;
  if (kind) el('selected').textContent = `${kinds[kind]} · ${format(time(selected))}`;
  el('move').disabled = !kind || events.has(frame);
}
function selectEvent(i) {
  selected = i;
  go(i);
  for (const button of el('list').querySelectorAll('button'))
    button.setAttribute('aria-current', String(Number(button.value) === i));
  editPanel();
}
function render() {
  const rows = entries().reverse();
  const passCount = rows.filter((v) => v.event === 'pass').length;
  el('count').textContent = rows.length;
  el('passes').querySelector('b').textContent = passCount;
  el('shots').querySelector('b').textContent = rows.length - passCount;
  el('passes').setAttribute('aria-pressed', String(filter === 'pass'));
  el('shots').setAttribute('aria-pressed', String(filter === 'shot'));
  el('undo').disabled = !past.length;
  el('redo').disabled = !future.length;
  const list = el('list');
  const fragment = document.createDocumentFragment();
  let active;
  for (const item of rows) {
    if (filter && filter !== item.event) continue;
    const li = document.createElement('li');
    const button = document.createElement('button');
    button.className = `row ${item.event}`;
    button.type = 'button';
    button.value = item.frame_id;
    button.textContent = kinds[item.event];
    button.title = `Перейти на кадр ${item.frame_id}`;
    button.setAttribute('aria-current', String(selected === item.frame_id));
    if (item.frame_id === selected) active = button;
    const stamp = document.createElement('time');
    stamp.textContent = format(item.ts);
    stamp.dateTime = `PT${item.ts}S`;
    button.append(stamp);
    li.append(button);
    fragment.append(li);
  }
  list.replaceChildren(fragment);
  el('empty').hidden = !!list.childElementCount;
  el('empty').querySelector('strong').textContent = filter ? 'Нет событий этого типа' : 'Пока нет отметок';
  el('empty').querySelector('p').textContent = filter
    ? 'Нажмите на фильтр ещё раз, чтобы увидеть все события.'
    : 'Нажмите 1 в момент передачи или 2 в момент удара.';
  editPanel();
  if (active) list.scrollTop = active.offsetTop - list.firstElementChild.offsetTop;
  draw();
}
function apply(patch, undo = false) {
  for (const { i, before, after } of patch) {
    const value = undo ? before : after;
    if (value) events.set(i, value);
    else events.delete(i);
  }
  selected = patch.find((change) => (undo ? change.before : change.after))?.i ?? null;
  if (filter && selected !== null && events.get(selected) !== filter) filter = null;
  changed++;
  cacheDraft();
  render();
  save();
}
function commit(patch) {
  if (conflict) return;
  past.push(patch);
  future.length = 0;
  apply(patch);
}
function mark(kind) {
  if (!ready || conflict) return;
  const before = events.get(frame);
  if (before !== kind) commit([{ i: frame, before, after: kind }]);
  flash(`${before === kind ? 'Уже отмечено' : kinds[kind]} · ${format(time(frame))}`, kind);
}
function undo(redo = false) {
  if (conflict) return;
  const patch = (redo ? future : past).pop();
  if (!patch) return;
  (redo ? past : future).push(patch);
  apply(patch, !redo);
  flash(redo ? 'Действие повторено' : 'Действие отменено');
}
function download(ext) {
  const content =
    ext === 'csv'
      ? '\ufeffframe_id,ts,event\r\n' +
        entries()
          .map((r) => [r.frame_id, r.ts.toFixed(6), r.event].join(','))
          .join('\r\n')
      : JSON.stringify(payload(), null, 2);
  const anchor = document.createElement('a');
  anchor.href = URL.createObjectURL(new Blob([content], { type: ext === 'csv' ? 'text/csv' : 'application/json' }));
  anchor.download = `${source.match_id}-events.${ext}`;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 5000);
}
function showModal(id) {
  video.pause();
  el(id).showModal();
}
const actions = {
  play: toggle,
  surface: toggle,
  back: () => go(frame - 1),
  next: () => go(frame + 1),
  back5: () => skip(-5),
  next5: () => skip(5),
  slower: () => playbackRate(speed - 1),
  normal: () => playbackRate(3),
  faster: () => playbackRate(speed + 1),
  pass: () => mark('pass'),
  shot: () => mark('shot'),
  undo: () => undo(),
  redo: () => undo(true),
  closeEdit: () => {
    selected = null;
    render();
  },
  move: () => {
    if (!events.has(selected) || events.has(frame)) return;
    commit([
      { i: selected, before: events.get(selected) },
      { i: frame, after: events.get(selected) },
    ]);
  },
  swap: () => {
    if (events.has(selected))
      commit([{ i: selected, before: events.get(selected), after: events.get(selected) === 'pass' ? 'shot' : 'pass' }]);
  },
  del: () => {
    if (events.has(selected)) commit([{ i: selected, before: events.get(selected) }]);
  },
  help: () => showModal('guide'),
  export: () => {
    el('exportNote').textContent = `${source.title} · Событий ${events.size}`;
    showModal('downloads');
  },
  csv: () => download('csv'),
  json: () => download('json'),
  retry: save,
  reload: () => {
    if (!conflict) return;
    download('json');
    sessionStorage.removeItem(draftKey);
    changed = written;
    location.reload();
  },
};
for (const [id, handler] of Object.entries(actions)) el(id).addEventListener('click', handler);
for (const [id, kind] of [
  ['passes', 'pass'],
  ['shots', 'shot'],
]) {
  el(id).onclick = () => {
    filter = filter === kind ? null : kind;
    selected = null;
    render();
  };
}
el('list').onclick = (e) => {
  const button = e.target.closest('button');
  if (button) selectEvent(Number(button.value));
};
seek.oninput = () => go(Number(seek.value));
seek.onpointerup = () => seek.blur();
video.onplay = playback;
video.onpause = playback;
video.onseeked = () => {
  if (pendingSeek !== null && !video.seeking) {
    showFrame(pendingSeek);
    pendingSeek = null;
  }
};
video.onended = () => showFrame(points.length - 1);
video.onerror = () => error('Не удалось открыть запись. Проверьте наличие файла и перезапустите инструмент.');
document.addEventListener('keydown', (e) => {
  if (
    !ready ||
    document.querySelector('dialog[open]') ||
    e.altKey ||
    e.isComposing ||
    e.target.matches('input:not([type=range]),select,textarea,[contenteditable=true]')
  )
    return;
  if (e.ctrlKey || e.metaKey) {
    if (e.code === 'KeyZ') {
      e.preventDefault();
      if (!e.repeat) undo(e.shiftKey);
    }
    return;
  }
  if (e.target === seek && e.code.startsWith('Arrow')) e.preventDefault();
  const key = {
    Digit1: 'pass',
    Numpad1: 'pass',
    Digit2: 'shot',
    Numpad2: 'shot',
    Space: 'play',
    ArrowRight: e.shiftKey ? 'next5' : 'next',
    ArrowLeft: e.shiftKey ? 'back5' : 'back',
    ArrowDown: 'slower',
    ArrowUp: 'faster',
    Equal: 'faster',
    Minus: 'slower',
    NumpadAdd: 'faster',
    NumpadSubtract: 'slower',
    Escape: 'closeEdit',
  }[e.code];
  if (!key) return;
  e.preventDefault();
  if (!e.repeat || key === 'back' || key === 'next') actions[key]();
});
window.addEventListener('resize', draw);
window.addEventListener('pagehide', remember);
window.addEventListener('beforeunload', (e) => {
  remember();
  if (changed !== written) {
    e.preventDefault();
    e.returnValue = true;
  }
});
async function get(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error();
  return res.json();
}
async function init() {
  const matches = await get('/api/matches');
  const picker = el('match');
  picker.replaceChildren(...matches.map((match) => new Option(match.title, match.id)));
  const current = new URL(location.href).searchParams.get('match') || stored(localStorage, 'marker.match');
  picker.value = matches.find((m) => m.id === current)?.id ?? matches[0].id;
  picker.onchange = () => {
    if (written !== changed) return;
    remember();
    location.href = `/?match=${picker.value}`;
  };
  api = `/api/${picker.value}/`;
  [points, source] = await Promise.all([get(`${api}timeline`), get(`${api}events`)]);
  document.title = `${source.title} · Разметка`;
  try {
    localStorage.setItem('marker.match', JSON.stringify(picker.value));
  } catch {}
  revision = source.revision;
  positionKey = `marker.${picker.value}.${source.sha256}`;
  draftKey = `${positionKey}.pending`;
  const progress = stored(localStorage, positionKey);
  const pending = stored(sessionStorage, draftKey);
  events = new Map((pending || source).events.map((row) => [row.frame_id, row.event]));
  if (pending) {
    changed = 1;
    revision = pending.revision;
  }
  el('parquet').onclick = () => {
    if (changed === written) location.href = `${api}events.parquet`;
  };
  seek.max = String(points.length - 1);
  const currentMatch = matches.find((m) => m.id === picker.value);
  const starts = currentMatch.halves || [];
  for (const [index, start] of starts.entries()) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = `${String(index + 1)}-й тайм`;
    btn.title = `К началу тайма · ${format(start, false)}`;
    btn.onclick = () => go(frameAt(Math.max(0, start - 3)));
    el('halves').append(btn);
  }
  video.onloadedmetadata = () => {
    ready = true;
    for (const id of ['pass', 'shot', 'play', 'seek', 'export']) el(id).disabled = false;
    el('duration').textContent = `/ ${format(video.duration, false)}`;
    playbackRate(progress?.speed ?? 3);
    go(progress?.frame ?? frameAt(Math.max(0, (starts[0] ?? 0) - 3)));
    saveStatus(events.size ? 'Сохранено' : 'Автосохранение');
    render();
    if (pending) save();
  };
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onFrame);
  else requestAnimationFrame(fallback);
  video.src = `${api}video`;
}
init().catch(() => {
  el('save').textContent = 'Нет связи';
  error('Не удалось открыть матч. Проверьте локальный сервер и обновите страницу.');
});
