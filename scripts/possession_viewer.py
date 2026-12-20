"""Build a standalone, file://-friendly browser for local possession reviews."""

import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

if __package__:
    from scripts.tactical_review import TEAMS
else:
    from tactical_review import TEAMS


def _videos(rows, dest):
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'data/evals/defense-v52/manifest.json').read_text(encoding='utf-8'))
    return {
        key: {
            'name': ' — '.join(TEAMS[key]),
            'video': quote(os.path.relpath(root / manifest[key]['video'], dest)),
        }
        for key in dict.fromkeys(r['match'] for r in rows)
    }


def _payload(rows, matches, cache, dest, **extra):
    original = cache / 'index.html'
    source = quote(os.path.relpath(original, dest)) if original.is_file() else None
    return json.dumps(dict(rows=rows, matches=matches, source=source, **extra), ensure_ascii=False).replace(
        '<', r'\u003c'
    )


def write_miss_viewer(dest, cache, diagnosis, causes, *, outcomes=None):
    """Replay the exact baseline references, including those still unmatched."""
    data = _payload(diagnosis, _videos(diagnosis, dest), cache, dest, missCauses=causes, outcomes=outcomes)
    page = _HTML.replace('Владения · Проверка по видео', 'Пропуски v6 · Повторная сверка')
    page = (
        page[: page.index('<h1>')]
        + """
<h1>Пропуски шестой версии</h1>
<p>Для каждого интервала из первой разметки показаны результат просмотра и совпадение в седьмой версии.
Совпадение по времени и команде само по себе не подтверждает контроль мяча.</p>
"""
        + page[page.index('<nav>') :]
    )
    page = page.replace('Выборка<select id="category"', 'Причина<select id="cause"')
    page = page.replace('</nav>', '<label>Седьмая версия<select id="status"></select></label></nav>')
    page = page.replace(
        '<strong id="phase">',
        '<a id="fragment" target="_blank" rel="noopener">Открыть MP4 с этого момента</a><strong id="phase">',
    )
    links = '<a href="diagnosis.csv">Все пропуски CSV</a><a href="causes.csv">Итоги по причинам</a>'
    if outcomes:
        page = page.replace('Пропуски v6 · Повторная сверка', 'Пропуски v11 · Проверка разметки')
        page = (
            page[: page.index('<h1>')]
            + """
<h1>Проверка пропусков v11 по видео</h1>
<p>Исходные совпадения сохранены. Для остальных владений подбирается свободный интервал той же команды
с IoU от 0,40. Нажмите на время, чтобы проверить границу в записи.</p>
"""
            + page[page.index('<nav>') :]
        )
        page = page.replace('Седьмая версия<select', 'Итог сверки<select')
        links += '<a href="summary.csv">По командам</a><a href="timed_matches.csv">Совпадения по видео</a>'
        links += '<a href="label_fixes.csv">Ошибки разметки</a>'
        links += '<a href="unmatched.csv">Без пары</a><a href="to_review.csv">Для перепроверки</a>'
    elif (dest / 'index.html').is_file():
        links += '<a href="index.html">Изменения владений</a>'
    page = page[: page.index('<footer>')] + '<footer>' + links + page[page.index('<a id="source"') :]
    (dest / 'misses.html').write_text(page.replace('/*DATA*/', data), encoding='utf-8')


def _versions(v9, v10, v11=False):
    if v11:
        return 'v10', 'v11'
    if v10:
        return 'v9', 'v10'
    return ('v8', 'v9') if v9 else ('v7', 'v8')


def write_edge_viewer(dest, cache, rows, *, v9: bool = False, v10: bool = False, v11: bool = False):
    """Show the original annotation and both predictions beside the visible endpoints."""
    versions = _versions(v9, v10, v11)
    kinds = dict(
        kick_in='Боковая',
        corner='Угловой',
        keeper='От ворот',
        kickoff='Центр',
        free_kick='Стандарт',
        open='С игры',
        unclear='Неясно',
    )
    cases = [
        dict(
            r,
            cause=r['kind'],
            verdict='real' if int(r['complete']) else 'unsure',
            # The later audit distinguishes all matches from newly fixed misses.
            status='TP' if int(r.get(versions[1] + '_tp', r.get('fixed', 0))) else 'FN',
            focus_start=r['ref_start'] if r['live_start'] in ('', None) else r['live_start'],
        )
        for r in rows
    ]
    data = _payload(cases, _videos(cases, dest), cache, dest, missCauses=kinds, edges=True, versions=versions)
    comparison = ' и '.join(versions)
    page = _HTML.replace('Владения · Проверка по видео', 'Границы владений · ' + comparison)
    page = (
        page[: page.index('<h1>')]
        + f"""
<h1>Границы владений по видео · {comparison}</h1>
<p>Статус показывает совпадение {versions[1]} с первой разметкой.
Под видео приведена отдельная сверка с уточнённым временем при IoU ≥ 0,40.
Если одна граница скрыта, пара не оценивается. Нажмите на время, чтобы перейти к этому моменту.</p>
"""
        + page[page.index('<nav>') :]
    )
    page = page.replace('Выборка<select id="category"', 'Начало игры<select id="cause"')
    page = page.replace('Контроль мяча<select', 'Видимость<select')
    page = page.replace('</nav>', '<label>Первая разметка<select id="status"></select></label></nav>')
    links = '<a href="edges.csv">Все границы</a><a href="edge_summary.csv">Точность</a>'
    if versions[1] == 'v9':
        links += '<a href="gaps.csv">Пропущенные в v8 вводы с боковой</a>'
    if v9 or v10 or v11 or (dest / 'index.html').is_file():
        links += '<a href="index.html">Изменения владений</a>'
    page = page[: page.index('<footer>')] + '<footer>' + links + page[page.index('<a id="source"') :]
    (dest / 'edges.html').write_text(page.replace('/*DATA*/', data), encoding='utf-8')


def _intervals(root, match):
    for name in ('episodes.json', 'contacts.json'):
        path = root / match / name
        if path.is_file():
            yield from json.loads(path.read_text(encoding='utf-8'))


def _attach_originals(rows, dest, *, v11=False, previous=None):
    """Keep distinct source intervals for joins, including the other team's touches."""
    history = {}
    originals = {}
    path = dest / 'lineage.csv'
    if path.is_file():
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for item in csv.DictReader(stream):
                case = f'{item["match"]}-{item["new_id"]}'
                team = TEAMS[item['match']][item['old_side'] == 'away']
                source = dict(team=team, start=float(item['old_start']), end=float(item['old_end']))
                history.setdefault(case, []).append(source)
                if item.get('old_id'):
                    originals[item['match'], item['old_id']] = source
    if v11:
        # A split creates a new ID with no parent assignment. The old interval
        # is context for replay only and must not be counted again in lineage.
        for match in {r['match'] for r in rows if r['case_id'] not in history}:
            splits = {f'{match}-{e["id"]}': e['split_from'] for e in _intervals(dest, match) if e.get('split_from')}
            if previous is not None and not any(key[0] == match for key in originals):
                for e in _intervals(previous, match):
                    originals[match, e['id']] = dict(
                        team=TEAMS[match][e['side'] == 'away'], start=e['start'], end=e['end']
                    )
            for row in rows:
                case = row['case_id']
                if row['match'] != match or case in history:
                    continue
                parent = row.get('split_from') or splits.get(case)
                if parent and (match, parent) in originals:
                    row['split_from'] = parent
                    history[case] = [originals[match, parent]]
    for row in rows:
        sources = sorted(history.get(row['case_id'], []), key=lambda s: s['start'])
        if sources:
            row['originals'] = sources
        # The focus may cover only a single contested touch within a longer merge.
        times = [
            float(row[k])
            for k in ('focus_start', 'focus_end', 'start', 'end', 'before_start', 'before_end')
            if row.get(k)
        ]
        times.extend(s[k] for s in sources for k in ('start', 'end'))
        row.update(windowStart=min(times), windowEnd=max(times))


def write_viewer(
    dest: Path,
    cache: Path,
    *,
    live: bool = False,
    duels: bool = False,
    additional=(),
    previous: Path | None = None,
    v7: bool = False,
    v8: bool = False,
    v9: bool = False,
    v10: bool = False,
    v11: bool = False,
) -> None:
    """Embed the review rows, linking to the source MP4s without copying them."""
    with (dest / 'verified.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    for row in additional:
        rows.append(
            dict(row, category='trajectory', cause='trajectory', focus_start=row['start'], focus_end=row['end'])
        )
    rows.sort(key=lambda r: (r['match'], float(r.get('focus_start', r['start'])), float(r['end'])))
    matches = _videos(rows, dest)
    v10 = v10 or v11
    if v10:
        _attach_originals(rows, dest, v11=v11, previous=previous)
    v9 = v9 or v10
    versions = _versions(v9, v10, v11) if v9 else None
    if duels:
        import polars as pl

        for key, match in matches.items():
            meta = json.loads((cache / key / 'input.json').read_text(encoding='utf-8'))
            match.update(length=meta['length'], width=meta['width'])
            path = cache / key / 'control.parquet' if v7 or v9 else (previous or dest) / key / 'trajectory.parquet'
            track = pl.read_parquet(path, columns=['ts', 'x_m', 'y_m', 'interpolated'])
            if v7 or v9:
                track = track.filter(~pl.col('interpolated'))
            flights = {}
            if v9:
                with (dest / key / 'flights.csv').open(encoding='utf-8-sig', newline='') as stream:
                    for sample in csv.DictReader(stream):
                        flights.setdefault(f'{key}-{sample["id"]}', []).append(
                            [
                                float(sample['ts']),
                                round(float(sample['u']), 1),
                                round(float(sample['v']), 1),
                                int(sample['estimated']),
                            ]
                        )
            for row in rows:
                if row['match'] != key:
                    continue
                if v9:
                    row['flight'] = flights.get(row['case_id'], [])
                start = float(row.get('windowStart', row['focus_start']))
                end = float(row.get('windowEnd', row['focus_end']))
                window = pl.col('ts').is_between(start - 3.1, end + 3)
                row['points'] = [
                    [round(t, 3), round(x, 2), round(y, 2), int(fake)]
                    for t, x, y, fake in track.filter(window).iter_rows()
                ]
    data = _payload(rows, matches, cache, dest, versions=versions)
    page = _HTML
    if live or v9:
        page = page.replace('diagnosis.csv', 'audit.csv').replace('Все расхождения', 'Все сопоставления')
        page = page.replace(
            '<a href="with_contacts.csv">',
            '<a href="strict.csv">IoU ≥ 0,50</a><a href="including_uncertain.csv">Со спорными отборами</a><a href="with_contacts.csv">',
        )
        page = page.replace(
            'Один эпизод может встречаться в нескольких выборках.',
            'Изменения относительно третьей версии. Для одного владения допускается одно совпадение.',
        )
    if duels or v9:
        page = page.replace('третьей версии', 'четвёртой версии').replace('Контроль мяча<select', 'Правка<select')
        page = page.replace("real:'Контроль есть', false:'Контроля нет'", "real:'Подтверждена', false:'Ошибка'")
        page = page.replace('Уточнение границ', 'Другие изменения').replace('К началу', 'К моменту правки')
        if duels:
            page = page.replace('<header>', _PITCH + '<header>').replace(
                'filterRows();\n</script>', _PLOT + '\nfilterRows();\n</script>'
            )
        if v8 or v9:
            if v9:
                heading = 'Изменения владений · ' + ' и '.join(versions)
                page = page.replace('Владения · Проверка по видео', heading)
                page = page.replace('Проверка владений по видео', heading)
                ordinal = {'v8': 'восьмой', 'v9': 'девятой', 'v10': 'десятой'}[versions[0]]
                page = page.replace('четвёртой версии', ordinal + ' версии')
                page = page.replace('Путь мяча за 1 с', 'Исходный трек на площадке за 1 с')
                if duels:
                    page = page.replace('<video id="film"', '<div style="position:relative"><video id="film"')
                    page = page.replace('</video>', '</video>' + _FLIGHT)
                    page = page.replace('function plot() {', _OVERLAY + '\nfunction plot() {\n  drawFlight();')
                    if v10:
                        page = page.replace('Показать мяч на видео', 'Показать траекторию ввода из v9')
                        if not v11 and (dest / 'partial_times.csv').exists():
                            page = page.replace(
                                '<footer>', '<footer><a href="partial_scores.csv">Пять ранних окончаний</a>'
                            )
                    else:
                        page = page.replace(
                            '<footer>',
                            '<footer><a href="trajectories.csv">Траектории</a><a href="camera_validation.csv">Проверка интерполяции</a>',
                        )
                page = page.replace(
                    'Время отсчитывается от начала записи.',
                    'Время отсчитывается от начала записи. Нажмите на время, чтобы перейти к этому моменту.',
                )
            else:
                page = page.replace('четвёртой версии', 'седьмой версии')
                page = page.replace('Проверка владений по видео', 'Вводы и границы владений · v8')
            page = page.replace(' · <span style="color:#a34804">● Расчёт</span>', '')
            page = page.replace(
                '<footer>',
                '<footer><a href="edges.html">Границы по видео</a><a href="edge_summary.csv">Точность</a><a href="lineage.csv">Исходные интервалы</a>',
            )
        elif v7:
            page = page.replace('четвёртой версии', 'шестой версии')
            page = page.replace('Проверка владений по видео', 'Изменения владений в седьмой версии')
            page = page.replace(' · <span style="color:#a34804">● Расчёт</span>', '')
            page = page.replace(
                '<footer>',
                '<footer><a href="misses.html">Все пропуски v6</a><a href="causes.csv">Причины пропусков</a><a href="lineage.csv">Исходные интервалы</a>',
            )
        elif previous is not None:
            page = page.replace('четвёртой версии', 'пятой версии')
            page = page.replace(
                '<footer>',
                '<footer><a href="without_colour.csv">Без цвета формы</a><a href="lineage.csv">Исходные интервалы</a>',
            )
            page = page.replace('Проверка владений по видео', 'Контроль мяча в борьбе')
        else:
            page = page.replace(
                '<footer>',
                '<footer><a href="without_gaps.csv">Без восстановления</a><a href="legacy_gaps.csv">Прежний трек</a><a href="gap_validation.csv">Проверка траектории</a>',
            )
        if additional:
            page = page.replace(
                'Все проверки CSV</a>', 'Проверки владений</a><a href="gap_checks.csv">Проверки разрывов</a>'
            )
    (dest / 'index.html').write_text(page.replace('/*DATA*/', data), encoding='utf-8')


_FLIGHT = """
<canvas id="flight" width="1920" height="1080" aria-hidden="true"
  style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></canvas></div>
<div id="flightTools" hidden>
<label><input type="checkbox" id="track" checked> Показать мяч на видео</label>
<small>Бирюзовое кольцо — детекция, оранжевое пунктирное — расчёт.
Длинные разрывы остаются пустыми.</small>
</div>
"""


_OVERLAY = """
function drawFlight() {
  const ctx = el('flight').getContext('2d');
  ctx.clearRect(0,0,1920,1080);
  if (!current?.flight || !el('track').checked) return;
  const t = film.currentTime;
  const point = current.flight.find(p => Math.abs(p[0]-t) <= .021);
  if (!point) return;
  const [,u,v,estimated] = point;
  ctx.beginPath();
  ctx.arc(u,v,31,0,Math.PI*2);
  ctx.setLineDash(estimated ? [15,9] : []);
  ctx.strokeStyle = '#0a1929';
  ctx.lineWidth = 9;
  ctx.stroke();
  ctx.strokeStyle = estimated ? '#ffae36' : '#52ffdf';
  ctx.lineWidth = 5;
  ctx.stroke();
}
el('track').addEventListener('change',drawFlight);
"""


_PITCH = """
<section>
  <canvas id="pitch" width="360" height="180" style="width:180px" aria-label="Траектория мяча за последнюю секунду"></canvas>
  <div>Путь мяча за 1 с
    <small><span style="color:#006451">● Наблюдение</span> · <span style="color:#a34804">● Расчёт</span></small>
    <small id="focus"></small>
    <small id="signal"></small>
  </div>
</section>
"""

_PLOT = """
function plot() {
  if (!current) return;
  const {length, width} = matches[current.match];
  const ctx = el('pitch').getContext('2d'), t = film.currentTime;
  ctx.fillStyle = '#e0edeb';
  ctx.fillRect(0,0,360,180);
  ctx.strokeStyle = '#7b9f9b';
  ctx.lineWidth = 2;
  ctx.strokeRect(4,4,352,172);
  ctx.strokeRect(4,4,176,172);
  ctx.beginPath();
  ctx.arc(180,90,25,0,Math.PI*2);
  ctx.stroke();
  let signal = (t < +(current.windowStart ?? current.focus_start)-3 || t > +(current.windowEnd ?? current.focus_end)+3)
    ? 'За пределами фрагмента' : 'Нет координат';
  for (const [time,x,y,estimated] of current.points) {
    const age = t-time;
    if (age < 0 || age > 1) continue;
    ctx.globalAlpha = 1 - age * .85;
    ctx.fillStyle = estimated ? '#bb550b' : '#006451';
    ctx.beginPath();
    ctx.arc(4+x*352/length,4+y*172/width,age < .05 ? 7 : 4,0,Math.PI*2);
    ctx.fill();
    if (age < .06) signal = estimated ? 'Координаты рассчитаны' : 'Мяч виден на треке';
  }
  ctx.globalAlpha = 1;
  el('focus').textContent = 'Проверка с ' + stamp(current.focus_start);
  el('signal').textContent = signal;
}
film.addEventListener('seeked',plot);
film.addEventListener('timeupdate',plot);
function drawFrame() {
  plot();
  if (!film.paused) requestAnimationFrame(drawFrame);
}
film.addEventListener('play',drawFrame);
"""


_HTML = r"""<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self' file:; img-src data:">
<link rel="icon" href="data:,">
<title>Владения · Проверка по видео</title>
<style>
* { box-sizing:border-box }
body { margin:auto; max-width:1440px; padding:2vw 3vw; background:#f4f6f7; color:#172734;
       font:15px/1.45 system-ui,sans-serif; font-variant-numeric:tabular-nums }
h1 { margin:0; font-size:clamp(23px,3vw,32px); letter-spacing:-.04em }
p { margin:6px 0; color:#475e6c }
a { color:#006451; margin-right:16px }
nav,section { display:flex; flex-wrap:wrap; gap:10px; margin:14px 0 }
label { flex:1 1 175px; min-width:0; font-size:13px; font-weight:600 }
select,button { padding:9px; border:1px solid #c9d4db; border-radius:7px; color:inherit;
                font:inherit; background:white; cursor:pointer }
select { display:block; margin-top:4px; width:100% }
button:hover,button[aria-current] { background:#dcf4eb; border-color:#148167; color:#00533e }
main { display:grid; grid-template-columns:minmax(370px,36%) 1fr; gap:20px; margin:12px 0 }
#list { display:grid; gap:5px; max-height:72vh; overflow:auto; align-content:start }
#list button { display:grid; grid-template-columns:auto 1fr auto; text-align:left; gap:9px;
               align-items:center; font-size:14px }
small { display:block; color:#516370 }
video { display:block; aspect-ratio:16/9; width:100%; background:#122630; border-radius:10px }
article { min-width:0 }
header { background:white; border-radius:9px; padding:12px 16px; overflow-wrap:anywhere }
header button { padding:2px 3px; border:0; color:#006451; text-decoration:underline; text-underline-offset:3px }
section { align-items:center; font-size:14px }
#phase { margin-left:auto }
#phase.active,[data-verdict="real"] { color:#006b50; font-weight:650 }
#error,[data-verdict="false"] { color:#a33020 }
[data-verdict="unsure"] { color:#885111 }
@media(max-width:850px) {
  main { display:flex; flex-direction:column-reverse; gap:10px }
  #list { max-height:38vh }
  label { flex-basis:40% }
  #phase { margin-left:0 }
}
</style>
<h1>Проверка владений по видео</h1>
<p>Один эпизод может встречаться в нескольких выборках. Контроль хотя бы на части интервала
не означает совпадения границ. Время отсчитывается от начала записи.</p>
<nav>
  <label>Матч<select id="match"></select></label>
  <label>Команда<select id="team"></select></label>
  <label>Выборка<select id="category"></select></label>
  <label>Контроль мяча<select id="verdict"></select></label>
</nav>
<strong id="count" role="status"></strong>
<main>
  <aside id="list"></aside>
  <article id="player">
    <video id="film" controls muted playsinline preload="metadata"></video>
    <p id="error" hidden>Не удалось открыть MP4. Проверьте путь к оригиналу и поддержку формата в браузере.</p>
    <section>
      <button id="restart">За 3 с до начала</button>
      <button id="exact">К началу</button>
      <button id="slow">Скорость 0,5×</button>
      <strong id="phase"></strong>
    </section>
    <header>
      <small id="id"></small>
      <strong id="title"></strong>
      <div><strong id="decision"></strong> · <span id="extent"></span></div>
      <p id="note"></p>
      <small id="evidence"></small>
      <p id="previous"></p><p id="reference"></p>
      <small id="causeText"></small>
    </header>
  </article>
</main>
<footer><a href="summary.csv">До и после</a><a href="with_contacts.csv">С учётом контактов</a><a href="verified.csv">Все проверки CSV</a><a href="diagnosis.csv">Все расхождения</a><a id="source" hidden>Первичная сверка</a></footer>
<script type="application/json" id="data">/*DATA*/</script>
<script>
const el = id => document.getElementById(id);
const {rows, matches, source, missCauses, edges, versions, outcomes} = JSON.parse(el('data').textContent);
const film = el('film'), list = el('list');
const categories = {trajectory:'Разрыв трека мяча', boundary:'Уточнение границ', new:'Новый интервал на проверке', FN:'Пропуск по разметке · FN', FP:'Лишний по разметке · FP',
  fixed:'Восстановленное совпадение', extra:'Новое расхождение', lost:'Новое несовпадение по видео',
  reclassified:'Перешёл в спорные', merge:'Склейка', contact:'Отложенный контакт'};
const verdicts = edges ? {real:'Видны обе', unsure:'Видна одна'} : missCauses ? {real:'Есть владение', false:'Ошибка разметки', unsure:'Спорно'}
  : {real:'Контроль есть', false:'Контроля нет', unsure:'Спорно'};
const statuses = outcomes || {TP:'Совпало в ' + (edges ? versions[1] : 'v7'), FN:'Нет совпадения'};
const extents = {ok:'Границы подтверждены', partial:'Границы частично верны',
  wrong:'Границы неверны', unsure:'Границы спорны'};
const causes = missCauses || {
  high_catch:'Приём верхового мяча вратарём', touchline_exit:'Выход мяча за боковую линию',
  touchline_return:'Продолжение игры у боковой линии', touchline_restart:'Возобновление игры с боковой',
  restart_reception:'Приём после ввода', corner_setup:'Подготовка углового', shot_exit:'Удар за пределы площадки', shot_save:'Сейв вратаря', shot_block:'Удар после касания',
  shot_replay:'Повтор удара', shot_rebound:'Отскок после удара', kick_in:'Ввод с боковой',
  pass_through:'Сквозной пас', keeper_hold:'Фиксация после отскока', protected_ball:'Продолжение борьбы',
  second_shot:'Удар после борьбы', ghost_touch:'Ложное касание', contested_return:'Мяч остался у команды',
  early_tackle:'Отбор до смены трека',
  image_pass:'Ввод с боковой по движению мяча в кадре', hidden_receiver:'Ввод и приём после разрыва трека',
  pan_flight:'Навес при повороте камеры', pan_receiver:'Приём после навеса и поворота камеры',
  first_kick:'Начало по движению мяча', setup_only:'Подготовка исключена из владений', kickoff:'Первый пас с центра',
  restart_receiver:'Ввод с приёмом в автопаузе', dead_ball_pass:'Розыгрыш внутри автопаузы',
  restart_pass:'Ввод до приёма мяча', restart_shot:'Удар с боковой', diagonal:'Передача на другую сторону площадки',
  kick_reception:'Ввод и приём без потери', goal_restart:'Ввод от ворот',
  last_shot:'Полёт мяча до блока или сейва', touchline:'Полёт мяча до боковой',
  take:'Отбор при смене игрока в треке', shirt:'Уточнение команды по форме и движению',
  incoming_pass:'Передача перед приёмом', keeper_release:'Ввод от вратаря', isolated_touch:'Касание без отбора', flank_run:'Продолжение по флангу',
  active_run:'Ведение во время автопаузы', team_evidence:'Уточнение команды по игровым действиям', shot_flight:'Полёт мяча к воротам',
  entry:'Ввод с последующим обыгрышем', escape:'Рывок из борьбы к воротам',
  cover:'Продолжение после перекрытия', shield:'Удержание мяча под давлением',
  trajectory:'Проверено продолжение владения. Точные координаты внутри разрыва неизвестны.',
  challenge:'Продолжение после борьбы', flight:'Связь через разрыв трека', reassigned:'Уточнение команды',
  switch:'Смена контроля', breakaway:'Рывок к воротам',
  live:'Игра в автопаузе', restart:'Проверка момента ввода', inbound:'Мяч от линии или ворот',
  regain:'Контроль после возможного отбора', save:'Фиксация мяча вратарём', fragment:'Часть владения', boundary:'Сдвиг границ', wrong_side:'Ошибка команды',
  duel:'Борьба', dead_ball:'Остановка игры', unlabelled:'Нет в разметке', missing:'Пропуск системы',
  unsure:'Причина неясна', short_contact:'Короткий контакт', keeper_conflict:'Спорная команда вратаря'};
if (source) { el('source').href = source; el('source').hidden = false; }
const filters = [...document.querySelectorAll('select')];
for (const select of filters) {
  select.add(new Option('Все', ''));
  for (const key of new Set(rows.map(r => r[select.id]))) {
    const name = {match:matches[key]?.name, category:categories[key], verdict:verdicts[key], status:statuses[key], cause:causes[key]}[select.id];
    select.add(new Option(name || key, key));
  }
  select.onchange = filterRows;
}
function stamp(seconds) {
  const n = Math.round(seconds * 100);
  const pad = x => String(x).padStart(2, '0');
  return pad(Math.floor(n / 6000)) + ':' + pad(Math.floor(n / 100) % 60) + ',' + pad(n % 100);
}
let current;
function seek(offset, play, time = current.focus_start ?? current.start) {
  const start = () => {
    film.currentTime = Math.max(0, +time - offset);
    if (play) film.play().catch(() => {});
  };
  film.onloadedmetadata = null;
  if (film.readyState) start();
  else film.onloadedmetadata = start;
}
function interval(field, label, start, end, extra = '', append = false) {
  const at = time => {
    if (time == null || time === '') return 'скрыто';
    const jump = document.createElement('button');
    jump.textContent = stamp(time);
    jump.title = 'Перейти к моменту ' + jump.textContent;
    jump.onclick = () => { film.pause(); seek(0, false, time); };
    return jump;
  };
  if (append) el(field).append(document.createElement('br'));
  else el(field).replaceChildren();
  el(field).append(label + ' · ', at(start), ' – ', at(end), extra);
}
function show(row, button, play) {
  current = row;
  if (el('flightTools')) {
    el('flightTools').hidden = !row.flight?.length;
    drawFlight();
  }
  const match = matches[row.match];
  list.querySelector('[aria-current]')?.removeAttribute('aria-current');
  button.setAttribute('aria-current', 'true');
  if (film.getAttribute('src') !== match.video) {
    el('error').hidden = true;
    film.src = match.video;
    film.load();
  }
  el('id').textContent = missCauses ? match.name + ' · Разметка №' + row.reference :
    [match.name, categories[row.category], row.case_id].join(' · ');
  el('title').textContent = row.team + ' · ' + stamp(row.start) + ' – ' + stamp(row.end);
  el('decision').textContent = verdicts[row.verdict];
  el('decision').dataset.verdict = row.verdict;
  el('extent').textContent = missCauses ? statuses[row.status] : extents[row.extent] || 'Нет оценки границ';
  el('note').textContent = row.note;
  el('evidence').textContent = row.evidence_start ?
    'На участке ' + stamp(row.evidence_start) + ' – ' + stamp(row.evidence_end) +
    ' в ' + row.crowded + ' из ' + row.observations + ' кадров рядом был соперник. ' +
    'Кадров с явным преимуществом по расстоянию — ' + row.clear + '.' +
    (+row.colour ? ' Цвет формы расходится с меткой команды в ' + row.colour + ' кадрах.' : '') : '';
  el('previous').textContent = row.previous ? 'Раньше · ' + row.previous : '';
  el('reference').textContent = row.reference ? 'Первая разметка · ' + row.reference : '';
  el('causeText').textContent = causes[row.cause || row.method] || row.cause || '';
  if (row.methods) el('causeText').textContent = row.methods.split(' ').map(m=>causes[m]||m).join(' · ');
  if (edges) {
    interval('title', row.team + ' · По видео', row.live_start, row.live_end);
    interval('evidence', 'Первая разметка', row.ref_start, row.ref_end);
    for (const [i, v] of versions.entries()) {
      const field = i === 0 ? 'previous' : 'reference';
      if (row[v+'_id']) {
        interval(field, v, row[v+'_start'], row[v+'_end'],
          ' · IoU ' + Number(row[v+'_iou']).toFixed(3).replace('.', ',') + ' · ' + row[v+'_id']);
      } else {
        el(field).textContent = v + ' · ' + (+row.complete ? 'Нет совпадения' : 'Нет оценки');
      }
    }
  } else if (versions) {
    const [before, after] = versions;
    if (after === 'v11' && row.live_start && row.live_end) {
      interval('evidence', 'По видео', row.live_start, row.live_end);
    }
    const label = row.category === 'lost' ? 'Первая разметка' :
      after + (row.after === 'contact' ? ' · Отложенный контакт' : '');
    interval('title', row.team + ' · ' + label, row.start, row.end);
    if (row.originals?.length) {
      row.originals.forEach((source, i) => {
        const split = row.split_from ? ' · До разделения ' + row.split_from : '';
        interval('previous', before + split + ' · ' + source.team, source.start, source.end, '', i > 0);
      });
    } else if (row.before_start && row.before_end && !row.old_ids?.includes(' ') && row.method !== 'reassigned') {
      interval('previous', before, row.before_start, row.before_end);
    } else {
      el('previous').textContent = before + ' · ' + (row.previous || 'Нет исходного интервала');
    }
  } else if (outcomes) {
    el('fragment').href = match.video + '#t=' + Number(row.focus_start);
    interval('title', row.team + ' · Разметка №' + row.reference, row.ref_start, row.ref_end);
    if (row.live_start !== '' || row.live_end !== '') {
      interval('previous', 'По видео', row.live_start, row.live_end);
    } else {
      el('previous').textContent = 'Границы по видео не определены';
    }
    if (row.v11_id) {
      interval('reference', 'v11 · ' + row.v11_id, row.v11_start, row.v11_end,
        ' · IoU ' + Number(row.v11_iou).toFixed(3).replace('.', ',') + ' · ' +
        (row.original_status === 'FP' ? 'Ранее без пары' : 'Ранее на проверке'));
    } else {
      el('reference').textContent = 'v11 в исходном окне · ' + (row.v11 ? row.v11.split(' ').map(part =>
        (part[0] === 'h' ? 'Хозяева ' : 'Гости ') + part.slice(1) + ' с').join(' · ') : 'Нет интервалов');
    }
    if (+row.sensitive) el('reference').append(' · Сдвиг границ на 0,1 с может изменить зачёт');
    el('evidence').textContent = 'В исходном окне · Наблюдений мяча ' + row.direct +
      ' · Наибольший разрыв ' + row.max_gap + ' с · Автопауза ' + Math.round(100 * row.stop) + '%';
  } else if (missCauses) {
    el('fragment').href = match.video + '#t=' + Number(row.ref_start);
    el('previous').textContent = 'v6 · ' + (row.v6 ? row.v6.split(' ').map(part =>
      (part[0] === 'h' ? 'Хозяева ' : 'Гости ') + part.slice(1) + ' с').join(' · ') : 'Нет пересечений');
    el('reference').textContent = row.predicted ? 'v7 · ' + stamp(row.pred_start) + ' – ' + stamp(row.pred_end) +
      ' · ' + row.predicted + (row.change_note ? ' · ' + (extents[row.extent] || '') + '. ' + row.change_note : '') : '';
    el('evidence').textContent = 'Прямых наблюдений мяча — ' + row.direct +
      ' · Наибольший разрыв — ' + row.max_gap + ' с · Автопауза — ' + Math.round(100 * row.stop) + '%';
  }
  seek(3, play);
}
function filterRows() {
  film.pause();
  film.onloadedmetadata = null;
  current = null;
  list.replaceChildren();
  list.scrollTop = 0;
  const visible = rows.filter(r => filters.every(s => !s.value || r[s.id] === s.value));
  el('count').textContent = visible.length ? 'Показано ' + visible.length + ' из ' + rows.length + ' проверок'
    : 'Совпадений нет. Измените фильтры.';
  el('player').hidden = !visible.length;
  visible.forEach((row, i) => {
    const button = document.createElement('button');
    const team = document.createElement('span'), info = document.createElement('small');
    const verdict = document.createElement('span');
    team.textContent = row.team;
    info.textContent = matches[row.match].name + ' · ' + (missCauses ? causes[row.cause] + ' · ' + statuses[row.status] : categories[row.category]);
    team.append(info);
    verdict.dataset.verdict = row.verdict;
    verdict.textContent = verdicts[row.verdict];
    button.append(stamp(row.focus_start ?? row.start), team, verdict);
    button.onclick = () => show(row, button, true);
    list.append(button);
    if (!i) show(row, button, false);
  });
}
film.ontimeupdate = () => {
  if (!current) return;
  const t = film.currentTime, inside = current.start !== '' && current.end !== '' && t >= +current.start && t < +current.end;
  el('phase').classList.toggle('active', inside);
  el('phase').textContent = stamp(t) + (inside ? ' · В интервале' : '');
};
film.onerror = () => { el('error').hidden = false; };
el('restart').onclick = () => seek(3, true);
el('exact').onclick = () => seek(0, true);
el('slow').onclick = () => {
  film.defaultPlaybackRate = film.playbackRate = film.playbackRate === 1 ? 0.5 : 1;
  el('slow').textContent = film.playbackRate === 1 ? 'Скорость 0,5×' : 'Скорость 1×';
};
if (missCauses) {
  for (const row of rows) {
    row.start = (edges ? row.live_start : row.ref_start) ?? '';
    row.end = (edges ? row.live_end : row.ref_end) ?? '';
  }
}
filterRows();
</script>
</html>
"""
