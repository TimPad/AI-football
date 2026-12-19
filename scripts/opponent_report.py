"""Build a self-contained, private report from opponent_stats JSON. Standard library only."""

import argparse
import json
import math
import re
from collections import defaultdict
from html import escape
from pathlib import Path
from uuid import UUID

PERIODS = {'all': 'Весь матч', '1': '1-й тайм', '2': '2-й тайм'}
METRICS = {
    'goals': 'Голы',
    'assists': 'Ассисты',
    'shot': 'Удары',
    'on_target': 'В створ',
    'pass': 'Пасы',
    'completed': 'Точные пасы',
    'carry': 'Ведения',
    'turnover': 'Потери',
    'interception': 'Перехваты',
    'tackle': 'Отборы',
    'shot_block': 'Блоки',
    'save': 'Сейвы',
    'recovery': 'Возвраты мяча',
    'pickup': 'Подборы',
    'duel': 'Единоборства',
    'won': 'Выиграно',
    'chances': 'Пасы под удар',
    'counter_shots': 'Потери с ответным ударом',
}
PAIRS = {'shot': 'on_target', 'pass': 'completed', 'duel': 'won'}
HEADERS = {'recovery': 'Возвраты', 'completed': 'точные', 'on_target': 'в створ', 'won': 'выиграно'}
PARTS = {
    'goal': 'Гол',
    'assist': 'Ассист',
    'shot_on_target': 'Удар в створ',
    'pass': 'Передачи',
    'interception': 'Перехват',
    'tackle': 'Отбор',
    'shot_block': 'Блок удара',
    'save': 'Сейв',
    'goal_conceded': 'Пропущенный гол',
    'team_goal': 'Гол команды на площадке',
    'team_conceded': 'Гол соперника на площадке',
    'own_goal': 'Автогол',
    'yellow': 'Жёлтая карточка',
    'red': 'Удаление',
    'loss_own': 'Потеря в своей трети',
    'loss_middle': 'Потеря в центре',
    'loss_attack': 'Потеря в атаке',
    'loss_shot': 'Потеря с ответным ударом',
    'chance_close': 'Пас под удар вблизи ворот',
    'chance_medium': 'Пас под удар со средней дистанции',
    'chance_other': 'Другой пас под удар',
    'defence_own': 'Защита в своей трети',
    'defence_attack': 'Защита в атаке',
}


def _decimal(value):
    return f'{value:.2f}'.removesuffix('0').replace('.', ',')


def _ratings(view, side):
    rating = view['rating']
    goals = rating['missing']['goals_by_side'][side]
    total = goals['total']
    known = total - goals['without_author']
    minimum = math.ceil(total * rating['policy']['goal_authors_min'])
    if known < minimum:
        return {}, f'Оценок пока нет. Известны авторы {known} из {total} голов команды. Нужно минимум {minimum}.'
    if side not in rating['ready_sides']:
        return {}, 'Для оценки команды пока недостаточно данных об игроках.'
    return {i['player_id']: i for i in rating['items'] if i['side'] == side}, (
        f'Для {known} из {total} голов найден предполагаемый автор. Оценки предварительные, роль вратаря и время на площадке могут быть неизвестны.'
    )


def _events(view, side):
    """Keep the contact time and label, never export raw rows, track IDs or evidence."""
    events = defaultdict(list)
    for r in view.get('rows', []):
        if r['side'] != side or r.get('skip') or not r.get('player_id') or r['kind'] not in METRICS:
            continue
        label = METRICS[r['kind']]
        if r['kind'] == 'pass':
            label = 'Точная передача' if r['success'] else 'Неточная передача'
        if r['kind'] == 'shot':
            label = 'Удар в створ' if r.get('on_target') else 'Удар'
        events[r['player_id']].append((r['start_ms'], str(r['period']), label))
    for h in view.get('finishes', []):
        if h['side'] != side:
            continue
        if h.get('player_id'):
            events[h['player_id']].append((h['at_ms'], str(h['period']), 'Гол'))
        if h.get('assist_player_id') and h.get('assist_ms') is not None:
            events[h['assist_player_id']].append((h['assist_ms'], str(h['period']), 'Голевая передача'))
    return events


def _details(counts, item, policy, events, period):
    stats = ''.join(
        f'<div><dt>{label}</dt><dd>{counts[key]}</dd></div>' for key, label in METRICS.items() if key in counts
    )
    parts = ''
    if item:
        parts = f'<h3>Предварительная оценка · {_decimal(item["rating"])}</h3><ul><li>База <b>{_decimal(policy["base"])}</b></li>'
        for part in item['parts']:
            label = PARTS.get(part['key'], 'Поправка модели')
            points = f'{part["points"]:+.2f}'.replace('.', ',').replace('-', '−')
            parts += f'<li>{label} × {int(part["count"])} <b>{points}</b></li>'
        parts += '</ul>'
    timeline = ''
    for ms, half, label in sorted(events):
        if period == 'all' or half == period:
            mins, secs = divmod(ms // 1000, 60)
            timeline += f'<li>{label}<b>{mins:02d}:{secs:02d}</b></li>'
    if timeline:
        timeline = f'<h3>Эпизоды · время на записи</h3><ol>{timeline}</ol>'
    return f'<dl>{stats}</dl>{parts}{timeline}'


def _period(doc, aliases, events, ratings, message, index, period):
    view = doc['view']
    stats = view['players'] if period == 'all' else view['period_players'].get(period, {})
    if period != 'all':
        ratings = {}
        message = 'Показаны действия за выбранный тайм. Оценка доступна только за весь матч.'
    players = {}
    for pid in aliases:
        counts = {k: v for k, v in stats.get(pid, {}).items() if k in METRICS and type(v) is int and v >= 0}
        if any(counts.values()):
            players[pid] = counts
    title = f'{escape(doc["match"])} · {PERIODS[period]}'
    intro = f'<h2>{title}</h2><p>{message}</p>'
    if not players:
        return intro + '<p class="empty">В этом периоде нет действий с установленным ID.</p>'
    # Keep correction details in the breakdown and pair attempts with outcomes.
    cols = {k: HEADERS.get(k, v) for k, v in METRICS.items() if any(k in c for c in players.values())}
    pairs = {k: v for k, v in PAIRS.items() if k in cols and v in cols}
    for key, outcome in pairs.items():
        cols[key] += ' / ' + cols.pop(outcome)
    if 'pass' in cols:
        cols.pop('chances', None)
    if 'turnover' in cols:
        cols.pop('counter_shots', None)
    if ratings.keys() & players.keys():
        cols = {'rating': 'Оценка', **cols}
    heading = ''.join(f'<th scope="col">{label.replace(" / ", "<br>/ ")}</th>' for label in cols.values())
    rows, dialogs = [], []

    def order(pid):
        return (
            -ratings.get(pid, {}).get('rating', 0),
            -players[pid].get('goals', 0),
            -players[pid].get('pass', 0),
            aliases[pid],
        )

    for n, pid in enumerate(sorted(players, key=order)):
        label = aliases[pid]
        counts = players[pid]
        item = ratings.get(pid)
        key = f'detail-{index}-{period}-{n}'
        cells = []
        for metric, name in cols.items():
            value = counts.get(metric, '—')
            if metric == 'rating' and item:
                value = f'<strong>{_decimal(item["rating"])}</strong>'
            if metric in pairs and metric in counts:
                value = f'{value} / {counts.get(pairs[metric], "—")}'
            cells.append(f'<td data-label="{name}"{" data-empty" if value == "—" else ""}>{value}</td>')
        rows.append(
            f'<tr><th scope="row"><button aria-haspopup="dialog" aria-controls="{key}">{label}</button></th>{"".join(cells)}</tr>'
        )
        details = _details(counts, item, view['rating']['policy'], events[pid], period)
        dialogs.append(f'''<dialog id="{key}" aria-labelledby="{key}-heading">
        <form method="dialog"><button autofocus>Закрыть</button></form>
        <h2 id="{key}-heading">{label}</h2><p>{title}</p>{details}</dialog>''')
    return f"""{intro}
    <p class="hint">Игроков с действиями — {len(players)}. Нажмите на ID, чтобы увидеть эпизоды. Прочерк означает, что данных нет.</p>
    <div class="scroll" tabindex="0" role="region" aria-label="Показатели игроков">
      <table><caption>Действия игроков · {escape(doc['team'])}</caption>
      <thead><tr><th scope="col">Игрок</th>{heading}</tr></thead>
      <tbody>{''.join(rows)}</tbody></table>
    </div>{''.join(dialogs)}"""


def _match(doc, index):
    side, view = doc['side'], doc['view']
    if side not in ('home', 'away'):
        raise ValueError('Неизвестная сторона матча')
    aliases = {}
    for alias in doc['evidence']['aliases']:
        if alias['side'] != side:
            continue
        pid = alias['player_id']
        label = alias['display_name']
        if pid in aliases or not re.fullmatch(r'Игрок ID-[A-Za-z0-9-]+', label):
            raise ValueError('Ожидается уникальная привязка к псевдониму вида «Игрок ID-7F9C»')
        number = alias.get('shirt_number')
        if number is not None and not re.fullmatch('[0-9]{1,3}', str(number)):
            raise ValueError('Неверный номер игрока')
        aliases[pid] = label + (f'<small>Кандидат №{number}</small>' if number is not None else '')
    for row in doc['evidence'].get('roster_candidates', []):
        # Even a match-sheet hint does not authorize exporting a participant's name.
        pid = str(UUID(row['player_id']))
        number = row['shirt_number']
        if pid in aliases or not re.fullmatch('[0-9]{1,2}', number):
            raise ValueError('Конфликт данных состава')
        aliases[pid] = f'Игрок ID-{pid[:6].upper()}<small>Кандидат №{number} · заявка</small>'
    ratings, message = _ratings(view, side)
    events = _events(view, side)
    pages = []
    for period in PERIODS:
        content = _period(doc, aliases, events, ratings, message, index, period)
        pages.append(f'<section data-game="{index}" data-period="{period}">{content}</section>')
    return ''.join(pages)


def _controls(name, label, options):
    buttons = ''.join(
        f'<button value="{key}" aria-pressed="{str(i == 0).lower()}">{escape(v)}</button>'
        for i, (key, v) in enumerate(options)
    )
    return f'<fieldset id="{name}"><legend>{label}</legend>{buttons}</fieldset>'


def render_report(matches):
    """Render only requested team pseudonyms with at least one observed action."""
    if not matches:
        raise ValueError('Нет матчей')
    games = _controls('game', 'Команда', enumerate(d['team'] for d in matches))
    periods = _controls('period', 'Период', PERIODS.items())
    content = ''.join(_match(doc, index) for index, doc in enumerate(matches))
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Игроки соперников · Разбор по видео</title><style>{STYLE}</style></head>
<body><main>
<header><b>Видео · предварительные данные</b><h1>Игроки соперников</h1>
<p>Один ID может объединять разных игроков, а у одного игрока может быть несколько ID.
№ обозначает предполагаемый номер на форме и не подтверждает имя. Цифры на одежде могут быть частью рисунка.</p></header>
<div class="controls">{games}{periods}</div>
<p class="sr" role="status"></p>{content}
</main><script>{SCRIPT}</script></body></html>"""


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f2f5f4;color:#142d2c;font:1rem/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:83rem;margin:auto;padding:clamp(.8rem,3vw,2.4rem)}
header b{font-size:.8rem;letter-spacing:.07em;color:#026c58;text-transform:uppercase}
h1,h2,h3,p{margin:0}h1{font-size:clamp(1.7rem,5vw,2.6rem);letter-spacing:-.04em;margin:.2rem 0}
h2{font-size:1.2rem}h3{margin-top:1.5rem;font-size:1rem}p{color:#455c5b;font-size:.94rem}
header p{max-width:90ch}
.controls{display:flex;flex-wrap:wrap;justify-content:space-between;margin:1rem 0;gap:.65rem}
fieldset{border:0;display:flex;flex-wrap:wrap;gap:.25rem;padding:0;margin:0;min-width:0}
legend{font-size:.83rem;color:#455c5b;padding:0 0 .4rem}
button{font:inherit;font-weight:600;cursor:pointer;border:none;background:#dfe9e6;color:#124844;
 border-radius:.6rem;min-height:2.7rem;padding:.52rem .9rem;font-size:.9rem}
button:hover{background:#c9e6de}button[aria-pressed=true],strong{background:#086853;color:white}
:focus-visible{outline:3px solid #1268c9;outline-offset:2px}
section,dialog{background:white;border:1px solid #dfe7e5;border-radius:1rem;padding:clamp(.8rem,2vw,1.4rem)}
section>p{margin-top:.35rem}.hint{font-size:.84rem;margin-block:.6rem 1rem}.empty{padding:2rem;text-align:center}
.scroll{overflow:auto;max-height:68vh;container-type:inline-size}
table{width:100%;border-spacing:0;font-size:.94rem}td,th{border-bottom:1px solid #e1eae8;text-align:center;
 padding:.55rem .45rem;white-space:nowrap}thead{position:sticky;top:0;z-index:2}
thead th{background:#ebf3f1;color:#345a55;font-size:.82rem}th:first-child{position:sticky;left:0;text-align:left}
tbody th{background:#fff;z-index:1;padding:.25rem}tbody tr:hover :is(th,td){background:#f5faf8}
th button{background:transparent;padding:.32rem .55rem;text-align:left;color:#046453}
small{display:block;color:#526666;font-weight:500}strong{padding:.25rem .55rem;border-radius:.45rem}
dialog{max-width:min(94vw,31rem);max-height:88vh;width:100%;color:inherit}dialog::backdrop{background:#10282688}
dialog form{float:right;margin-left:.5rem}dialog p{margin-block:.45rem 1.2rem}ul,ol{padding:0;list-style:none}
li,dl div{display:flex;justify-content:space-between;padding:.4rem 0;border-bottom:1px solid #e4edeb}
dd{margin:0;font-weight:700}
.sr,caption{position:absolute;overflow:hidden;width:1px;height:1px;clip-path:inset(50%);white-space:nowrap}
@container (width < 42rem){
 table,tbody{display:block}thead,td[data-empty]{display:none}tr{display:grid;grid-template-columns:repeat(auto-fit,minmax(6.3rem,1fr));
 gap:.2rem;margin-bottom:.6rem;border:1px solid #dfe7e5;border-radius:.6rem}
 tbody th:first-child{grid-column:1/-1;top:0;background:#ebf3f1}td{border:0;white-space:normal}
 td::before{content:attr(data-label);display:block;font-size:.77rem;color:#455c5b;margin-bottom:.3rem}
}
"""

SCRIPT = """
const sections = document.querySelectorAll('section');
const selected = { game: '0', period: 'all' };
function show() {
  for (const section of sections) {
    section.hidden = section.dataset.game !== selected.game || section.dataset.period !== selected.period;
    if (!section.hidden) document.querySelector('[role=status]').textContent = section.querySelector('h2').textContent;
  }
}
for (const group of document.querySelectorAll('fieldset')) {
  for (const button of group.querySelectorAll('button')) {
    button.addEventListener('click', () => {
      selected[group.id] = button.value;
      for (const other of group.querySelectorAll('button')) other.setAttribute('aria-pressed', other === button);
      show();
    });
  }
}
for (const button of document.querySelectorAll('button[aria-controls]')) {
  button.addEventListener('click', () => document.getElementById(button.getAttribute('aria-controls')).showModal());
}
show();
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('matches', type=Path, nargs='+')
    args = parser.parse_args(argv)
    html = render_report([json.loads(path.read_bytes()) for path in args.matches])
    args.out.write_text(html, encoding='utf-8')


if __name__ == '__main__':
    main()
