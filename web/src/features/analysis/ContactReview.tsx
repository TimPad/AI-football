import { useEffect, useRef, useState } from 'react';
import { api } from '../../api/client';
import type { AnalysisRun } from '../../api/domain';
import type { components } from '../../api/types';
import { plural } from '../../components/plural';
import { ErrorBox } from '../../components/ui';
import { clock } from './candidates';
import './contact-review.css';

type Report = components['schemas']['ContactResults'];
type Episode = components['schemas']['ContactEpisode'];
type Vote = components['schemas']['ContactVote'];
type Team = Episode['team'];
type Version = 'v20' | 'v21' | 'v26';
const isNew = (e: Episode) => ['outage', 'before_return', 'late'].includes(e.kind);
const recovered = (e: Episode) => ['edge', 'pan', 'occlusion', 'bridge'].includes(e.kind);
const origin = (e: Episode) => {
  if (recovered(e)) return 'V26';
  if (e.kind === 'motion') return 'V25';
  return isNew(e) ? 'V21' : e.kind === 'previous' ? 'V19' : 'V20';
};
const priority = (e: Episode) => (isNew(e) ? 0 : e.kind === 'previous' ? 2 : 1);
const verdicts = { correct: 'Верно', wrong: 'Ошибка', unsure: 'Неясно' } as const;
const reasons = {
  motion: 'Продолжение трека после разрыва',
  edge: 'Игрок у края кадра',
  pan: 'Быстрое движение камеры',
  bridge: 'Вторая связь с тем же игроком',
  occlusion: 'Короткое перекрытие',
  outage: 'Перескок после паузы в детекциях',
  before_return: 'Временная потеря и возврат рамки',
  late: 'Обмен после долгого перекрытия',
  previous: 'Продолжение из V19',
  short: 'Короткий обмен перед обрывом',
  delayed: 'Позднее разделение игроков',
  temporary: 'Временный обмен рамками',
  gap: 'Возврат после потери трека',
};

function Player({ episode: e, url }: { episode: Episode; url: string }) {
  const ref = useRef<HTMLVideoElement>(null);
  const [failed, setFailed] = useState(false);
  const link = e.resume != null;
  const [playing, setPlaying] = useState(false);
  const [position, setPosition] = useState(0);
  const [duration, setDuration] = useState(0);
  const toggle = () => {
    const v = ref.current;
    if (!v) return;
    if (v.paused) void v.play().catch(() => {});
    else v.pause();
  };
  const move = (step: number | 'before' | 'after') => {
    const v = ref.current;
    if (!v || !v.readyState) return;
    v.pause();
    if (step === 'after') {
      v.currentTime = e.resume ?? e.focus;
      return;
    }
    v.currentTime =
      step === 'before'
        ? Math.max(0, e.focus - (isNew(e) ? 2.5 : 1.25))
        : step === 0
          ? e.focus
          : Math.max(0, Math.min(v.duration, v.currentTime + step / e.fps));
  };
  return (
    <div className="contact-movie">
      {/* The annotated source is silent. The labels below describe the two boxes. */}
      <video
        muted
        controls={!link}
        onPlay={link ? () => setPlaying(true) : undefined}
        onPause={link ? () => setPlaying(false) : undefined}
        onTimeUpdate={link ? (ev) => setPosition(ev.currentTarget.currentTime) : undefined}
        playsInline
        loop
        ref={ref}
        src={url}
        aria-label={link ? 'Склейка фрагментов' : 'Пересечение игроков'}
        onLoadedMetadata={() => {
          if (ref.current) {
            ref.current.playbackRate = 0.5;
            if (link) setDuration(ref.current.duration);
            move(0);
          }
        }}
        onError={() => setFailed(true)}
      />
      {link && (
        <div className="link-scrub">
          <button type="button" onClick={toggle} disabled={!duration}>
            {playing ? 'Пауза' : 'Смотреть'}
          </button>
          <input
            aria-label="Перемотка склейки"
            type="range"
            min={0}
            max={duration}
            value={position}
            step={1 / e.fps}
            onChange={(ev) => {
              const t = ev.currentTarget.valueAsNumber;
              if (ref.current) {
                ref.current.pause();
                ref.current.currentTime = t;
                setPosition(t);
              }
            }}
          />
          <span>×0,5</span>
        </div>
      )}
      {failed && <p role="alert">Видео недоступно. Обновите страницу.</p>}
      <div className="row wrap">
        {link ? (
          <>
            <button type="button" onClick={() => move(0)}>
              До разрыва
            </button>
            <button type="button" onClick={() => move('after')}>
              После разрыва
            </button>
          </>
        ) : (
          <button type="button" onClick={() => move('before')}>
            {isNew(e) ? 'До перескока' : 'До контакта'}
          </button>
        )}
        <button type="button" onClick={() => move(-1)}>
          −1 кадр
        </button>
        {!link && (
          <button type="button" onClick={() => move(0)}>
            {isNew(e) ? 'К подсказке' : 'К пересечению'}
          </button>
        )}
        <button type="button" onClick={() => move(1)}>
          +1 кадр
        </button>
        <button
          type="button"
          onClick={() => {
            const v = ref.current;
            if (v) {
              v.currentTime = 0;
              void v.play().catch(() => {});
            }
          }}
        >
          С начала
        </button>
      </div>
      <div className="contact-legend">
        <span>{link ? `До · фрагмент ${e.source_review}` : `Жёлтая · ${e.source}`}</span>
        <span>{link ? `После · фрагмент ${e.candidate_review}` : `Голубая · ${e.candidate}`}</span>
        {e.support.length > 0 && (
          <span>
            Зелёная · {plural(e.support.length, ['кадр', 'кадра', 'кадров'])} {origin(e)}
          </span>
        )}
      </div>
    </div>
  );
}

type Props = { run: AnalysisRun; initialOpen?: boolean; initialVersion?: Version };

export function ContactReview({ run, initialOpen = false, initialVersion = 'v21' }: Props) {
  const [version, setVersion] = useState(initialVersion);
  const [open, setOpen] = useState(initialOpen);
  const [hasV21, setHasV21] = useState(true);
  return (
    <Review
      key={`${run.id}-${version}`}
      run={run}
      version={version}
      open={open}
      setOpen={setOpen}
      initialOpen={initialOpen}
      setVersion={setVersion}
      hasV21={hasV21}
      setHasV21={setHasV21}
    />
  );
}

function Review({
  run,
  version,
  open,
  initialOpen,
  setOpen,
  setVersion,
  hasV21,
  setHasV21,
}: Props & {
  version: Version;
  open: boolean;
  setOpen: (value: boolean) => void;
  setVersion: (value: Version) => void;
  hasV21: boolean;
  setHasV21: (value: boolean) => void;
}) {
  const url = `/matches/${run.match_id}/analysis/runs/${run.id}/contacts-${version}`;
  const title = version.toUpperCase();
  const links = version === 'v26';
  const heading = links ? 'Склейки треков' : 'Перескоки рамок';
  const [report, setReport] = useState<Report | null>();
  const [chosenTeam, setTeam] = useState<Team>();
  const [onlyNew, setOnlyNew] = useState(false);
  const [selected, select] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [retry, reload] = useState(0);
  const box = useRef<HTMLElement>(null);
  const scrolled = useRef(false);
  useEffect(() => {
    let active = true;
    setError(undefined);
    api<Report | null>(url)
      .then((r) => {
        if (!active) return;
        if (r && !Array.isArray(r.episodes)) throw new Error('Не удалось получить список эпизодов.');
        if (!r && version === 'v21') {
          setHasV21(false);
          setVersion('v20');
          return;
        }
        setReport(r);
        if (r && links) {
          const pending = r.episodes.filter((a) => !r.decisions[a.key]);
          const next = pending.find(recovered) ?? pending[0] ?? r.episodes[0];
          setTeam((current) => current ?? next?.team);
          select((current) => current ?? next?.key);
        } else {
          setTeam((current) => current ?? (version === 'v21' ? r?.episodes.find(isNew)?.team : undefined));
        }
      })
      .catch((e) => {
        if (active) setError(e);
      });
    return () => {
      active = false;
    };
  }, [url, retry, run.revision, version, links, setHasV21, setVersion]);
  useEffect(() => {
    if (initialOpen && report && !scrolled.current) {
      scrolled.current = true;
      box.current?.scrollIntoView?.({ block: 'start' });
    }
  }, [initialOpen, report]);
  if (!report && !error)
    return initialOpen ? (
      <p role="status">{report === null ? `Для этой версии нет проверки ${title}.` : `Загружаем проверку ${title}…`}</p>
    ) : null;
  const episodes = report?.episodes ?? [];
  const team: Team = chosenTeam ?? (run.side_map.A === 'home' ? 'A' : 'B');
  const fresh = links ? recovered : isNew;
  const added = (episode: Episode) => (version === 'v20' ? episode.kind !== 'previous' : fresh(episode));
  const decisions = report?.decisions ?? {};
  const visible = episodes.filter((a) => !onlyNew || fresh(a));
  const order = (a: Episode) => (links ? Number(!recovered(a)) : priority(a));
  const items = visible.filter((a) => a.team === team).sort((a, b) => order(a) - order(b) || a.at - b.at);
  const e =
    items.find((a) => a.key === selected) ?? (links ? items.find((a) => !decisions[a.key]) : undefined) ?? items[0];
  const index = items.indexOf(e);
  const done = episodes.filter((a) => decisions[a.key]).length;
  const countNew = episodes.filter(added).length;
  const pending = [...items.slice(index + 1), ...items.slice(0, index), ...visible.filter((a) => a.team !== team)].find(
    (a) => !decisions[a.key],
  );
  const save = async (verdict: Vote['verdict']) => {
    if (!e || !report || busy) return;
    const body: Vote = { revision: report.revision, fingerprint: report.fingerprint, verdict };
    setBusy(true);
    setError(undefined);
    try {
      select(e.key);
      setReport(await api<Report>(`${url}/${e.key}`, { method: 'PUT', body: JSON.stringify(body) }));
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  };
  return (
    <section ref={box} className="contact-review" aria-label={`${heading} ${title}`}>
      <button type="button" className="contact-heading" aria-expanded={open} onClick={() => setOpen(!open)}>
        <strong>
          {heading} · {title}
        </strong>
        {report && (
          <span>
            Проверено {done} из {episodes.length} ·{' '}
            {links ? `Новых после V25 — ${countNew}` : `Добавлено в ${title} — ${countNew}`}
          </span>
        )}
        <span>{open ? 'Свернуть' : 'Проверить'}</span>
      </button>
      {Boolean(error) && (
        <div>
          <ErrorBox error={error} />
          <button type="button" onClick={() => reload((v) => v + 1)}>
            Обновить список
          </button>
        </div>
      )}
      {open && report && (
        <div className="contact-body">
          {(hasV21 || links) && (
            <div className="row wrap contact-versions">
              {!links && (
                <div className="segmented" role="group" aria-label="Версия проверки">
                  {(['v21', 'v20'] as const).map((v) => (
                    <button
                      type="button"
                      key={v}
                      disabled={busy}
                      className={v === version ? 'active' : ''}
                      aria-pressed={version === v}
                      onClick={() => setVersion(v)}
                    >
                      {v.toUpperCase()}
                    </button>
                  ))}
                </div>
              )}
              {(links || version === 'v21') && countNew > 0 && (
                <label>
                  <input
                    type="checkbox"
                    checked={onlyNew}
                    disabled={busy}
                    onChange={(ev) => {
                      setOnlyNew(ev.target.checked);
                      select(undefined);
                      if (ev.target.checked && !items.some(fresh)) setTeam(episodes.find(fresh)?.team);
                    }}
                  />{' '}
                  Только новые {title} · {countNew}
                </label>
              )}
              <small>
                {links
                  ? 'Оценка сохраняется отдельно. Треки останутся без изменений.'
                  : 'Оценки V20 скопированы при загрузке. Дальше версии сохраняются независимо.'}
              </small>
            </div>
          )}
          <div className="segmented" role="group" aria-label="Команда исходного игрока">
            {([run.side_map.A === 'home' ? 'A' : 'B', run.side_map.A === 'home' ? 'B' : 'A'] as Team[]).map((t) => {
              const pool = visible.filter((a) => a.team === t);
              const count = pool.filter(fresh).length;
              return (
                <button
                  key={t}
                  type="button"
                  disabled={busy}
                  className={team === t ? 'active' : ''}
                  aria-pressed={team === t}
                  onClick={() => {
                    setTeam(t);
                    select(undefined);
                  }}
                >
                  {run.context.teams[run.side_map[t]].name} · {pool.filter((a) => decisions[a.key]).length}/
                  {pool.length}
                  {count > 0 && !onlyNew ? ` · ${title} +${count}` : ''}
                </button>
              );
            })}
          </div>
          <small>
            {links
              ? `Алгоритм проверил ${plural(report.windows[team], ['пару', 'пары', 'пар'])} фрагментов этой команды.`
              : version === 'v21'
                ? 'Сначала показаны новые эпизоды, если они есть.'
                : `Алгоритм проверил ${plural(report.windows[team], ['эпизод', 'эпизода', 'эпизодов'])} команды.`}{' '}
            {!links && 'Оценки не меняют разметку.'}
          </small>
          {e ? (
            <div className="contact-stage">
              <Player key={e.key} episode={e} url={`/api/v1${url}/${e.key}/clip`} />
              <div className="contact-controls">
                <select
                  aria-label={links ? 'Склейка' : 'Эпизод перескока'}
                  value={e.key}
                  disabled={busy}
                  onChange={(ev) => select(ev.target.value)}
                >
                  {items.map((a, i) => (
                    <option key={a.key} value={a.key}>
                      {i + 1}. {clock(Math.floor(a.at))} · {links ? a.source_review : a.source} →{' '}
                      {links ? a.candidate_review : a.candidate} {a.kind !== 'previous' ? `· ${origin(a)}` : ''}{' '}
                      {decisions[a.key] ? `· ${verdicts[decisions[a.key]]}` : ''}
                    </option>
                  ))}
                </select>
                <strong>{reasons[e.kind]}</strong>
                <p>
                  {links
                    ? 'В жёлтой и голубой рамках один и тот же игрок?'
                    : e.kind === 'before_return'
                      ? 'В зелёной рамке тот же игрок, который затем возвращается в жёлтую?'
                      : e.kind === 'outage'
                        ? 'В зелёной рамке тот же игрок, что был в жёлтой перед паузой?'
                        : `В ${e.support.length ? 'зелёной' : 'голубой'} рамке тот же игрок, что был в жёлтой до контакта?`}
                </p>
                <small>
                  {links ? (
                    'Справа видны фрагменты до и после разрыва. Для точной границы используйте кнопки под видео.'
                  ) : (
                    <>
                      Фрагменты в кабинете · {e.source_review} → {e.candidate_review}.{' '}
                      {e.support.length ? 'Оценивайте только выделенные кадры.' : 'Оценивайте переход после сближения.'}
                    </>
                  )}
                </small>
                <div className="contact-votes" role="group" aria-label="Оценка подсказки">
                  {(Object.keys(verdicts) as (keyof typeof verdicts)[]).map((v) => (
                    <button
                      type="button"
                      key={v}
                      disabled={busy}
                      aria-pressed={decisions[e.key] === v}
                      onClick={() => void save(v)}
                    >
                      {verdicts[v]}
                    </button>
                  ))}
                </div>
                <div className="row wrap">
                  <span role="status">
                    {busy
                      ? 'Сохраняем…'
                      : decisions[e.key]
                        ? `Сохранено · ${verdicts[decisions[e.key]]}`
                        : 'Без оценки'}
                  </span>
                  {decisions[e.key] && (
                    <button type="button" disabled={busy} onClick={() => void save(null)}>
                      Снять оценку
                    </button>
                  )}
                </div>
                <div className="row wrap">
                  <button type="button" disabled={busy || index === 0} onClick={() => select(items[index - 1].key)}>
                    Назад
                  </button>
                  <span>
                    {index + 1} из {items.length}
                  </span>
                  <button
                    type="button"
                    disabled={busy || index + 1 === items.length}
                    onClick={() => select(items[index + 1].key)}
                  >
                    Далее
                  </button>
                </div>
                {links && pending && (
                  <button
                    disabled={busy}
                    type="button"
                    onClick={() => {
                      setTeam(pending.team);
                      select(pending.key);
                    }}
                  >
                    К следующей без оценки
                    {pending.team !== team ? ` · ${run.context.teams[run.side_map[pending.team]].name}` : ''}
                  </button>
                )}
                {links && done === episodes.length && <strong>Обе команды проверены</strong>}
              </div>
            </div>
          ) : (
            <p>
              {onlyNew
                ? `Для этой команды нет новых подсказок ${title}.`
                : links
                  ? 'Для этой команды нет склеек на проверку.'
                  : 'Для этой команды подсказок нет.'}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
