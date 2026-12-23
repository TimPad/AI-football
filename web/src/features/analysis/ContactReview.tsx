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
type Version = 'v20' | 'v21';
const isNew = (e: Episode) => ['outage', 'before_return', 'late'].includes(e.kind);
const origin = (e: Episode) => (isNew(e) ? 'V21' : e.kind === 'previous' ? 'V19' : 'V20');
const priority = (e: Episode) => (isNew(e) ? 0 : e.kind === 'previous' ? 2 : 1);
const verdicts = { correct: 'Верно', wrong: 'Ошибка', unsure: 'Неясно' } as const;
const reasons = {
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
  const move = (step: number | 'before') => {
    const v = ref.current;
    if (!v || !v.readyState) return;
    v.pause();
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
        controls
        playsInline
        loop
        ref={ref}
        src={url}
        aria-label="Пересечение игроков"
        onLoadedMetadata={() => {
          if (ref.current) {
            ref.current.playbackRate = 0.5;
            move(0);
          }
        }}
        onError={() => setFailed(true)}
      />
      {failed && <p role="alert">Видео недоступно. Обновите страницу.</p>}
      <div className="row wrap">
        <button type="button" onClick={() => move('before')}>
          {isNew(e) ? 'До перескока' : 'До контакта'}
        </button>
        <button type="button" onClick={() => move(-1)}>
          −1 кадр
        </button>
        <button type="button" onClick={() => move(0)}>
          {isNew(e) ? 'К подсказке' : 'К пересечению'}
        </button>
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
        <span>Жёлтая · {e.source}</span>
        <span>Голубая · {e.candidate}</span>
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
        if (r && !Array.isArray(r.episodes)) throw new Error('Не удалось получить список перескоков.');
        if (!r && version === 'v21') {
          setHasV21(false);
          setVersion('v20');
          return;
        }
        setReport(r);
        setTeam((current) => current ?? (version === 'v21' ? r?.episodes.find(isNew)?.team : undefined));
      })
      .catch((e) => {
        if (active) setError(e);
      });
    return () => {
      active = false;
    };
  }, [url, retry, run.revision, version, setHasV21, setVersion]);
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
  const added = (episode: Episode) => (version === 'v21' ? isNew(episode) : episode.kind !== 'previous');
  const pool = episodes.filter((a) => a.team === team);
  const items = pool.filter((a) => !onlyNew || isNew(a)).sort((a, b) => priority(a) - priority(b) || a.at - b.at);
  const e = items.find((a) => a.key === selected) ?? items[0];
  const index = items.indexOf(e);
  const decisions = report?.decisions ?? {};
  const done = episodes.filter((a) => decisions[a.key]).length;
  const countNew = episodes.filter(added).length;
  const save = async (verdict: Vote['verdict']) => {
    if (!e || !report || busy) return;
    const body: Vote = { revision: report.revision, fingerprint: report.fingerprint, verdict };
    setBusy(true);
    setError(undefined);
    try {
      setReport(await api<Report>(`${url}/${e.key}`, { method: 'PUT', body: JSON.stringify(body) }));
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  };
  return (
    <section ref={box} className="contact-review" aria-label={`Перескоки рамок ${title}`}>
      <button type="button" className="contact-heading" aria-expanded={open} onClick={() => setOpen(!open)}>
        <strong>Перескоки рамок · {title}</strong>
        {report && (
          <span>
            Проверено {done} из {episodes.length} · Добавлено в {title} — {countNew}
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
          {hasV21 && (
            <div className="row wrap contact-versions">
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
              {version === 'v21' && countNew > 0 && (
                <label>
                  <input
                    type="checkbox"
                    checked={onlyNew}
                    disabled={busy}
                    onChange={(ev) => {
                      setOnlyNew(ev.target.checked);
                      select(undefined);
                      if (ev.target.checked && !pool.some(isNew)) setTeam(episodes.find(isNew)?.team);
                    }}
                  />{' '}
                  Только новые V21 · {countNew}
                </label>
              )}
              <small>Оценки V20 скопированы при загрузке. Дальше версии сохраняются независимо.</small>
            </div>
          )}
          <div className="segmented" role="group" aria-label="Команда исходного игрока">
            {([run.side_map.A === 'home' ? 'A' : 'B', run.side_map.A === 'home' ? 'B' : 'A'] as Team[]).map((t) => {
              const pool = episodes.filter((a) => a.team === t && (!onlyNew || isNew(a)));
              const fresh = pool.filter(isNew).length;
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
                  {fresh > 0 && !onlyNew ? ` · V21 +${fresh}` : ''}
                </button>
              );
            })}
          </div>
          <small>
            {version === 'v21'
              ? 'Сначала показаны новые эпизоды, если они есть.'
              : `Алгоритм проверил ${plural(report.windows[team], ['эпизод', 'эпизода', 'эпизодов'])} команды.`}{' '}
            Оценки не меняют разметку.
          </small>
          {e ? (
            <div className="contact-stage">
              <Player key={e.key} episode={e} url={`/api/v1${url}/${e.key}/clip`} />
              <div className="contact-controls">
                <select
                  aria-label="Эпизод перескока"
                  value={e.key}
                  disabled={busy}
                  onChange={(ev) => select(ev.target.value)}
                >
                  {items.map((a, i) => (
                    <option key={a.key} value={a.key}>
                      {i + 1}. {clock(Math.floor(a.at))} · {a.source} → {a.candidate}{' '}
                      {a.kind !== 'previous' ? `· ${origin(a)}` : ''}{' '}
                      {decisions[a.key] ? `· ${verdicts[decisions[a.key]]}` : ''}
                    </option>
                  ))}
                </select>
                <strong>{reasons[e.kind]}</strong>
                <p>
                  {e.kind === 'before_return'
                    ? 'В зелёной рамке тот же игрок, который затем возвращается в жёлтую?'
                    : e.kind === 'outage'
                      ? 'В зелёной рамке тот же игрок, что был в жёлтой перед паузой?'
                      : `В ${e.support.length ? 'зелёной' : 'голубой'} рамке тот же игрок, что был в жёлтой до контакта?`}
                </p>
                <small>
                  Фрагменты в кабинете · {e.source_review} → {e.candidate_review}.{' '}
                  {e.support.length ? 'Оценивайте только выделенные кадры.' : 'Оценивайте переход после сближения.'}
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
              </div>
            </div>
          ) : (
            <p>{onlyNew ? 'Для этой команды нет новых подсказок V21.' : 'Для этой команды подсказок нет.'}</p>
          )}
        </div>
      )}
    </section>
  );
}
