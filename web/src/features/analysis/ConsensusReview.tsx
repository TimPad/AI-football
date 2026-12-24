import { useEffect, useRef, useState } from 'react';
import { api } from '../../api/client';
import type { AnalysisRun } from '../../api/domain';
import type { components } from '../../api/types';
import { ErrorBox } from '../../components/ui';
import { clock } from './candidates';
import { TrackThumb } from './TrackThumb';
import { TrackVideo } from './TrackVideo';
import './consensus-review.css';

type Report = components['schemas']['ConsensusView'];
type Row = components['schemas']['ConsensusRow'];
type State = components['schemas']['ConsensusState'];
type Verdict = State['decisions'][string];
type Track = AnalysisRun['tracks'][number];
type Frame = components['schemas']['ReviewFrame'];
type Status = Verdict | 'pending' | 'all';
const verdicts = { correct: 'Верно', wrong: 'Ошибка', unsure: 'Неясно' } as const;
const categories = { different: 'Расхождения', free: 'Свободные', same: 'Совпадения' } as const;
const kinds: Row['kind'][] = ['different', 'free', 'same'];
const teams: Row['team'][] = ['A', 'B'];

function Evidence({ run, base, item }: { run: AnalysisRun; base: string; item: Row }) {
  const [id, setId] = useState(item.track_id);
  const [movie, setMovie] = useState(false);
  const choices = [item.track_id, ...item.examples];
  const tracks = choices.map((t) => run.tracks.find((track) => track.track_id === t));
  const track = tracks[choices.indexOf(id)];
  return (
    <div className="cr-evidence">
      <div className="cr-thumbs">
        {tracks.map(
          (t, i) =>
            t && (
              <button type="button" key={t.track_id} aria-pressed={t.track_id === id} onClick={() => setId(t.track_id)}>
                <TrackThumb run={run} track={t} />
                <span>
                  {i === 0 ? 'Проверяем' : 'Пример ' + i}
                  <small>Трек {t.track_id}</small>
                </span>
              </button>
            ),
        )}
      </div>
      {track ? (
        <>
          <div className="row wrap">
            <strong>
              {id === item.track_id ? 'Проверяемый трек' : 'Пример'} {id}
            </strong>
            <span>
              {clock(track.intervals[0][0])}–{clock(track.intervals[track.intervals.length - 1][1])}
            </span>
            <button type="button" onClick={() => setMovie(!movie)}>
              {movie ? 'К кадрам' : 'Видео с рамкой'}
            </button>
          </div>
          {movie ? <Playback key={id} base={base} track={track} /> : <Frames key={id} base={base} id={id} />}
        </>
      ) : (
        <p role="alert">Трек не найден в этой версии.</p>
      )}
    </div>
  );
}

function Playback({ base, track }: { base: string; track: Track }) {
  const video = useRef<HTMLVideoElement>(null);
  const visible = useRef<number | undefined>(undefined);
  const [failed, setFailed] = useState(false);
  const start = track.intervals[0][0];
  const end = track.intervals[track.intervals.length - 1][1];
  function seek() {
    if (video.current) video.current.currentTime = start;
  }
  return (
    <div>
      <TrackVideo
        src={'/api/v1' + base + '/source-video'}
        boxesUrl={base + '/track-boxes/' + track.track_id}
        trackId={track.track_id}
        intervals={track.intervals}
        videoRef={video}
        visibleFrame={visible}
        onReady={seek}
        onPosition={(at) => {
          if (at >= end) video.current?.pause();
        }}
        onError={() => setFailed(true)}
      />
      {failed ? (
        <p role="status">Видео недоступно. Вернитесь к кадрам.</p>
      ) : (
        <button type="button" onClick={seek}>
          К началу трека
        </button>
      )}
    </div>
  );
}

function Frames({ base, id }: { base: string; id: number }) {
  const [frames, setFrames] = useState<Frame[]>();
  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api<{ frames: Frame[] } | null>(base + '/track-glimpse/' + id, { signal: controller.signal })
        .then((data) => {
          if (!controller.signal.aborted) setFrames(data?.frames ?? []);
        })
        .catch(() => {
          if (!controller.signal.aborted) setFrames([]);
        });
    }, 120);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [base, id]);
  if (!frames?.length)
    return (
      <p className="cr-loading" role="status">
        {frames ? 'Кадры недоступны. Откройте видео.' : 'Загружаем кадры…'}
      </p>
    );
  return (
    <div className="cr-strip">
      {frames.map((f) => (
        <figure key={f.at_s}>
          <img src={f.image} alt={'Трек ' + id + ' · ' + clock(f.at_s)} />
          <figcaption>{clock(f.at_s)}</figcaption>
        </figure>
      ))}
    </div>
  );
}

export function ConsensusReview({
  run,
  initialOpen = false,
  dirty = false,
}: {
  run: AnalysisRun;
  initialOpen?: boolean;
  dirty?: boolean;
}) {
  const [report, setReport] = useState<Report | null>();
  const [error, setError] = useState<unknown>();
  const [reload, setReload] = useState(0);
  const [open, setOpen] = useState(initialOpen);
  const box = useRef<HTMLElement>(null);
  const scrolled = useRef(false);
  const base = '/matches/' + run.match_id + '/analysis/runs/' + run.id;
  const url = base + '/identity-v30';
  const requestUrl = reload ? url + '?refresh=' + reload : url;
  useEffect(() => {
    const controller = new AbortController();
    setError(undefined);
    setReport(undefined);
    api<Report | null>(requestUrl, { signal: controller.signal }).then(
      (data) => {
        if (!controller.signal.aborted) setReport(data?.rows?.length ? data : null);
      },
      (e) => {
        if (!controller.signal.aborted) setError(e);
      },
    );
    return () => controller.abort();
  }, [requestUrl]);
  useEffect(() => {
    if (initialOpen && report && !scrolled.current) {
      scrolled.current = true;
      box.current?.scrollIntoView?.({ block: 'start' });
    }
  }, [report, initialOpen]);
  if (!report && !error && !initialOpen) return null;
  const retry = () => setReload((n) => n + 1);
  return (
    <section className="surface cr-review" aria-label="Распределение игроков V30" ref={box}>
      <button className="cr-heading" type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
        <strong>Распределение игроков · V30</strong>
        <span>
          {report && 'Проверено ' + Object.keys(report.decisions).length + ' из ' + report.rows.length + ' · '}
          {open ? 'Свернуть' : 'Проверить'}
        </span>
      </button>
      {open &&
        (error ? (
          <>
            <ErrorBox error={error} />
            <button type="button" onClick={retry}>
              Обновить
            </button>
          </>
        ) : report ? (
          <Queue run={run} report={report} base={base} url={url} dirty={dirty} retry={retry} onChange={setReport} />
        ) : (
          <p role="status">{report === null ? 'Для этой версии нет предложений V30.' : 'Открываем предложения V30…'}</p>
        ))}
    </section>
  );
}

function Queue({
  run,
  report,
  base,
  url,
  dirty,
  retry,
  onChange,
}: {
  run: AnalysisRun;
  report: Report;
  base: string;
  url: string;
  dirty: boolean;
  retry: () => void;
  onChange: (r: Report) => void;
}) {
  const { rows, decisions } = report;
  const pending = (r: Row) => !decisions[r.track_id];
  const majority = (r: Row) => 2 * r.votes > r.tested;
  const first =
    rows.find((r) => pending(r) && r.kind === 'different' && majority(r)) ??
    rows.find((r) => pending(r) && r.kind === 'different') ??
    rows.find((r) => pending(r) && r.kind === 'free') ??
    rows.find(pending) ??
    rows[0];
  const [team, setTeam] = useState(first.team);
  const [kind, setKind] = useState<Row['kind']>(
    () => kinds.find((k) => rows.some((r) => r.team === team && r.kind === k && pending(r))) ?? first.kind,
  );
  const [status, setStatus] = useState<Status>(rows.some(pending) ? 'pending' : 'all');
  const [profile, setProfile] = useState('');
  const [strongOnly, setStrongOnly] = useState(false);
  const [focus, setFocus] = useState<number>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [last, setLast] = useState<Row>();
  const group = rows.filter((r) => r.team === team);
  const pool = group.filter((r) => r.kind === kind);
  const keyOf = (r: Row) => r.player_id ?? r.label;
  const players = new Map(pool.map((r) => [keyOf(r), r.label]));
  const visible = pool.filter(
    (r) =>
      (!profile || keyOf(r) === profile) &&
      (status === 'all' || (status === 'pending' ? pending(r) : decisions[r.track_id] === status)),
  );
  const strong = visible.filter(majority);
  const filtered = (strongOnly ? strong : visible).sort(
    (a, b) => b.votes / b.tested - a.votes / a.tested || b.votes - a.votes || a.track_id - b.track_id,
  );
  const index = Math.max(
    0,
    filtered.findIndex((r) => r.track_id === focus),
  );
  const item = filtered[index];
  const verdict = item && decisions[item.track_id];
  const other = rows.find((r) => r.team === team && pending(r)) ?? rows.find(pending);
  function select(t: Row['team'], k?: Row['kind']) {
    const found =
      k ??
      kinds.find((v) => rows.some((r) => r.team === t && r.kind === v && pending(r))) ??
      rows.find((r) => r.team === t)?.kind ??
      'free';
    setTeam(t);
    setKind(found);
    setStrongOnly(false);
    setProfile('');
    setFocus(undefined);
    setStatus(rows.some((r) => r.team === t && r.kind === found && pending(r)) ? 'pending' : 'all');
  }
  async function save(value: Verdict | null) {
    if (!item || busy || dirty) return;
    setBusy(true);
    setError(undefined);
    try {
      const data = await api<State>(url + '/' + item.track_id, {
        method: 'PUT',
        body: JSON.stringify({ fingerprint: report.fingerprint, revision: report.revision, verdict: value }),
      });
      onChange({ ...report, ...data });
      setLast(item);
      setFocus((filtered[index + 1] ?? filtered[index - 1] ?? item).track_id);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="cr-body">
      <p className="small">
        Оцените, тот ли игрок в рамке. Ответ сохранится отдельно. Назначения, склейки и прошлые оценки останутся без
        изменений.
      </p>
      <div className="row wrap">
        {teams.map((t) => {
          const all = rows.filter((r) => r.team === t);
          return (
            <button
              type="button"
              key={t}
              disabled={busy || !all.length}
              aria-pressed={team === t}
              onClick={() => select(t)}
            >
              {run.context.teams[run.side_map[t]].name} · {all.filter((r) => !pending(r)).length}/{all.length}
            </button>
          );
        })}
      </div>
      <div className="row wrap">
        {kinds.map((k) => {
          const all = group.filter((r) => r.kind === k);
          return (
            <button
              type="button"
              key={k}
              disabled={busy || !all.length}
              aria-pressed={kind === k}
              onClick={() => select(team, k)}
            >
              {categories[k]} · {all.length}
            </button>
          );
        })}
        <button
          type="button"
          disabled={busy || (!strongOnly && !strong.length)}
          aria-pressed={strongOnly}
          onClick={() => {
            setStrongOnly(!strongOnly);
            setFocus(undefined);
          }}
        >
          Больше 50% · {strong.length}
        </button>
        <select
          aria-label="По игроку"
          value={profile}
          disabled={busy}
          onChange={(e) => {
            setProfile(e.target.value);
            setFocus(undefined);
          }}
        >
          <option value="">Все игроки</option>
          {[...players].map(([key, title]) => (
            <option key={key} value={key}>
              {title}
            </option>
          ))}
        </select>
        <select
          aria-label="По оценке"
          value={status}
          disabled={busy}
          onChange={(e) => {
            setStatus(e.target.value as Status);
            setFocus(undefined);
          }}
        >
          <option value="pending">Без оценки</option>
          <option value="all">Все оценки</option>
          {Object.entries(verdicts).map(([v, title]) => (
            <option key={v} value={v}>
              {title}
            </option>
          ))}
        </select>
      </div>
      {dirty && <p role="status">Сначала завершите редактирование разметки.</p>}
      {error ? (
        <div role="alert">
          Оценку не удалось подтвердить. <ErrorBox error={error} />{' '}
          <button type="button" onClick={retry}>
            Обновить оценки
          </button>
        </div>
      ) : null}
      {item ? (
        <div className="cr-stage">
          <Evidence key={item.track_id} run={run} base={base} item={item} />
          <div className="cr-decision">
            <div className="row wrap">
              <button
                type="button"
                disabled={busy || index === 0}
                onClick={() => setFocus(filtered[index - 1].track_id)}
              >
                Назад
              </button>
              <span>
                {index + 1} из {filtered.length}
              </span>
              <button
                type="button"
                disabled={busy || index + 1 === filtered.length}
                onClick={() => setFocus(filtered[index + 1].track_id)}
              >
                Дальше
              </button>
            </div>
            <div>
              <small>
                {kind === 'different' ? 'Другой вариант V30' : 'Предложение V30'} · трек {item.track_id}
              </small>
              <h3>{item.label}</h3>
              <p>В разметке — {item.current ?? 'свободный трек'}</p>
            </div>
            {!item.player_id && (
              <p className="warning">Визуальный профиль без привязки к составу. Сравните с тремя примерами.</p>
            )}
            <p>
              За этот вариант —{' '}
              <strong>
                {item.votes} из {item.tested}
              </strong>{' '}
              прогонов. За другие — {item.alternatives}. Без ответа — {item.tested - item.votes - item.alternatives}.
            </p>
            {item.overlap && (
              <p className="warning">Есть пересечение по времени с другим треком этого игрока. Проверьте рамку.</p>
            )}
            <strong>
              В треке {item.track_id} — {item.label}?
            </strong>
            <fieldset className="row wrap" aria-label="Оценка V30">
              {(Object.keys(verdicts) as Verdict[]).map((v) => (
                <button
                  type="button"
                  key={v}
                  disabled={busy || dirty}
                  aria-pressed={verdict === v}
                  onClick={() => void save(v)}
                >
                  {verdicts[v]}
                </button>
              ))}
              {verdict && (
                <button type="button" disabled={busy || dirty} onClick={() => void save(null)}>
                  Снять оценку
                </button>
              )}
            </fieldset>
            <small>
              В расчёт входят прогоны, где трек не был примером. В расхождениях показана самая частая альтернатива
              текущей разметке, даже если за неё меньшинство.
            </small>
          </div>
        </div>
      ) : (
        <p role="status">
          По этому фильтру больше нет треков.{' '}
          {other && (
            <button type="button" onClick={() => select(other.team, other.kind)}>
              К следующему без оценки
            </button>
          )}
        </p>
      )}
      <div className="row wrap" role="status">
        {busy
          ? 'Сохраняем…'
          : last && (
              <>
                Трек {last.track_id} · {decisions[last.track_id] ? verdicts[decisions[last.track_id]] : 'Оценка снята'}
                <button
                  type="button"
                  onClick={() => {
                    select(last.team, last.kind);
                    setFocus(last.track_id);
                    setStatus('all');
                  }}
                >
                  Вернуться к оценке
                </button>
              </>
            )}
      </div>
    </div>
  );
}
