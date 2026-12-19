import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { STATIC_SITE, snapshotInfo } from '../../api/static';
import type { components } from '../../api/types';
import { mergeRoster } from '../match-report/adapters';
import { PeriodChips } from '../match-report/MatchStats';
import type { ReportModel, Resource } from '../match-report/model';
import { ActivityRadar, activityAxes, PlayerMap } from '../match-report/PlayerVisuals';
import { isPreliminary, matchPlayers } from '../match-report/playerStats';
import { num } from '../ratings/types';
import { loadPublicSection } from './matchLoader';

type Appearance = components['schemas']['PublicAppearance'];
const ready = <T,>(res?: Resource<T>) => (res?.status === 'ready' ? res.value : null);
type Props = {
  playerId: string;
  matches: Appearance[];
  selectedId: string | null;
  selectedPeriod: string;
  reviewed: boolean;
  onPatch: (patch: Record<string, string | null>) => void;
};
export function PlayerAppearance({ playerId, matches, selectedId, selectedPeriod, reviewed, onPatch }: Props) {
  const current = matches.find((m) => m.match_id === selectedId) ?? matches[0];
  const period = current?.match_id === selectedId ? selectedPeriod : 'all';
  const [results, setResults] = useState<{ key: string; period: string; data: Partial<ReportModel>; video: boolean }>();
  const [retry, setRetry] = useState(0);
  const mid = current?.match_id;
  const pid = current?.protocol_public_id;
  const key = [mid, pid, reviewed, retry].join('/');
  const settled = useRef('');
  useEffect(() => {
    if (!mid || !pid) return;
    const controller = new AbortController();
    const signal = controller.signal;
    (async () => {
      const video = STATIC_SITE && !reviewed && !!(await snapshotInfo()).video_matches?.includes(mid);
      const periodOnly = settled.current === key;
      const data = await loadPublicSection(
        { id: mid, public_protocol_id: pid },
        periodOnly ? 'period' : 'appearance',
        null,
        signal,
        period,
        video,
      );
      if (signal.aborted) return;
      settled.current = key;
      setResults((previous) => ({
        key,
        period,
        video,
        data: periodOnly && previous?.key === key ? { ...previous.data, ...data } : data,
      }));
    })().catch(() => {
      if (!signal.aborted)
        setResults({
          key,
          period,
          data: { cv: { status: 'error', message: 'Не удалось загрузить данные матча.' } },
          video: false,
        });
    });
    return () => controller.abort();
  }, [key, mid, pid, period, reviewed]);
  if (!current || !pid) return null;
  const result = results?.key === key ? results : null;
  const data = result?.data;
  const cv = ready(data?.cv);
  const pending = result?.period !== period;
  const actions = pending ? null : ready(data?.actions);
  const points = ready(data?.points);
  const protocol = ready(data?.protocol);
  const players = matchPlayers(mergeRoster({ protocol, cv, ratings: null, points }), period, protocol, actions, points);
  const player = players.find((p) => p.row.playerId === playerId);
  const periods = ready(data?.actions)?.periods;
  const options =
    periods && periods.length > 1
      ? periods
      : [
          { key: 'all', label: 'Весь матч' },
          ...Object.keys(player?.row.cv?.period_metrics ?? {}).map((k) => ({ key: k, label: k + '-й тайм' })),
        ];
  const error = [data?.actions, data?.cv, data?.points, data?.protocol].some((v) => v?.status === 'error');
  const field = player?.metrics?.heatmap_s || actions?.positions.some((p) => p.player_id === playerId);
  const radar = player && activityAxes(player, players).length >= 3;
  const metrics = player?.values;
  const totals = [
    [isPreliminary(points) ? 'Оценка*' : 'Оценка', metrics?.rating],
    ['Голы', metrics?.goals],
    ['Ассисты', metrics?.assists],
    ['Удары', metrics?.shots],
    ['Передачи', metrics?.passes],
    ['Точные', metrics?.accurate],
    ['Перехваты', metrics?.interceptions],
    ['Дистанция, м', metrics?.distance_m],
  ] as const;
  const href =
    '/watch/matches/' +
    mid +
    '?' +
    new URLSearchParams({
      tab: 'stats',
      player_id: playerId,
      origin: player?.row.cv ? 'cv' : 'protocol',
      period,
      ...(reviewed ? { source: 'reviewed' } : {}),
    });
  return (
    <section className="surface appearance">
      <div className="appearance-toolbar">
        <h2>Игрок в матче</h2>
        <select
          aria-label="Матч игрока"
          value={mid}
          onChange={(e) => onPatch({ match_id: e.target.value, period: null })}
        >
          {matches.map((m) => (
            <option key={m.match_id} value={m.match_id}>
              {new Date(m.scheduled_at).toLocaleDateString('ru-RU', { timeZone: m.timezone })} · {m.team_name} —{' '}
              {m.opponent_name}
            </option>
          ))}
        </select>
        <PeriodChips
          options={options}
          value={period}
          onChange={(key) => onPatch({ match_id: mid, period: key })}
          label="Период игрока"
        />
      </div>
      {pending && (
        <p role="status" className="muted">
          Загружаем статистику…
        </p>
      )}
      {error && (
        <p role="alert">
          Часть данных недоступна.{' '}
          <button type="button" onClick={() => setRetry((r) => r + 1)}>
            Повторить
          </button>
        </p>
      )}
      {player && totals.some(([, v]) => v != null) && (
        <div className="appearance-metrics">
          {totals.map(([key, v]) =>
            v != null ? (
              <div key={key}>
                <b>{num(v)}</b>
                <span>{key}</span>
              </div>
            ) : null,
          )}
        </div>
      )}
      {player && (field || radar) && (
        <div className="appearance-charts">
          {field && <PlayerMap player={player} cv={cv} actions={actions} />}
          {radar && <ActivityRadar player={player} peers={players} />}
        </div>
      )}
      {!pending && !error && !totals.some(([, v]) => v != null) && !field && !radar && (
        <p className="muted">Индивидуальные показатели за этот период пока недоступны.</p>
      )}
      <div className="appearance-footer">
        <span className="muted small">
          {metrics?.rating != null && isPreliminary(points) && '* Предварительная оценка · '}
          {reviewed && STATIC_SITE
            ? 'С разметкой · возможны пропуски'
            : result?.video || actions?.source.kind === 'cv_auto'
              ? 'Авто по видео · возможны пропуски'
              : 'По опубликованным данным матча'}
        </span>
        <Link to={href}>Открыть статистику матча →</Link>
      </div>
    </section>
  );
}
