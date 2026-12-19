import type { PublicMatch, TeamActionStats } from '../../api/domain';
import type { ReportModel } from '../match-report/model';
import './videoSummary.css';

type PlayerTotals = {
  player_id: string;
  side: 'home' | 'away';
  pass: number;
  completed: number;
  turnover: number;
  interception: number;
  tackle: number;
  pickup: number;
  shot: number;
  on_target: number;
  shot_block: number;
  save: number;
};

type VideoActions = TeamActionStats & { video_players?: PlayerTotals[] };

export function VideoSummary({
  model,
  match,
  video,
  showPlayers,
  onChange,
}: {
  model: ReportModel;
  match: PublicMatch;
  video: boolean;
  showPlayers: boolean;
  onChange: (video: boolean) => void;
}) {
  const stats: VideoActions | null = model.actions.status === 'ready' ? model.actions.value : null;
  const players = model.cv.status === 'ready' ? model.cv.value.players : [];
  const names = new Map(players.map((p) => [p.player_id, p.display_name]));
  const period = stats?.periods.find((p) => p.key === stats.period)?.label;
  return (
    <section className="video-source" aria-label="Источник статистики и рейтинга">
      <div className="video-source-head">
        <strong>Статистика и рейтинг v2</strong>
        <div role="group" aria-label="Источник расчёта">
          <button type="button" aria-pressed={video} onClick={() => onChange(true)}>
            Авто по видео
          </button>
          <button type="button" aria-pressed={!video} onClick={() => onChange(false)}>
            С разметкой
          </button>
        </div>
      </div>
      <p className="small muted">
        {video
          ? 'Предварительная оценка по распознанным действиям и протоколу. Часть событий и их авторов может быть пропущена.'
          : 'Расчёт с учётом опубликованной разметки. Для остальных показателей используются данные видеоанализа.'}{' '}
        Рейтинг матча считается за всю игру.
      </p>
      {showPlayers && video && stats?.video_players?.length && names.size ? (
        <details key={stats.period}>
          <summary>Действия игроков · {period}</summary>
          <p className="small muted">
            В таблице только действия с известным автором. Суммы могут отличаться от командных. На картах показаны
            события с координатами.
          </p>
          {(['home', 'away'] as const).map((side) => {
            const list =
              stats.video_players
                ?.filter((p) => p.side === side && names.has(p.player_id))
                .sort((a, b) => b.pass - a.pass || b.shot - a.shot) ?? [];
            if (!list.length) return null;
            const team = side === 'home' ? match.home_name : match.away_name;
            return (
              <div key={side} className="video-players">
                <table>
                  <caption>{team}</caption>
                  <thead>
                    <tr>
                      {[
                        'Игрок',
                        'Точные / пасы',
                        'Потери',
                        'Перехваты',
                        'Отборы',
                        'Подборы',
                        'В створ / удары',
                        'Блоки',
                        'Сейвы',
                      ].map((label) => (
                        <th key={label} scope="col">
                          {label}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {list.map((p) => (
                      <tr key={p.player_id}>
                        <th scope="row">{names.get(p.player_id)}</th>
                        <td>
                          {p.completed} / {p.pass}
                        </td>
                        <td>{p.turnover}</td>
                        <td>{p.interception}</td>
                        <td>{p.tackle}</td>
                        <td>{p.pickup}</td>
                        <td>
                          {p.on_target} / {p.shot}
                        </td>
                        <td>{p.shot_block}</td>
                        <td>{p.save}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          })}
        </details>
      ) : null}
    </section>
  );
}
