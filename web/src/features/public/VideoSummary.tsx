import './videoSummary.css';

export function VideoSummary({
  video,
  hasAliases,
  onChange,
}: {
  video: boolean;
  hasAliases: boolean;
  onChange: (video: boolean) => void;
}) {
  return (
    <section className="video-source" aria-label="Источник статистики и рейтинга">
      <div className="video-source-head">
        <div role="group" aria-label="Источник расчёта">
          <button type="button" aria-pressed={video} onClick={() => onChange(true)}>
            Авто по видео
          </button>
          <button type="button" aria-pressed={!video} onClick={() => onChange(false)}>
            С разметкой
          </button>
        </div>
        <span className="small muted">
          {video
            ? hasAliases
              ? 'Оценки предварительные. Игроки без подтверждённых имён получили ID только для этого матча. Возможны ошибки распознавания.'
              : 'Распознавание предварительное. Часть событий и авторов может быть пропущена.'
            : 'Опубликованные действия. В остальных категориях показаны данные видеоанализа.'}
        </span>
      </div>
    </section>
  );
}
