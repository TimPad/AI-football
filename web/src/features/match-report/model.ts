import type { MatchPoints, MatchRatingsView, PublicAnalysis, PublicProtocol, TeamActionStats } from '../../api/domain';

// Отдельные указатели источников: у протокола, CV и рейтинга нет общей версии.
export type PlayerOrigin = 'protocol' | 'cv' | 'rating';
export type ReportContext = {
  matchId: string;
  protocolPublicId: string | null;
  cvRunId: string | null;
  ratingSnapshotId: string | null;
  historicalRating: boolean;
  periodKey: string;
};
export type PlayerSelection = { playerId: string; origin: PlayerOrigin };
export type Resource<T> =
  | { status: 'loading' }
  | { status: 'absent' }
  | { status: 'error'; message: string }
  | { status: 'ready'; value: T };
export type ReportModel = {
  context: ReportContext;
  protocol: Resource<PublicProtocol>;
  cv: Resource<PublicAnalysis>;
  ratings: Resource<MatchRatingsView>;
  // Командная сводка проверенных действий выбранного периода (опубликованная версия у гостя).
  actions: Resource<TeamActionStats>;
  // Рейтинг матча по очкам за действия (только на публичной странице; в кабинете его нет).
  points?: Resource<MatchPoints>;
  // Кадр выбранного игрока из публичной версии «Авто по видео». Один на матч, независимо от тайма.
  portraitSrc?: string;
};
