from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StrictBool, field_validator

from aifootball.service.tournaments.schemas import Input

Millis = Annotated[int, Field(strict=True, ge=0, le=86400000)]
Interval = Annotated[list[Millis], Field(min_length=2, max_length=2)]
Role = Literal['goalkeeper', 'fixo', 'ala', 'pivot', 'universal', 'unknown']


class RoleIntervals(Input):
    role: Role
    intervals: list[Interval] = Field(default_factory=list, max_length=1000)


class PlayerParticipation(Input):
    player_id: UUID
    presence: list[Interval] | None = Field(default=None, max_length=1000)
    completeness: Literal['complete', 'partial', 'unknown'] = 'unknown'
    appeared: StrictBool | None = None
    roles: list[RoleIntervals] = Field(default_factory=list, max_length=6)


class InitialFive(Input):
    home: list[UUID] = Field(default_factory=list, max_length=1000)
    away: list[UUID] = Field(default_factory=list, max_length=1000)


class PossessionIntervals(Input):
    home: list[Interval] | None = Field(default=None, max_length=10000)
    away: list[Interval] | None = Field(default=None, max_length=10000)


class Manpower(Input):
    side: Literal['home', 'away']
    start_ms: Millis
    end_ms: Millis
    max_players: int = Field(strict=True, ge=1, le=1000)
    powerplay: StrictBool = False
    reason: str = Field(min_length=1, max_length=500)


class ParticipationDocument(Input):
    clock_basis: Literal['game', 'video']
    time_basis: Literal['reviewed_effective', 'official_clean', 'running_clock']
    analysis_scope: Literal['full_match', 'continuous_excerpt', 'highlights', 'unknown'] = 'unknown'
    duration_ms: int = Field(strict=True, gt=0, le=86400000)
    source_analysis_run_id: UUID | None = None
    source_protocol_version_id: UUID | None = None
    initial_five: InitialFive = Field(default_factory=InitialFive)
    players: list[PlayerParticipation] = Field(default_factory=list, max_length=2000)
    play_intervals: list[Interval] | None = Field(default=None, max_length=10000)
    possession_intervals: PossessionIntervals = Field(default_factory=PossessionIntervals)
    manpower: list[Manpower] = Field(default_factory=list, max_length=1000)
    notes: str = Field(default='', max_length=2000)


class ParticipationSave(Input):
    request_id: UUID
    expected_revision: int = Field(strict=True, ge=0)
    expected_match_revision: int = Field(strict=True, ge=0)
    status: Literal['review', 'confirmed'] = 'review'
    document: ParticipationDocument


class ParticipationSummary(BaseModel):
    id: UUID
    revision: int
    status: Literal['review', 'confirmed']
    created_at: datetime
    auto: bool = False  # создана автоматически из подтверждённого видеоанализа


class ParticipationView(ParticipationSummary):
    match_id: UUID
    created_by: UUID
    context_hash: str
    document: ParticipationDocument
    provenance: dict[str, Any]
    lineup: list[dict[str, Any]]
    exposures: dict[str, dict[str, dict[str, float | None]]]


class ParticipationOverview(BaseModel):
    match_id: UUID
    match_revision: int
    revision: int
    current: ParticipationView | None
    versions: list[ParticipationSummary]
    lineup: list[dict[str, Any]]
    rules: dict[str, Any]
    protocol_versions: list[dict[str, Any]]
    analysis_runs: list[dict[str, Any]]


ActionKind = Literal[
    'shot',
    'pass',
    'carry',
    'duel',
    'recovery',
    'shot_block',
    'turnover',
    'save',
    'distribution',
    'error',
    'goal_candidate',
]
ActionCategory = Literal[
    'shots', 'passes', 'carries', 'duels', 'recoveries', 'shot_blocks', 'turnovers', 'saves', 'distribution', 'errors'
]
Point = Annotated[
    list[Annotated[float, Field(strict=True, ge=0, le=300, allow_inf_nan=False)]], Field(min_length=2, max_length=2)
]


class ActionInput(Input):
    id: UUID
    kind: ActionKind
    player_id: UUID | None = None
    recipient_id: UUID | None = None
    opponent_id: UUID | None = None
    side: Literal['home', 'away'] | None = None
    role: Role | None = None
    start_ms: Millis | None = None
    end_ms: Millis | None = None
    success: StrictBool | None = None
    on_target: StrictBool | None = None
    outcome: Literal['goal', 'saved', 'off_target', 'success', 'failure', 'unknown'] = 'unknown'
    possession_id: UUID | None = None
    start_xy: Point | None = None
    end_xy: Point | None = None
    attacking_direction: Literal['left', 'right', 'unknown'] = 'unknown'
    penalty_conceded: StrictBool = False
    source_episode_id: str | None = Field(default=None, max_length=100, pattern=r'^[A-Za-z0-9_-]+$')
    source_video_ms: Millis | None = None
    shot_id: UUID | None = None
    decision: Literal['accepted', 'rejected'] = 'accepted'
    # Действие из видео: auto — найдено обработчиком и человеком ещё не проверено, checked — проверено
    # (принято, исправлено или отклонено). None — внесено человеком.
    review: Literal['auto', 'checked'] | None = None
    notes: str = Field(default='', max_length=500)


class ActionLink(Input):
    kind: Literal['canonical', 'incident'] = 'canonical'
    canonical_event_id: UUID
    source_event_id: UUID


class CategoryCoverage(Input):
    status: Literal['unknown', 'partial', 'complete'] = 'unknown'
    intervals: list[Interval] | None = Field(default=None, max_length=10000)
    player_ids: list[UUID] | None = Field(default=None, max_length=2000)


class ActionDocument(Input):
    clock_basis: Literal['game', 'video']
    analysis_scope: Literal['full_match', 'continuous_excerpt', 'highlights', 'unknown'] = 'unknown'
    duration_ms: int = Field(strict=True, gt=0, le=86400000)
    source_participation_version_id: UUID | None = None
    source_analysis_run_id: UUID | None = None
    source_protocol_version_id: UUID | None = None
    actions: list[ActionInput] = Field(default_factory=list, max_length=10000)
    links: list[ActionLink] = Field(default_factory=list, max_length=20000)
    completeness: dict[ActionCategory, list[CategoryCoverage]] = Field(default_factory=dict)
    notes: str = Field(default='', max_length=2000)


class ActionsSave(Input):
    request_id: UUID
    expected_revision: int = Field(strict=True, ge=0)
    expected_match_revision: int = Field(strict=True, ge=0)
    status: Literal['review', 'confirmed'] = 'review'
    document: ActionDocument


class ActionsView(ParticipationSummary):
    match_id: UUID
    created_by: UUID
    context_hash: str
    document: ActionDocument
    provenance: dict[str, Any]
    lineup: list[dict[str, Any]]
    canonical_actions: list[dict[str, Any]]


class ActionsOverview(BaseModel):
    match_id: UUID
    match_revision: int
    revision: int
    current: ActionsView | None
    versions: list[ParticipationSummary]
    lineup: list[dict[str, Any]]
    rules: dict[str, Any]
    pitch: dict[str, Any] | None
    protocol_versions: list[dict[str, Any]]
    analysis_runs: list[dict[str, Any]]
    participation_versions: list[ParticipationSummary]


class RatingCalculate(Input):
    request_id: UUID
    expected_revision: int = Field(strict=True, ge=0)
    scope: Literal['private', 'public'] = 'private'
    profile_id: Literal['per10', 'per10-possession'] = 'per10'
    time_basis: Literal['reviewed_effective', 'official_clean', 'running_clock'] = 'reviewed_effective'
    level: str = Field(default='amateur', min_length=1, max_length=100)
    cutoff: datetime | None = None

    @field_validator('cutoff')
    @classmethod
    def aware_cutoff(cls, value):
        if value is not None and value.tzinfo is None:
            raise ValueError('Укажите часовой пояс cutoff')
        return value


class RatingPublish(Input):
    request_id: UUID
    expected_revision: int = Field(strict=True, ge=0)
    snapshot_id: UUID


class PerformancePublication(Input):
    request_id: UUID
    expected_revision: int = Field(strict=True, ge=0)
    expected_match_revision: int = Field(strict=True, ge=0)
    participation_version_id: UUID | None = None
    action_version_id: UUID | None = None
    approve_policy: StrictBool = False


class MetricFactView(BaseModel):
    value: float | None
    numerator: float | None
    denominator: float | None
    unit: str
    completeness: str
    reason: str | None


class RatingMatchView(BaseModel):
    match_id: UUID
    player_id: UUID
    display_name: str
    role: str
    team_id: UUID
    team_name: str
    stage_label: str | None = None
    scheduled_at: str
    appeared: bool | None
    eligible_play_minutes: float | None
    played_minutes: float | None
    coverage: float | None
    score: float | None
    display_rating: float | None
    components: dict[str, float | None]
    contributions: dict[str, float | None]
    feature_scores: dict[str, float | None]
    facts: dict[str, MetricFactView]
    reasons: list[str]
    model_version: str
    reference_version: str
    profile_id: str
    time_basis: str
    moments: list[dict[str, Any]] = Field(default_factory=list)
    physical: dict[str, Any] = Field(default_factory=dict)
    explanation: dict[str, Any] = Field(default_factory=dict)
    source: Literal['manual', 'cv_auto'] = 'manual'


class RatingSummaryView(BaseModel):
    player_id: UUID
    display_name: str
    role: str | None
    rank: int | None
    qualification: Literal['qualified', 'preliminary', 'unknown']
    score: float | None
    display_rating: float | None
    match_count: int
    rated_match_count: int
    eligible_play_minutes: float
    played_minutes: float | None
    known_played_minutes: float
    rated_minutes: float
    weight_sum: float
    coverage: float | None
    baseline_influence: float | None
    facts: dict[str, MetricFactView] = Field(default_factory=dict)
    teams: list[dict[str, str]] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class RatingPage(BaseModel):
    snapshot_id: UUID | None
    calculated_at: datetime | None = None
    published_at: datetime | None = None
    scope: Literal['private', 'public']
    edition: dict[str, str] = Field(default_factory=dict)
    label: str = 'Пилотная методика'
    items: list[RatingSummaryView]
    total: int
    limit: int
    offset: int
    reason: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)


class RatingPlayerHistory(BaseModel):
    snapshot_id: UUID | None
    summary: list[RatingSummaryView]
    matches: list[RatingMatchView]


class RatingSnapshotResult(BaseModel):
    stale: bool = False
    snapshot_id: UUID
    revision: int
    scope: Literal['private', 'public']
    calculated_at: datetime
    published_at: datetime | None
    source_fingerprint: str
    summary: dict[str, Any]
    settings: dict[str, Any]


class AnalyticsOverview(BaseModel):
    revision: int
    policy: dict[str, Any]
    private_snapshot_id: UUID | None
    public_snapshot_id: UUID | None
    policy_approved: bool
    snapshots: list[RatingSnapshotResult]
    sources: list[dict[str, Any]]


class PerformancePublicationView(BaseModel):
    revision: int
    match_id: UUID
    participation_version_id: UUID | None
    action_version_id: UUID | None
    policy_approved: bool


class MatchRatingsView(BaseModel):
    overall: list[RatingMatchView] = Field(default_factory=list)
    snapshot_id: UUID | None
    items: list[RatingMatchView]


class StatValue(BaseModel):
    value: float | None
    numerator: int | None = None
    denominator: int | None = None
    unknown: int = 0


class TeamStatRow(BaseModel):
    key: str
    label: str
    group: Literal['shots', 'passes', 'defense', 'goalkeeping']
    category: str
    unit: Literal['count', 'percent']
    coverage: Literal['complete', 'partial', 'unknown']
    # cv_reviewed — передачи из видео после ручной проверки, ещё не опубликованной как действия матча.
    source: Literal['manual', 'cv_auto', 'cv_reviewed'] = 'manual'
    home: StatValue
    away: StatValue


class ShotPoint(BaseModel):
    id: str
    side: Literal['home', 'away']
    player_id: UUID | None
    x: float
    y: float
    goal: bool
    on_target: bool
    blocked: bool
    outcome: str
    period: str | None
    start_ms: int | None


class PassPoint(BaseModel):
    """Передача на карте: координаты площадки в метрах, как на видео (без разворота по атаке)."""

    id: str
    side: Literal['home', 'away']
    player_id: UUID | None
    recipient_id: UUID | None
    # Неточная передача: соперник, забравший мяч (перехват), если указан при проверке.
    opponent_id: UUID | None = None
    start_xy: list[float]
    end_xy: list[float]
    length_m: float
    success: bool | None
    period: str | None
    start_ms: int | None
    attacking_direction: Literal['left', 'right', 'unknown']
    source: Literal['manual', 'cv_auto', 'cv_reviewed']
    # Проверена человеком: внесена вручную или проверена в разборе; передача из видео без проверки — нет.
    verified: bool


class PassPlayerStats(BaseModel):
    """Передачи исполнителя за период: все, точные и с известным исходом; средняя длина — по передачам с точками."""

    side: Literal['home', 'away']
    player_id: UUID | None
    total: int
    accurate: int
    known: int
    length_m: float | None
    verified: int  # из них проверено человеком


class PlayerActionStats(BaseModel):
    """Действия с известным автором, включая записи без координат. Пропуск не означает ноль."""

    side: Literal['home', 'away']
    player_id: UUID
    shots_total: int | None = None
    shots_on_target: int | None = None
    duels_won: int | None = None
    duels_known: int | None = None
    interceptions: int | None = None
    recoveries: int | None = None
    shot_blocks: int | None = None
    turnovers: int | None = None
    saves: int | None = None
    distribution_accurate: int | None = None
    distribution_known: int | None = None


class PlayerPosition(BaseModel):
    """Средняя позиция игрока за период по видео, метры площадки (развёрнута по positions_orientation)."""

    side: Literal['home', 'away']
    player_id: UUID
    x: float
    y: float
    observed_s: float


class StatsSource(BaseModel):
    kind: Literal['manual', 'cv_auto', 'mixed']
    action_version_id: UUID | None
    run_id: UUID | None
    run_published: bool
    revision: int
    status: Literal['review', 'confirmed']
    published: bool
    clock_basis: Literal['game', 'video'] | None
    analysis_scope: str


class StatsPeriod(BaseModel):
    key: str
    label: str


class PitchSize(BaseModel):
    length_m: float
    width_m: float


class TeamActionStats(BaseModel):
    source: StatsSource
    periods: list[StatsPeriod]
    period: str
    untimed: int
    coverage: dict[str, Literal['complete', 'partial', 'unknown']]
    rows: list[TeamStatRow]
    shots: list[ShotPoint]
    passes: list[PassPoint]
    pass_players: list[PassPlayerStats]
    player_actions: list[PlayerActionStats] = Field(default_factory=list)
    positions: list[PlayerPosition]
    # attack — хозяева атакуют вправо; halves — чётные таймы повёрнуты к первому; camera — как на видео.
    positions_orientation: Literal['attack', 'halves', 'camera'] | None
    pitch: PitchSize | None
    # Чем найден мяч передач из видео: своей моделью мяча зала (погрешность замерена по журналам), общим
    # детектором игроков или своей моделью мяча на записи трансляции (обе не замерены). None — передач из видео нет.
    video_ball: Literal['ball_model', 'general', 'broadcast_model'] | None = None


class MatchPointsPart(BaseModel):
    key: str
    count: int
    points: float


class MatchPointsItem(BaseModel):
    player_id: UUID
    side: Literal['home', 'away']
    display_name: str | None
    goalkeeper: bool
    rating: float
    parts: list[MatchPointsPart]
    completed_passes: int | None = None


class MatchPointsSideGoals(BaseModel):
    total: int
    without_author: int


class MatchPointsMissing(BaseModel):
    context: dict[str, int] = {}
    goals_total: int
    goals_without_author: int
    actions_without_player: int
    # Отметки разметки без игрока по строкам расшифровки (tackle, interception, shot_block, shot_on_target, save).
    without_player: dict[str, int] = {}
    cv_shots_without_player: int = 0
    goalkeeper_unknown: list[Literal['home', 'away']]
    without_on_court: int
    partial_categories: list[str]
    goals_by_side: dict[Literal['home', 'away'], MatchPointsSideGoals]
    unlabelled_sides: list[Literal['home', 'away']]


class MatchPointsPolicy(BaseModel):
    base: float
    min: float
    max: float
    pass_cap: float
    goal_authors_min: float
    points: dict[str, float]


class MatchPointsView(BaseModel):
    """Рейтинг матча по очкам за действия, по каждой команде: без авторов голов команды или без её разметки оценок
    этой команды нет (ready_sides), неразмеченный соперник не скрывает оценки остальных."""

    model_version: str
    ready: bool
    # Команды, чьи оценки показаны: авторы голов команды известны и её игроки размечены.
    ready_sides: list[Literal['home', 'away']]
    complete: bool
    best_player_id: UUID | None
    items: list[MatchPointsItem]
    missing: MatchPointsMissing
    # Откуда время на площадке для плюс-минуса: ручное участие или фрагменты видео; None — неизвестно.
    on_court_source: Literal['manual', 'video'] | None
    policy: MatchPointsPolicy


class LedgerRow(BaseModel):
    id: UUID
    period: int
    kind: Literal[
        'pass',
        'carry',
        'shot',
        'shot_block',
        'save',
        'turnover',
        'recovery',
        'interception',
        'duel',
        'tackle',
        'pickup',
    ]
    evidence: str | None = None
    team: Literal['A', 'B']
    side: Literal['home', 'away']
    track_id: int | None
    recipient_track_id: int | None
    opponent_track_id: int | None
    start_ms: int
    end_ms: int
    opponent_ms: int | None
    start_xy: list[float] | None
    end_xy: list[float] | None
    direction: Literal['left', 'right', 'unknown']
    success: bool | None
    on_target: bool | None
    confidence: float | None
    player_id: UUID | None
    recipient_id: UUID | None
    opponent_id: UUID | None
    possession_id: UUID | None
    shot_id: UUID | None
    identity: str
    skip: str | None


class FinishReview(BaseModel):
    """Подсказка по табло и видео. Автор и ассистент требуют проверки."""

    period: int
    team: Literal['A', 'B']
    plate: Literal['left', 'right']
    board_ms: Millis
    track_id: int
    at_ms: Millis
    evidence: Literal['flight', 'redirect', 'shot', 'keeper']
    assist_track_id: int | None
    assist_ms: Millis | None
    side: Literal['home', 'away']
    player_id: UUID | None
    assist_player_id: UUID | None


class ActionLedgerView(BaseModel):
    """Расчёт по автоматическим событиям, текущим назначениям треков и протоколу. Только для кабинета."""

    run_id: UUID
    rows: list[LedgerRow]
    video_rating_preview: MatchPointsView | None = None
    finish_review: list[FinishReview] = Field(default_factory=list)
    teams: dict[str, dict[str, int]]
    players: dict[UUID, dict[str, int]]
    rating: MatchPointsView
    goals_without_time: int
    presence_ms: dict[UUID, int]
