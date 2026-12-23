from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class JobCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    request_id: UUID


class JobView(BaseModel):
    id: UUID
    match_id: UUID
    created_at: datetime
    context_hash: str
    context: dict


class Mutation(JobCreate):
    expected_revision: int = Field(ge=0)


class PointerMutation(Mutation):
    expected_analysis_revision: int = Field(ge=0)


class AssignmentInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    track_id: int = Field(ge=0)
    player_id: UUID | None = None
    excluded_reason: str | None = Field(default=None, min_length=1, max_length=500)

    @field_validator('excluded_reason')
    @classmethod
    def nonblank_reason(cls, value):
        if value is not None and not value.strip():
            raise ValueError('Укажите причину исключения')
        return value.strip() if value else value


class HybridPreview(BaseModel):
    model_config = ConfigDict(extra='forbid')
    team: Literal['A', 'B']
    expected_revision: int = Field(ge=0)
    examples: dict[UUID, list[Annotated[int, Field(ge=0, strict=True)]]] | None = Field(default=None, max_length=200)


class HybridUpdate(HybridPreview):
    request_id: UUID
    token: str = Field(pattern='^[a-f0-9]{64}$')
    undo: bool = False
    defer: list[Annotated[int, Field(ge=0, strict=True)]] = Field(default_factory=list, max_length=50000)


class AssignmentsUpdate(Mutation):
    side_map: dict[str, Literal['home', 'away']]
    assignments: list[AssignmentInput] = Field(max_length=50000)
    # None — участие не меняется (капитанские задания и старые клиенты); список — заменить целиком.
    absent_players: list[UUID] | None = Field(default=None, max_length=200)


MAX_TRACK_CUTS = 9


class TrackSplitUpdate(AssignmentsUpdate):
    """Разрез трека: один момент at_s (прежние клиенты) или несколько cuts по возрастанию — части по порядку
    времени, part_player_ids — игрок каждой части (или None)."""

    track_id: int = Field(ge=0)
    at_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    cuts: list[Annotated[float, Field(gt=0, allow_inf_nan=False)]] | None = Field(
        default=None, min_length=1, max_length=MAX_TRACK_CUTS
    )
    part_player_ids: list[UUID | None] | None = Field(default=None, max_length=MAX_TRACK_CUTS + 1)
    use_player_teams: bool = False

    @model_validator(mode='after')
    def one_cut_list(self):
        if (self.at_s is None) == (self.cuts is None):
            raise ValueError('Укажите момент разреза')
        times = self.cut_times
        if any(later <= earlier for earlier, later in zip(times, times[1:])):
            raise ValueError('Моменты разрезов должны идти по возрастанию')
        if self.part_player_ids is not None and len(self.part_player_ids) != len(times) + 1:
            raise ValueError('Игрок указывается для каждой части трека')
        return self

    @property
    def cut_times(self) -> list[float]:
        return [self.at_s] if self.cuts is None else list(self.cuts)


# Раскраска кадров: смен цвета на треке за раз (96 кадров на трек) и треков за раз (цепочка склейки, пара конфликта).
MAX_PAINT_CUTS = 20
MAX_PAINT_TRACKS = 50


class PartLabel(BaseModel):
    """Метка части раскрашенного трека: игрок, сторона без игрока (соперник без имени), исключение или пусто."""

    model_config = ConfigDict(extra='forbid')
    player_id: UUID | None = None
    side: Literal['home', 'away'] | None = None
    excluded_reason: str | None = Field(default=None, min_length=1, max_length=500)

    @field_validator('excluded_reason')
    @classmethod
    def nonblank_reason(cls, value):
        if value is not None and not value.strip():
            raise ValueError('Укажите причину исключения')
        return value.strip() if value else value

    @model_validator(mode='after')
    def one_label(self):
        if sum(value is not None for value in (self.player_id, self.side, self.excluded_reason)) > 1:
            raise ValueError('У части одна метка: игрок, сторона или исключение')
        return self


class PaintedTrack(BaseModel):
    model_config = ConfigDict(extra='forbid')
    track_id: int = Field(ge=0)
    cuts: list[Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(default=[], max_length=MAX_PAINT_CUTS)
    parts: list[PartLabel] = Field(min_length=1, max_length=MAX_PAINT_CUTS + 1)

    @model_validator(mode='after')
    def parts_match_cuts(self):
        if any(later <= earlier for earlier, later in zip(self.cuts, self.cuts[1:])):
            raise ValueError('Моменты разрезов должны идти по возрастанию')
        if len(self.parts) != len(self.cuts) + 1:
            raise ValueError('Метка указывается для каждой части трека')
        return self


class TrackPaintUpdate(AssignmentsUpdate):
    """Раскраска кадров нескольких треков: разрезы и метки частей — одной командой."""

    tracks: list[PaintedTrack] = Field(min_length=1, max_length=MAX_PAINT_TRACKS)


class TrackGroupUpdate(AssignmentsUpdate):
    break_after_track_ids: list[Annotated[int, Field(ge=0)]] = Field(min_length=1, max_length=999)


class TrackJoinUpdate(AssignmentsUpdate):
    before_track_id: int = Field(ge=0)
    after_track_id: int = Field(ge=0)


from typing import Any  # noqa: E402


class RosterPerson(BaseModel):
    player_id: UUID
    side: Literal['home', 'away']
    display_name: str
    shirt_number: str | None


class TeamSnapshot(BaseModel):
    id: UUID
    name: str


class AnalysisContext(BaseModel):
    match_id: UUID
    hall_id: UUID
    teams: dict[str, TeamSnapshot]
    rosters: list[RosterPerson]
    pitch: dict[str, float]
    camera: dict[str, Any]
    units: dict[str, str]


class RunSummary(BaseModel):
    identity_workflow: Literal['admin', 'team'] = 'admin'
    has_understanding: bool = False
    has_events: bool = False
    id: UUID
    job_id: UUID
    created_at: datetime
    status: Literal['review', 'confirmed']
    revision: int
    source_run_id: UUID | None
    partial: bool
    passed: bool


class TrackView(BaseModel):
    track_id: int
    team: Literal['A', 'B'] | None
    role: str
    intervals: list[list[float]]
    thumb: str | None
    has_metrics: bool
    review_frames: list[float] | None = None
    review_join_s: float | None = None
    # Признак цвета для подбора похожих фрагментов (base64, analytics.exchange.APPEARANCE_BYTES байт); у старых — нет.
    appearance: str | None = None
    # Признак SigLIP 2 для модели матча (base64, analytics.exchange.EMBEDDING_BYTES байт); у старых пакетов — нет.
    embedding: str | None = None
    # Группа похожих фрагментов обработчика (analytics.track_clusters) и сходство с ней; у старых пакетов и частей
    # разреза — нет.
    cluster: int | None = None
    cluster_fit: float | None = None
    split_from: int | None = None


class IdentityIssue(BaseModel):
    kind: Literal['pair', 'mixed', 'profile']
    team: Literal['A', 'B']
    track_ids: list[int]
    player_id: UUID
    start: float
    end: float
    frames: int | None = None
    candidate_id: UUID | None = None


class IdentityCoverage(BaseModel):
    assigned: int
    comparable: int
    references: dict[str, list[int]]


class SimilarProfiles(BaseModel):
    team: Literal['A', 'B']
    player_id: UUID
    candidate_id: UUID
    similarity: float


class OverlappingBoxes(BaseModel):
    team: Literal['A', 'B']
    track_ids: list[int]
    start: float
    end: float
    frames: int
    iou: float


class GeometrySuggestion(BaseModel):
    team: Literal['A', 'B']
    player_id: UUID
    track_id: int
    evidence: list[int]


class IdentityAuditView(BaseModel):
    revision: int
    coordinates: bool
    similarity: bool
    screening: bool
    teams: dict[str, IdentityCoverage]
    issues: list[IdentityIssue]
    suggestions: list[GeometrySuggestion] = Field(default_factory=list)
    profiles: list[SimilarProfiles] = Field(default_factory=list)
    overlaps: list[OverlappingBoxes] = Field(default_factory=list)


class ReviewFrame(BaseModel):
    at_s: float
    image: str


class MomentFrame(BaseModel):
    at_s: float
    image: str
    label: str


class MomentFrames(BaseModel):
    # Кадры передачи (удар по мячу, приём) или момента (удар-кандидат) для проверки без своей записи.
    frames: list[MomentFrame]


class TrackGlimpse(BaseModel):
    # Начало, середина и конец трека (у коротких — меньше): быстрый просмотр в сетке разметки.
    frames: list[ReviewFrame]


class PaintFrames(BaseModel):
    # Кадры трека для раскраски: до 96, равномерно по времени наблюдения, не чаще step_s.
    frames: list[ReviewFrame]
    step_s: float


class ReviewFramePage(BaseModel):
    frames: list[ReviewFrame]
    previous: ReviewFrame | None
    page: int
    pages: int


class ReviewTrackBoxes(BaseModel):
    hold_s: float
    boxes: list[tuple[float, float, float, float, float]]


class MetricValues(BaseModel):
    distance_m: float | None = None
    observed_s: float | None = None
    m_per_min: float | None = None
    hsr_m: float | None = None
    sprints: int | None = None
    vmax_ms: float | None = None
    heatmap_s: list[list[float]] | None = None
    metric_notes: dict[str, str] = Field(default_factory=dict)
    missing_track_ids: list[int] = Field(default_factory=list)


class PublicMetrics(BaseModel):
    distance_m: float | None
    observed_s: float | None
    m_per_min: float | None
    hsr_m: float | None
    sprints: int | None
    vmax_ms: float | None
    heatmap_s: list[list[float]] | None


class PeriodMetrics(PublicMetrics):
    heatmap_partial: bool = False


class PlayerMetric(BaseModel):
    player_id: UUID
    display_name: str
    shirt_number: str | None
    side: Literal['home', 'away']
    track_ids: list[int]
    metrics: MetricValues
    period_metrics: dict[str, PeriodMetrics] = Field(default_factory=dict)


class AutoSources(BaseModel):
    """Версии для оценок, созданные из подтверждённого видеоанализа; note — почему не создано или не опубликовано."""

    participation_version_id: UUID | None = None
    participation_revision: int | None = None
    players: int = 0
    action_version_id: UUID | None = None
    action_revision: int | None = None
    passes: int = 0
    note: str | None = None


class RunView(RunSummary):
    side_map_verified: bool = False
    match_id: UUID
    analysis_revision: int
    active_run_id: UUID | None
    published_run_id: UUID | None
    context: AnalysisContext
    manifest: dict[str, Any]
    report: dict[str, Any]
    checks: dict[str, Any]
    tracks: list[TrackView]
    groups: list[list[int]] = []  # кандидаты-игроки из склейки треков; старые прогоны — без групп
    group_breaks: list[list[int]] = Field(default_factory=list)
    group_joins: list[list[int]] = Field(default_factory=list)
    track_event_counts: dict[int, int] = Field(default_factory=dict)
    side_map: dict[str, Literal['home', 'away']]
    assignments: list[AssignmentInput]
    absent_players: list[UUID] = []
    players: list[PlayerMetric]
    auto_sources: AutoSources | None = None


class Overview(BaseModel):
    match_id: UUID
    analysis_revision: int
    active_run_id: UUID | None
    published_run_id: UUID | None
    jobs: list[JobView]
    runs: list[RunSummary]


class HistoryMatch(PlayerMetric):
    match_id: UUID
    run_id: UUID
    scheduled_at: datetime
    teams: dict[str, TeamSnapshot]
    pitch: dict[str, Any]
    partial: bool


class PlayerHistoryView(BaseModel):
    player_id: UUID
    match_count: int
    totals: MetricValues
    matches: list[HistoryMatch]


class PublicPlayer(BaseModel):
    player_id: UUID
    display_name: str
    shirt_number: str | None
    side: Literal['home', 'away']
    metrics: PublicMetrics
    # Таймы в системе ключей action-stats (1, 2). Общий итог остаётся в metrics.
    period_metrics: dict[str, PeriodMetrics] = Field(default_factory=dict)


class MomentGoal(BaseModel):
    t_s: float
    plate: Literal['left', 'right']


class MomentAction(BaseModel):
    t_s: float
    side: Literal['home', 'away']


class MomentShot(MomentAction):
    on_target: bool | None
    # Подсказка разметке: размеченный игрок трека бьющего (его команды) и точка удара на поле, метры.
    player_id: UUID | None = None
    xy: list[float] | None = None


class MomentPresence(BaseModel):
    player_id: UUID
    intervals: list[list[float]]


class RunMoments(BaseModel):
    """Закладки разметки ударов и защиты по видео: время — секунды записи."""

    run_id: UUID
    video_s: float
    halves: list[list[float]]
    side_map: dict[str, Literal['home', 'away']]
    board_final: dict[Literal['left', 'right'], int] | None
    board_goals: list[MomentGoal]
    replays: list[list[float]]
    shots: list[MomentShot]
    interceptions: list[MomentAction]
    on_screen: list[MomentPresence] = []


class ScoreboardGoal(BaseModel):
    side: Literal['left', 'right']
    period: int
    elapsed_s: float


class PublicScoreboard(BaseModel):
    """Голы с табло трансляции: стороны — плашки слева и справа, не команды протокола."""

    overlay: str
    final: dict[Literal['left', 'right'], int]
    goals: list[ScoreboardGoal]


class PublicAnalysis(BaseModel):
    match_id: UUID
    run_id: UUID
    pitch: dict[str, Any]
    teams: dict[str, TeamSnapshot]
    side_map: dict[str, Literal['home', 'away']]
    primary_period_key: str
    video_s: float
    processed_s: float
    partial: bool
    periods: list[dict[str, Any]]
    players: list[PublicPlayer]
    scoreboard: PublicScoreboard | None = None


class UnderstandingReviewUpdate(Mutation):
    event_id: str = Field(min_length=1, max_length=100, pattern=r'^[A-Za-z0-9_-]+$')
    decision: Literal['accepted', 'corrected', 'rejected']
    correction: dict[str, Any] | None = None
    reason: str = Field(default='', max_length=500)


class UnderstandingView(BaseModel):
    run_id: UUID
    match_id: UUID
    source_run_id: UUID | None
    status: Literal['review', 'confirmed']
    revision: int
    understanding: dict[str, Any] | None
    reviews: dict[str, Any]
    side_map_verified: bool
    identity_suggestions: list[dict[str, Any]]
    effective_events: list[dict[str, Any]]
    verified_summary: list[dict[str, Any]]
    history: list[dict[str, Any]]


class VideoTaskView(BaseModel):
    id: UUID
    status: Literal['queued', 'processing', 'ready', 'failed']
    run_id: UUID | None
    error: str | None


class VideoQueueView(BaseModel):
    enabled: bool
    max_bytes: int
    task: VideoTaskView | None
