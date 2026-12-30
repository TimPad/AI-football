from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    database_url: str = Field(repr=False)
    allowed_origin: str = 'http://127.0.0.1:8000'
    secure_cookies: bool = False
    session_hours: int = 12
    attachment_root: Path = Path('data/service/attachments')
    analysis_video_enabled: bool = False
    analysis_video_limit: int = Field(default=4 * 1024**3, gt=0)
    analysis_video_models: Path = Path('models')
    analysis_review_video_root: Path | None = None
    analysis_video_tracker: Literal['identity', 'arc-gta', 'bytetrack', 'auto'] = 'identity'
    analysis_ball_model: str | None = None
    analysis_scoreboard: Path | None = None
    analysis_goal_ball_model: str | None = None
    analysis_video_action_ledger: bool = True
    analysis_zip_limit: int = 100 * 1024 * 1024
    analysis_unpacked_limit: int = 300 * 1024 * 1024
    analysis_file_limit: int = 2048
    analysis_json_limit: int = 64 * 1024 * 1024
    analysis_thumb_limit: int = 2 * 1024 * 1024
    yandex_address_enabled: bool = False
    yandex_suggest_key: str = Field(default='', repr=False)
    yandex_geocoder_key: str = Field(default='', repr=False)
    address_signing_secret: str = Field(default='', repr=False)
    captain_mail_key: str = Field(default='', repr=False)
    captain_smtp_host: str = ''
    captain_smtp_port: int = 587
    captain_smtp_user: str = Field(default='', repr=False)
    captain_smtp_password: str = Field(default='', repr=False)
    captain_mail_from: str = ''
