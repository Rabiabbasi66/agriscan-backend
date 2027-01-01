from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import AliasChoices, Field
from functools import lru_cache
from typing import List
import json


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # App
    APP_NAME: str = "AgriScan 3D API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    # Deployment environment: "development" | "production". Anything other
    # than "development" is treated as production for security decisions.
    ENV: str = "development"

    @property
    def is_production(self) -> bool:
        return self.ENV.lower() != "development"

    # Optional remote classifier endpoint (Cloud Run etc.). When unset the
    # backend uses the locally loaded weights in models/best.pt.
    CLASSIFIER_API_URL: str = ""
    # Server-side secret forwarded to the remote classifier. NEVER expose to
    # the browser bundle.
    CLASSIFIER_API_KEY: str = ""

    # Domain routers (fields, uploads, results, notifications) are not used by
    # the current frontend. They are owner-scoped, but remain disabled by
    # default and are NOT mounted unless explicitly enabled.
    ENABLE_DOMAIN_ROUTERS: bool = False

    # Comma-separated string (ALLOWED_ORIGINS=a,b,c). Parsed lazily by the
    # allowed_origins property — a plain str avoids pydantic-settings'
    # JSON-only decoding for list fields.
    ALLOWED_ORIGINS: str = ""

    # Extra CORS origins matched by regex (e.g. preview deploy URLs).
    # Empty string = match nothing. WARNING: this is used with
    # allow_credentials=True, so a broad pattern trusts every matching
    # origin with cookies/tokens — keep it narrow or empty.
    CORS_ORIGIN_REGEX: str = ""

    @property
    def allowed_origins(self) -> List[str]:
        raw = self.ALLOWED_ORIGINS.strip()
        env_origins: List[str] = []
        if raw.startswith("["):
            # JSON list form (legacy .env style)
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    env_origins = [str(o).strip() for o in parsed if str(o).strip()]
            except json.JSONDecodeError:
                env_origins = []
        else:
            env_origins = [o.strip() for o in raw.split(",") if o.strip()]
        if env_origins:
            return env_origins
        if self.is_production:
            # Production with no explicit origins: deny cross-origin browser
            # calls rather than silently trusting localhost.
            return []
        return [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8443",
            "http://127.0.0.1:8443",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "https://agriscan-3d.netlify.app",
            "https://agriscan-3d.vercel.app",
        ]

    # Upload security: maximum accepted image size in bytes (10 MB default).
    MAX_UPLOAD_SIZE: int = 10_485_760  # 10 MB — predict is the only consumer
    # Maximum accepted body size for non-upload API requests (JSON/form).
    MAX_JSON_BODY_SIZE: int = 1_048_576  # 1 MB

    # Rate limits (per client IP, sliding window). State is in-process; see
    # app/utils/ratelimit.py for the multi-worker limitation.
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    LOGIN_RATE_LIMIT: int = 5
    REGISTER_RATE_LIMIT: int = 5
    REFRESH_RATE_LIMIT: int = 30
    LOGOUT_RATE_LIMIT: int = 20
    CHANGE_PASSWORD_RATE_LIMIT: int = 5
    PREDICT_RATE_LIMIT: int = 10

    # Number of trusted reverse-proxy hops in front of the app. 0 (default)
    # ignores X-Forwarded-For and uses the direct peer address. Set it only
    # when the app really runs behind that many proxies (e.g. 1 on Modal), so
    # clients cannot spoof their IP with a forwarded header.
    TRUSTED_PROXY_HOPS: int = Field(default=0, ge=0, le=10)

    # MongoDB (Local Compass)
    # MONGODB_URI / MONGODB_DB_NAME are read from the environment or the local
    # .env file. Never hardcode real credentials here — set them in .env only.
    # The legacy MONGODB_URL variable name is accepted as an alias.
    MONGODB_URI: str = Field(
        default="mongodb://localhost:27017",
        validation_alias=AliasChoices("MONGODB_URI", "MONGODB_URL"),
    )
    MONGODB_DB_NAME: str = "agriscan"

    @property
    def mongodb_uri(self) -> str:
        return self.MONGODB_URI

    @property
    def mongodb_db_name(self) -> str:
        return self.MONGODB_DB_NAME

    # JWT — no default: the app refuses to boot without a strong secret.
    JWT_SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    # JWT_EXPIRE_MINUTES is the legacy .env name; both are accepted.
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default=30,
        validation_alias=AliasChoices("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "JWT_EXPIRE_MINUTES"),
    )
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # AWS S3 (Optional)
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_REGION: str = "ap-south-1"
    S3_BUCKET_NAME: str = "agriscan-uploads"
    S3_ENDPOINT_URL: str = ""

    # Redis / Celery. Docker Compose overrides these with the password-protected
    # redis service URL; local .env values should match the local Redis password.
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"

    # AI Model — trained PlantVillage classifier (38 classes). Paths are
    # resolved relative to backend/, independent of the shell CWD.
    YOLO_MODEL_PATH: str = "models/best.pt"
    # SHA-256 hex digests of the bundled artifacts. Defaults verify the
    # committed files so corrupted or swapped weights are refused out of the
    # box. Override after an approved retrain, or set to an empty string to
    # disable the check.
    MODEL_SHA256: str = "6acda9f6a9f64068e3703bfea83362c5edc5b2c19ce990950446fdfec135b759"
    PLANT_GATE_SHA256: str = "11fa19f2aea79bc960d680a13f82f22105982b325eb9e17a4a5e1a9f8245980a"
    DOMAIN_REFERENCE_SHA256: str = "ac25ef9888500f8db805ca8f314e5c738d48bf1c85e03f85ab8648c18c012cad"
    # Minimum top-1 confidence required to report a class; below it the API
    # returns detected=false instead of guessing a disease.
    YOLO_CONFIDENCE_THRESHOLD: float = 0.40
    YOLO_IOU_THRESHOLD: float = 0.45

    # Plant-domain validation. The ImageNet checkpoint already in the repo
    # scores "does this look like a plant at all"; the calibrated reference
    # (class centroids) scores "does this look like a supported leaf".
    PLANT_GATE_MODEL_PATH: str = "yolov8n-cls.pt"
    DOMAIN_REFERENCE_PATH: str = "models/domain_guard.npz"
    # ImageNet plant-class probability mass that accepts an image.
    # Calibrated on real non-plant photos: 97.5th percentile = 0.030.
    PLANT_SCORE_THRESHOLD: float = 0.03
    # Laplacian-variance floor; 0.5th percentile of held-out leaves = 15.2.
    BLUR_VARIANCE_THRESHOLD: float = 12.0

    # Firebase
    FCM_SERVER_KEY: str = ""

    # Email
    SMTP_HOST: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""
    # Sender address shown in outgoing mail (usually the same Gmail account).
    SMTP_FROM: str = ""
    # Public frontend origin used to build password-reset links.
    FRONTEND_BASE_URL: str = "http://localhost:3000"
    # Minutes a password-reset token stays valid.
    RESET_TOKEN_TTL_MINUTES: int = 30
    # Rate limits for the reset flow (per IP / per email, sliding window).
    FORGOT_PASSWORD_RATE_LIMIT: int = 10
    FORGOT_PASSWORD_EMAIL_LIMIT: int = 3
    RESET_PASSWORD_RATE_LIMIT: int = 10
    PASSWORD_RESET_WINDOW_SECONDS: int = 3600

    # ── RAG Disease Advisor (chat) ───────────────────────────────────────
    # The LLM and the embedding model share one Gemini API key. The key is
    # read from the environment only; never commit it or log it.
    LLM_PROVIDER: str = "gemini"
    LLM_API_KEY: str = ""
    LLM_MODEL: str = "gemini-3.8-flash"
    # Optional fallback model(s), comma-separated. They are tried in order when
    # LLM_MODEL has no quota left (429) or is unavailable (503).
    LLM_FALLBACK_MODEL: str = ""
    LLM_TIMEOUT_SECONDS: float = 40.0

    @property
    def llm_models(self) -> List[str]:
        """Ordered model list to try: LLM_MODEL, then LLM_FALLBACK_MODEL items."""
        candidates = [self.LLM_MODEL] + str(self.LLM_FALLBACK_MODEL or "").split(",")
        models: List[str] = []
        for name in candidates:
            name = name.strip()
            if name and name not in models:
                models.append(name)
        return models
    # Embedding model used for the kb_chunks collection. Changing the model or
    # the dimension needs a re-ingest and a matching Atlas vector index.
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIM: int = 768
    # Atlas Vector Search index name on kb_chunks (created by rag/create_index.py)
    RAG_VECTOR_INDEX: str = "vector_index"
    # How many knowledge chunks to give the model per answer
    RAG_TOP_K: int = 4
    # Chat request limits
    CHAT_MAX_MESSAGE_CHARS: int = 1000
    CHAT_MAX_HISTORY_TURNS: int = 6
    CHAT_RATE_LIMIT: int = 10

    # ── Error monitoring (Sentry) ─────────────────────────────────────────
    # Empty DSN disables Sentry entirely — safe default for dev/CI.
    SENTRY_DSN: str = ""
    # Defaults to ENV when empty; set e.g. "production"/"staging" explicitly.
    SENTRY_ENVIRONMENT: str = ""
    # Trace sampling is capped at 0.1 in code regardless of this value.
    SENTRY_TRACES_SAMPLE_RATE: float = 0.1

    # Uvicorn
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 4


@lru_cache()
def get_settings() -> Settings:
    s = Settings()
    if not s.JWT_SECRET_KEY or len(s.JWT_SECRET_KEY) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY is missing or shorter than 32 characters. "
            "Set a strong random secret in the environment before starting."
        )
    if s.JWT_ALGORITHM.upper() != "HS256":
        raise RuntimeError(
            "JWT_ALGORITHM must be HS256: token decoding is pinned to HS256."
        )
    return s


settings = get_settings()
