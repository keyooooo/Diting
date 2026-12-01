import base64
import hashlib
import hmac
import logging
import os
import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from threading import Lock

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import SessionLocal
from app.infrastructure.cache import cache
from app.models import User

logger = logging.getLogger(__name__)

_settings = get_settings()
SECRET_KEY = _settings.jwt_secret_key
ALGORITHM = _settings.jwt_algorithm
ACCESS_TOKEN_EXPIRE_MINUTES = _settings.jwt_expire_minutes
ADMIN_INVITE_CODE = _settings.admin_invite_code
PBKDF2_ROUNDS = _settings.password_pbkdf2_rounds

# Dummy hash for timing blinding — prevents username enumeration via timing side-channel.
# Generated once at module load with the same round count as real password hashes.
_DUMMY_SALT = base64.b64encode(os.urandom(16)).decode("ascii")
_DUMMY_DIGEST = base64.b64encode(os.urandom(32)).decode("ascii")
_DUMMY_HASH = f"pbkdf2_sha256${PBKDF2_ROUNDS}${_DUMMY_SALT}${_DUMMY_DIGEST}"

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class RateLimiter:
    """Redis-backed fixed-window rate limiter with in-memory sliding-window fallback."""

    def __init__(
        self,
        max_attempts: int,
        window_seconds: int,
        key_prefix: str = "rate_limit",
        max_local_keys: int = 10_000,
    ) -> None:
        self._max = max_attempts
        self._window = window_seconds
        self._key_prefix = key_prefix
        self._max_local_keys = max_local_keys
        self._attempts: dict[str, list[float]] = defaultdict(list)
        self._lock = Lock()
        self._last_prune = time.time()

    def _prune_expired_locked(self, now: float) -> None:
        cutoff = now - self._window
        stale_keys = []
        for k, timestamps in self._attempts.items():
            fresh = [t for t in timestamps if t > cutoff]
            if fresh:
                self._attempts[k] = fresh
            else:
                stale_keys.append(k)
        for k in stale_keys:
            del self._attempts[k]
        self._last_prune = now

    def _is_limited_redis(self, key: str) -> bool | None:
        try:
            client = cache._get_client()
            redis_key = cache._key(f"{self._key_prefix}:{key}")
            count = client.incr(redis_key)
            if count == 1:
                client.expire(redis_key, self._window)
            else:
                ttl = client.ttl(redis_key)
                if isinstance(ttl, int) and ttl < 0:
                    client.expire(redis_key, self._window)
            return int(count) > self._max
        except Exception as exc:
            logger.warning("Redis rate limiter unavailable, falling back to in-memory: %s", exc)
            return None

    def is_limited(self, key: str) -> bool:
        redis_result = self._is_limited_redis(key)
        if redis_result is not None:
            return redis_result

        now = time.time()
        with self._lock:
            if (now - self._last_prune) >= self._window or len(self._attempts) > self._max_local_keys:
                self._prune_expired_locked(now)

            cutoff = now - self._window
            recent = [t for t in self._attempts[key] if t > cutoff]
            if len(recent) >= self._max:
                self._attempts[key] = recent
                return True
            recent.append(now)
            self._attempts[key] = recent
            return False


login_limiter = RateLimiter(max_attempts=5, window_seconds=900)  # 5 次 / 15 分钟


def check_login_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    if login_limiter.is_limited(client_ip):
        raise HTTPException(status_code=429, detail="登录尝试过于频繁，请 15 分钟后再试")


def verify_password(plain_password: str, password_hash: str) -> bool:
    if not plain_password or not password_hash:
        return False

    # New format: pbkdf2_sha256$<rounds>$<salt_b64>$<digest_b64>
    if password_hash.startswith("pbkdf2_sha256$"):
        try:
            _, rounds, salt_b64, digest_b64 = password_hash.split("$", 3)
            salt = base64.b64decode(salt_b64.encode("ascii"))
            expected = base64.b64decode(digest_b64.encode("ascii"))
            calculated = hashlib.pbkdf2_hmac(
                "sha256",
                plain_password.encode("utf-8"),
                salt,
                int(rounds),
            )
            return hmac.compare_digest(calculated, expected)
        except Exception:
            return False

    # Backward compatibility for legacy passlib/bcrypt hashes.
    if password_hash.startswith("$2") or password_hash.startswith("$bcrypt"):
        try:
            from passlib.context import CryptContext

            legacy_context = CryptContext(schemes=["bcrypt_sha256", "bcrypt"], deprecated="auto")
            return legacy_context.verify(plain_password, password_hash)
        except Exception:
            return False

    return False


def get_password_hash(password: str) -> str:
    if not password:
        raise ValueError("password is required")

    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ROUNDS,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt_b64}${digest_b64}"


def create_access_token(username: str, role: str) -> str:
    expire = datetime.now(UTC) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": username,
        "role": role,
        "exp": expire,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def authenticate_user(db: Session, username: str, password: str) -> User | None:
    user = db.query(User).filter(User.username == username).first()
    if not user:
        # Run dummy pbkdf2 to blind timing — prevents username enumeration
        verify_password(password, _DUMMY_HASH)
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="无效或过期的认证令牌",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise credentials_exception
    except JWTError as err:
        raise credentials_exception from err

    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise credentials_exception
    return user


def require_admin(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="管理员权限不足")
    return current_user


def resolve_role(requested_role: str | None, admin_code: str | None) -> str:
    role = (requested_role or "user").strip().lower()
    if role != "admin":
        return "user"
    if ADMIN_INVITE_CODE and admin_code == ADMIN_INVITE_CODE:
        return "admin"
    raise HTTPException(status_code=403, detail="管理员邀请码错误")
