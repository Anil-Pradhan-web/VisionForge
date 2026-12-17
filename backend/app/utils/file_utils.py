# backend/app/utils/file_utils.py
"""Safe file-upload handling and path-boundary guards for inspection and golden images."""
from __future__ import annotations

import asyncio
import os
import re
import uuid
from pathlib import Path

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.config import get_settings

DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MB
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class UploadValidationError(Exception):
    """Raised when an uploaded file or target path violates security or format bounds."""

    def __init__(self, detail: str, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def validate_image_extension(filename: str | None, allowed_extensions: set[str]) -> bool:
    """Return True only if the filename has one of the allowed extensions."""
    if not filename:
        return False
    ext = os.path.splitext(filename)[1].lower()
    return ext in {e.lower() for e in allowed_extensions}


def _safe_extension(filename: str | None, allowed_extensions: set[str] | None = None, fallback: str = ".jpg") -> str:
    """Extract a whitelisted, lowercased extension from the original filename."""
    allowed = {e.lower() for e in (allowed_extensions or {".jpg", ".jpeg", ".png"})}
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in allowed:
        return fallback
    return ".jpg" if ext == ".jpeg" else ext


def sanitize_slug(raw: str, field_name: str = "identifier") -> str:
    """Validate that a user-supplied code/identifier cannot traverse paths."""
    cleaned = (raw or "").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise UploadValidationError(f"Invalid {field_name}: path characters are not permitted", status_code=400)
    if not _SAFE_SLUG_RE.match(cleaned):
        raise UploadValidationError(
            f"Invalid {field_name}: use 1-100 alphanumeric, '.', '-', or '_' characters",
            status_code=400,
        )
    return cleaned


def resolve_safe_subpath(base_dir: str | Path, relative_path: str) -> Path:
    """Resolve relative_path strictly inside base_dir, rejecting traversal or absolute paths."""
    if not relative_path:
        raise UploadValidationError("Empty path is not allowed", status_code=400)
    base = Path(base_dir).resolve()
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise UploadValidationError("Path traversal detected", status_code=400)
    target = (base / rel).resolve()
    if target == base or not target.is_relative_to(base):
        raise UploadValidationError("Path escapes allowed directory", status_code=400)
    return target


def resolve_contained_path(base_dir: str | Path, candidate: str | Path) -> Path:
    """Resolve an existing or relative path and verify it stays strictly within base_dir."""
    base = Path(base_dir).resolve()
    cand_path = Path(candidate)
    if ".." in cand_path.parts:
        raise UploadValidationError("Path traversal detected", status_code=400)
    if cand_path.is_absolute():
        target = cand_path.resolve()
    else:
        direct = cand_path.resolve()
        target = direct if direct.is_relative_to(base) else (base / cand_path).resolve()
    if target == base or not target.is_relative_to(base):
        raise UploadValidationError("Path escapes allowed directory", status_code=400)
    return target


def detect_image_magic(header: bytes) -> str | None:
    """Identify JPEG, PNG, or WebP from leading magic bytes."""
    if header.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return ".webp"
    return None


def _verify_image_file_sync(path: str, allowed_formats: set[str], max_pixels: int) -> None:
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(path) as img:
            fmt = (img.format or "").upper()
            if fmt not in allowed_formats:
                raise UploadValidationError(f"Unsupported decoded image format '{fmt}'", status_code=400)
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > max_pixels:
                raise UploadValidationError(
                    f"Image pixel count ({w}x{h}) exceeds maximum allowed ({max_pixels} pixels)",
                    status_code=413,
                )
            img.verify()
    except UploadValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadValidationError(f"Image exceeds decompression bomb pixel limit: {exc}", status_code=413) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadValidationError(f"Corrupted or invalid image content: {exc}", status_code=400) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


async def save_upload_file(
    upload_file: UploadFile,
    dest_dir: str,
    *,
    max_bytes: int | None = None,
    allowed_extensions: set[str] | None = None,
    max_pixels: int | None = None,
) -> str:
    """
    Validate and persist an uploaded image under dest_dir with a randomized filename.
    Enforces extension whitelist, streaming size limit, magic bytes, and PIL integrity.
    """
    settings = get_settings()
    allowed = {e.lower() for e in (allowed_extensions or {".jpg", ".jpeg", ".png"})}
    if not validate_image_extension(upload_file.filename, allowed):
        raise UploadValidationError(
            f"Unsupported file type: {upload_file.filename}. Allowed: {sorted(allowed)}",
            status_code=400,
        )

    byte_limit = max_bytes if max_bytes is not None else settings.MAX_UPLOAD_SIZE_BYTES
    pixel_limit = max_pixels if max_pixels is not None else settings.MAX_IMAGE_PIXELS

    os.makedirs(dest_dir, exist_ok=True)
    ext = _safe_extension(upload_file.filename, allowed_extensions=allowed)
    saved_path = os.path.join(dest_dir, f"{uuid.uuid4().hex}{ext}")

    total_bytes = 0
    first_chunk_checked = False
    allowed_magic_exts = {".jpg" if e == ".jpeg" else e for e in allowed}
    magic_to_pil = {".jpg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
    allowed_pil_formats = {magic_to_pil[e] for e in allowed_magic_exts if e in magic_to_pil}

    try:
        with open(saved_path, "wb") as out:
            while chunk := await upload_file.read(DEFAULT_CHUNK_SIZE):
                if not first_chunk_checked:
                    first_chunk_checked = True
                    detected_ext = detect_image_magic(chunk[:16])
                    if detected_ext is None or detected_ext not in allowed_magic_exts:
                        raise UploadValidationError(
                            "File content signature does not match an allowed image format",
                            status_code=400,
                        )
                total_bytes += len(chunk)
                if total_bytes > byte_limit:
                    raise UploadValidationError(
                        f"Uploaded image exceeds max size limit ({byte_limit // (1024 * 1024)} MB)",
                        status_code=413,
                    )
                await asyncio.to_thread(out.write, chunk)

        if total_bytes == 0:
            raise UploadValidationError("Uploaded file is empty", status_code=400)

        await asyncio.to_thread(_verify_image_file_sync, saved_path, allowed_pil_formats, pixel_limit)
    except Exception:
        if os.path.exists(saved_path):
            try:
                os.unlink(saved_path)
            except OSError:
                pass
        raise

    return saved_path
