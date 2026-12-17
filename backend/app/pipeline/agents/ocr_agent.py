# backend/app/pipeline/agents/ocr_agent.py
"""
OCR Evidence Agent (Disha, W3 D2).

Per VisionForge.md Section 4 Stage 5a & Section 2:
  - Unified engine: EasyOCR (local, CPU/GPU capable).
  - Inspects text ROIs (serial numbers, part numbers, batch IDs).
  - Compares extracted text from inspection ROI against golden ROI or expected text.
  - Generates character-level diff analysis and similarity metrics.
  - Never fabricates text or confidence on failure; adheres to BaseAgent contract.
"""
from __future__ import annotations

import asyncio
import difflib
import logging
import re
import threading
from typing import Any

import cv2
import numpy as np

from app.pipeline.agents.base_agent import AgentResult, BaseAgent
from app.shared.evidence_store import AgentType
from app.utils.image_utils import ImageSource, load_cv_image

logger = logging.getLogger("app.pipeline.agents.ocr")

DEFAULT_OCR_THRESHOLD = 0.85

_EASYOCR_READER_CACHE: dict[tuple[str, ...], Any] = {}
_EASYOCR_CACHE_LOCK = threading.Lock()


def normalize_text(text: str) -> str:
    """Normalize text for consistent comparison (uppercase, trimmed, normalized whitespace)."""
    if not text:
        return ""
    # Strip control characters, normalize whitespace
    cleaned = re.sub(r"\s+", " ", text.strip().upper())
    return cleaned


def find_character_mismatches(expected: str, actual: str) -> list[dict[str, Any]]:
    """
    Identify character-level differences between expected and actual text
    using difflib.SequenceMatcher.
    """
    matcher = difflib.SequenceMatcher(None, expected, actual)
    mismatches: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        mismatches.append(
            {
                "type": tag,  # 'replace', 'delete', 'insert'
                "expected_pos": (i1, i2),
                "actual_pos": (j1, j2),
                "expected_char": expected[i1:i2],
                "actual_char": actual[j1:j2],
            }
        )
    return mismatches


class OCRAgent(BaseAgent):
    """
    Specialized evidence agent for textual components (serial numbers,
    part codes, MAC addresses, QC text).
    """

    agent_type = AgentType.OCR
    detector_name = "ocr_agent"

    def __init__(
        self,
        default_threshold: float = DEFAULT_OCR_THRESHOLD,
        languages: list[str] | None = None,
        detector_name: str | None = None,
        reader: Any = None,
    ) -> None:
        super().__init__(detector_name=detector_name)
        self.default_threshold = default_threshold
        self.languages = languages or ["en"]
        self._easyocr_reader = reader
        self._engine_initialized = False
        self._reader_lock = threading.Lock()

    def _init_engines_if_needed(self) -> None:
        """Thread-safe lazy initialization and process cache for EasyOCR."""
        if self._engine_initialized:
            return

        cache_key = tuple(self.languages)
        with _EASYOCR_CACHE_LOCK:
            if self._engine_initialized:
                return
            if self._easyocr_reader is None:
                if cache_key in _EASYOCR_READER_CACHE:
                    self._easyocr_reader = _EASYOCR_READER_CACHE[cache_key]
                else:
                    try:
                        import easyocr  # type: ignore

                        self._easyocr_reader = easyocr.Reader(self.languages, gpu=False)
                        _EASYOCR_READER_CACHE[cache_key] = self._easyocr_reader
                        logger.info("EasyOCR engine initialized successfully")
                    except Exception as exc:
                        logger.debug("EasyOCR not available or failed to load: %s", exc)
                        self._easyocr_reader = None
            self._engine_initialized = True

    def _extract_with_easyocr(self, img: np.ndarray) -> tuple[str, float]:
        """Extract text and confidence using EasyOCR.

        Uses automatic contrast adjustment + low contrast threshold so faint
        stamped/baked serials on hardware are detected more reliably.
        """
        if self._easyocr_reader is None:
            raise RuntimeError("EasyOCR not initialized")

        with self._reader_lock:
            # EasyOCR accepts RGB or BGR numpy array; enable auto-contrast for faint text
            try:
                results = self._easyocr_reader.readtext(img, adjust_contrast=0.7, contrast_ths=0.1, paragraph=False)
            except TypeError:
                # Fallback for readers/mocks that don't support contrast kwargs (e.g. test mocks)
                results = self._easyocr_reader.readtext(img)

            if not results:
                # Retry raw if contrast enhancement suppresses text (e.g., already high-contrast)
                try:
                    results = self._easyocr_reader.readtext(img, adjust_contrast=0.0, contrast_ths=0.3, paragraph=False)
                except TypeError:
                    results = self._easyocr_reader.readtext(img)
        if not results:
            return "", 0.0

        texts = []
        confs = []
        for res in results:
            # Format: (bbox, text, prob)
            if len(res) >= 3:
                texts.append(str(res[1]))
                confs.append(float(res[2]))
            elif len(res) == 2:
                texts.append(str(res[1]))
                confs.append(1.0)

        combined_text = " ".join(texts).strip()
        avg_conf = float(np.mean(confs)) if confs else 0.0
        return combined_text, avg_conf

    def extract_text(self, img: np.ndarray) -> tuple[str, float, str]:
        """
        Extract text from an image crop using EasyOCR.
        Returns: (extracted_text, confidence, engine_used)
        """
        self._init_engines_if_needed()

        if self._easyocr_reader is not None:
            try:
                text, conf = self._extract_with_easyocr(img)
                return text, conf, "easyocr"
            except Exception as exc:
                logger.warning("EasyOCR extraction failed: %s", exc)
                raise RuntimeError(f"OCR extraction failed: {exc}") from exc

        raise RuntimeError("No OCR engine available or extraction attempt failed")


    @staticmethod
    def _preprocess_crop(img: np.ndarray) -> np.ndarray:
        """Preprocess crop for enhanced OCR readability.

        Improves EasyOCR accuracy on low-contrast / noisy hardware crops:
        1. Convert RGBA -> BGR.
        2. Convert to grayscale.
        3. Adaptive contrast normalization (CLAHE) to lift stamped text.
        """
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        if img.ndim == 2:
            gray = img
        elif img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            return img

        # CLAHE boosts local contrast of printed/stamped serials on PCB/build materials
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    async def _analyze(
        self,
        golden_roi: ImageSource,
        inspection_roi: ImageSource,
        roi_data: dict[str, Any],
    ) -> AgentResult:
        """
        Analyze text ROI by extracting text from the inspection ROI and
        comparing against golden ROI or expected text from checkpoints.
        """
        roi_id = str(roi_data.get("roi_id") or roi_data.get("id") or "ocr_roi")
        threshold = float(roi_data.get("threshold") or self.default_threshold)

        # 1. Load & preprocess images off the event loop
        try:
            golden_cv, inspection_cv = await asyncio.to_thread(
                lambda: (load_cv_image(golden_roi), load_cv_image(inspection_roi))
            )
        except Exception as exc:
            return AgentResult(
                agent_type=self.agent_type,
                detector_name=self.detector_name,
                roi_id=roi_id,
                confidence=0.0,
                has_defect=True,
                evidence={"error": f"Failed to load ROI image: {exc}"},
                explanation=f"Image load failure on ROI {roi_id}: {exc}",
                failed=True,
                failure_reason=str(exc),
            )

        gh, gw = golden_cv.shape[:2]
        ih, iw = inspection_cv.shape[:2]
        if gh == 0 or gw == 0 or ih == 0 or iw == 0:
            return AgentResult(
                agent_type=self.agent_type,
                detector_name=self.detector_name,
                roi_id=roi_id,
                confidence=0.0,
                has_defect=True,
                evidence={"error": "Crop has zero dimensions"},
                explanation="Crop has zero dimensions",
                failed=True,
                failure_reason="Crop has zero dimensions",
            )

        # 2. Determine expected text
        # Check roi_data for checkpoints or explicit expected_text
        expected_text = ""
        checkpoints = roi_data.get("checkpoints") or []
        for cp in checkpoints:
            if isinstance(cp, dict):
                val = cp.get("expected_value") or cp.get("expectedValue")
                if val:
                    expected_text = str(val)
                    break

        if not expected_text:
            expected_text = str(roi_data.get("expected_text") or roi_data.get("expectedText") or "")

        # 3. Perform OCR Extraction
        golden_cv_pre, inspection_cv_pre = await asyncio.to_thread(
            lambda: (self._preprocess_crop(golden_cv), self._preprocess_crop(inspection_cv))
        )

        # Extract inspection text in worker thread
        try:
            actual_text, actual_conf, engine_used = await asyncio.to_thread(
                self.extract_text, inspection_cv_pre
            )
        except Exception as exc:
            logger.error("OCR extraction failed on inspection crop: %s", exc)
            return AgentResult(
                agent_type=self.agent_type,
                detector_name=self.detector_name,
                roi_id=roi_id,
                confidence=0.0,
                has_defect=True,
                evidence={"error": str(exc)},
                explanation=f"OCR extraction failed on inspection sample: {exc}",
                failed=True,
                failure_reason=str(exc),
            )

        # If expected text was not in metadata, extract it from golden crop in worker thread
        golden_extracted = ""
        if not expected_text:
            try:
                golden_extracted, _g_conf, _ = await asyncio.to_thread(
                    self.extract_text, golden_cv_pre
                )
                expected_text = golden_extracted
            except Exception as exc:
                logger.warning("Could not extract text from golden crop: %s", exc)

        # 4. Compare Normalized Strings
        norm_expected = normalize_text(expected_text)
        norm_actual = normalize_text(actual_text)

        if not norm_expected and not norm_actual:
            # Both images have no readable text — inconclusive, not confirmed tampering
            similarity = 0.5
            has_defect = False
            no_text_detected = True
            explanation = (
                f"INCONCLUSIVE on {roi_id}: No text detected in either golden or inspection crop. "
                f"OCR cannot verify serial/part markings — manual inspection recommended."
            )
            mismatches: list[dict[str, Any]] = []
        elif not norm_expected or not norm_actual:
            # One has text, one does not -> defect
            similarity = 0.0
            has_defect = True
            no_text_detected = False
            explanation = (
                f"Text absence mismatch on {roi_id}: expected '{norm_expected}', "
                f"extracted '{norm_actual}'"
            )
            mismatches = find_character_mismatches(norm_expected, norm_actual)
        else:
            no_text_detected = False
            matcher = difflib.SequenceMatcher(None, norm_expected, norm_actual)
            similarity = float(matcher.ratio())
            has_defect = similarity < threshold
            mismatches = find_character_mismatches(norm_expected, norm_actual)

            if has_defect:
                explanation = (
                    f"Text mismatch on {roi_id}: expected '{norm_expected}', "
                    f"extracted '{norm_actual}' (text match is {similarity:.1%}, required standard is {threshold:.1%})"
                )
            else:
                explanation = (
                    f"Text verified on {roi_id}: '{norm_actual}' matches expected '{norm_expected}' "
                    f"(text match is {similarity:.1%})"
                )

        # Standardize confidence
        # When defect detected, confidence in the defect finding is high when similarity is low.
        # When matching, confidence reflects both OCR extraction quality and text similarity.
        if no_text_detected:
            # Inconclusive: we cannot verify text, so confidence in the finding is LOW
            result_confidence = 0.2
        elif has_defect:
            result_confidence = max(0.6, min(1.0, 1.0 - similarity))
        else:
            result_confidence = max(0.0, min(1.0, (similarity + actual_conf) / 2.0 if actual_conf > 0 else similarity))

        evidence = {
            "expected_text": expected_text,
            "extracted_text": actual_text,
            "normalized_expected": norm_expected,
            "normalized_extracted": norm_actual,
            "similarity": round(similarity, 4),
            "threshold": round(threshold, 4),
            "match_status": "no_text_detected" if no_text_detected else ("mismatch" if has_defect else "match"),
            "mismatches": mismatches,
            "ocr_confidence": round(actual_conf, 3),
            "engine_used": engine_used,
            "inconclusive": no_text_detected,
        }

        return AgentResult(
            agent_type=self.agent_type,
            detector_name=self.detector_name,
            roi_id=roi_id,
            confidence=round(result_confidence, 3),
            has_defect=has_defect,
            evidence=evidence,
            explanation=explanation,
            raw_output={"extracted_raw": actual_text, "engine": engine_used},
        )
