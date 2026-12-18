"""Classical motion detection: detectors, zones and tracking."""

from pisurveil.detection import methods as _methods  # noqa: F401  (registers detectors)
from pisurveil.detection.base import MotionDetector, MotionResult, available, create, register
from pisurveil.detection.tracker import CentroidTracker, Track
from pisurveil.detection.zones import PrivacyMask, Zone, ZoneSet

__all__ = [
    "CentroidTracker",
    "MotionDetector",
    "MotionResult",
    "PrivacyMask",
    "Track",
    "Zone",
    "ZoneSet",
    "available",
    "create",
    "register",
]
