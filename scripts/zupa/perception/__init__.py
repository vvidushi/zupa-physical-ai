
"""Small, deterministic perception pilot for the shared observation contract.

The pilot deliberately uses classical image geometry so it can run before a
trained checkpoint or external dataset is available.  It is a baseline for
the Progress Report 2 mask/landmark handoff, not a claim of final perception
accuracy.
"""

from zupa.perception.pipeline import detect_landmarks, perceive, segment_garment

__all__ = ["detect_landmarks", "perceive", "segment_garment"]
