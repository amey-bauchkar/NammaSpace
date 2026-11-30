# Studio phone capture QR fix

30 November 2026

The QR link reached the HTTPS phone listener. That listener returned 404 for
the shared component stylesheet, which normally hides inactive panels and
imports the theme colors. At a 390 × 844 mobile viewport, the pairing, camera
and status panels all rendered at once. The camera and status panels covered
the pairing controls.

The phone listener now serves the two existing theme stylesheets and the
capture page's alternate icon from its explicit asset list. The capture page
also hides inactive panels and supplies basic colors in its inline stylesheet
so the pairing screen stays usable when the shared CSS is unavailable.

## Verification

- Windows, Intel Core i7-13620H, NVIDIA GeForce RTX 4050 Laptop GPU. The tests
  did not require CUDA.
- `python -m pytest -q -rs tests/test_phone_capture.py tests/test_polycam_bridge.py`
  passed 17 tests, with zero skips. This includes the HTTPS asset routes,
  pairing, video upload and Polycam import.
- `node --test web/tests/capture_logic.test.js web/tests/capture_coverage.test.js`
  passed 10 tests, with zero skips.
- Headless Edge with a 390 × 844 mobile viewport and an isolated HTTPS listener
  reproduced the original panel overlap. Three checks passed after the fix.
  The QR link showed only the pairing screen and its two buttons were tappable.
  Pairing opened a visible, playing synthetic camera feed. Blocking the shared
  stylesheet still left the pairing screen visible.
- Physical QR scanning, mobile Safari camera permission, and the actual phone
  to computer Wi-Fi and certificate flow were not checked because a phone was
  unavailable. The browser and integration checks used temporary projects.
