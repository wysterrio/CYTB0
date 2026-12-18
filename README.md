# CYTB — MP3 Converter & Track Analysis

Flask + FFmpeg service that converts uploaded audio/video files or direct public media-file URLs to MP3 at 320 kbps, then estimates BPM and musical key.

## Supported inputs
- Uploads: MP4, MOV, MKV, WebM, AVI, M4V, MP3, WAV, M4A, AAC, OGG, FLAC.
- Direct public HTTP(S) media-file URLs with a supported extension or recognized media Content-Type.

YouTube watch-page URLs are not supported by this URL mode. Use direct media URLs only for content you are authorized to download and convert.

## Analysis approach
- BPM: harmonic/percussive separation, onset-strength envelope, tempogram/autocorrelation, dynamic beat tracking and PLP pulse estimates across multiple 45-second windows. The service reports a primary tempo, stability/confidence heuristics and a half-time/double-time alternative when relevant.
- Key: harmonic component, tuning estimation, CQT + CENS chroma, temporal median filtering, and correlation against Krumhansl-Schmuckler and Temperley major/minor profiles. Includes Camelot notation and an alternative key when candidates are close.
- Up to 8 minutes are sampled across the track. Confidence labels are heuristic agreement scores, not calibrated probabilities.

## Deploy
Deploy on Render using the included Dockerfile. The image installs FFmpeg and Python dependencies.

## Limits and cleanup
Maximum input size: 500 MB. Conversion timeout: 30 minutes. Analysis timeout: 5 minutes. Very short, noisy, rhythmically ambiguous or harmonically complex audio may produce low-confidence or unavailable estimates. Temporary job files are removed after the response closes.
