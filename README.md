# SEAT — Smart Ergonomic Assessment Tool

**Turn a short video of someone sitting into the exact chair dimensions that fit their body.**

SEAT is a computer-vision tool that analyses how a person sits — from a single
side-view video, no wearables or sensors — and outputs the personalised
ergonomic measurements their chair *should* have (seat height, seat depth,
backrest height, lumbar position, armrest height/width, and more).

It's built for **clinicians, furniture makers, and interior designers** who need
to build or recommend individualised, ergonomically-correct seating for a
specific person, rather than relying on one-size-fits-all averages.

> This project is covered by a **granted patent** (inventor: Vansh Pahwa).
> Proof-of-concept presented at **Lifeathon 2025** (Team RoboManipal, MIT MAHE).

---

## How it works

```
video ─▶ pick best frame ─▶ MediaPipe Pose (33 landmarks)
      ─▶ posture metrics ─▶ compare to ideal reference skeleton
      ─▶ real-world body measurements ─▶ personalised chair dimensions ─▶ report
```

1. **Best-frame selection** — the video is scanned frame-by-frame; a lightweight
   K-Means clusters the poses and picks the most stable, cleanest side-profile
   frame automatically (you can also pick a frame manually).
2. **Pose estimation** — MediaPipe Pose detects 33 body landmarks (shoulders,
   hips, knees, ankles, nose, etc.) with TensorFlow-Lite acceleration.
3. **Posture metrics** — spine/back angle (slouch), knee angle, and forward head
   lean are computed from joint geometry and compared against ergonomic targets.
4. **Dual-skeleton comparison** — the detected pose is shown side-by-side with a
   dynamically generated *ideal* seated posture for that body.
5. **Real-world measurements** — landmarks are scaled to centimetres using the
   user's height, giving torso, thigh, shin, upper-arm and shoulder measurements.
6. **Chair specification** — those measurements drive a rule-based ergonomic
   engine that outputs full chair dimensions, downloadable as JSON (for
   manufacturers) or a printable report.

## Features

- Video upload, automatic best-frame detection, and manual frame override
- Interactive skeleton visualisation (Plotly — zoom/pan to inspect posture)
- Back / knee / neck posture metrics with color-coded status
- Side-by-side "your posture vs. ideal" comparison
- Personalised chair dimensions: seat, backrest, lumbar, armrests, base, recline
- Downloadable chair-spec report (JSON) for custom furniture orders

## Tech stack

Python · MediaPipe Pose · OpenCV · NumPy · Plotly · Streamlit · (K-Means clustering, from scratch)

## Run it locally

```bash
python3 -m venv seat_env
source seat_env/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints, upload a short (~10–15s) side-view
video of someone seated, and generate the report.

## Roadmap

- Front + side dual-view capture for higher measurement accuracy
- Context tuning (age, occupation, daily usage hours, seating purpose)
- Upgrade path to HRNet + depth camera for clinical-grade precision

## License / IP

Source is published for **portfolio and demonstration** purposes. The underlying
method is protected by a granted patent — **all rights reserved**. Please don't
use it commercially without permission.
