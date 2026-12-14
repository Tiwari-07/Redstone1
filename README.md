# ISL Live Recognition

Real-time Indian Sign Language / hand recognition in the browser.

```
Webcam ─► MediaPipe HandLandmarker (browser, 2 hands, 21 pts each)
            │  126 floats: 2 hands × 21 landmarks × [x,y,z] (zero-padded)
            ▼  WebSocket  /ws/predict
        FastAPI ─► classifier ─► temporal smoother ─► {label, confidence, hands_detected}
            ▼
React UI: detected sign · sentence builder · Web Speech API (en-IN / hi-IN voices)
```

```
isl-recognition/
├─ backend/    FastAPI + WebSocket, classifier, collect_data.py, train_model.py, Dockerfile, tests
├─ frontend/   React + Vite + TypeScript + Tailwind
├─ render.yaml docker-compose.yml
```

> **Important – what works out of the box.** With no trained model the server uses a
> *rule-based fallback*: it counts extended fingers (numbers **0–10**) and recognises a few
> gestures (👍 YES, 🤙 CALL, ☝️-pinky I, 🤟 LOVE). It is a demo so everything works immediately.
> It is **not** an ISL alphabet recognizer. For real ISL signs, collect data and train (section 3).

Requirements: **Python 3.10+**, **Node 18+** (20/22 recommended), a webcam, an internet
connection on first load (the ~7 MB hand model is downloaded once from Google's MediaPipe storage and cached).

---

## 1. Run locally

Open **two terminals**.

### Terminal 1 – backend
```bash
cd isl-recognition/backend
python3 -m venv venv
source venv/bin/activate            # Windows PowerShell: venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                # Windows: copy .env.example .env
uvicorn app.main:app --reload --port 8000
```
Check: <http://localhost:8000/health> → `{"status":"ok","classifier":"rule-based-fallback"}`

### Terminal 2 – frontend
```bash
cd isl-recognition/frontend
npm install
cp .env.example .env.local          # Windows: copy .env.example .env.local
npm run dev
```
### Open the local link: **<http://localhost:5173>**

Click **Start Camera**, allow permission, and show a hand (try holding up 1, 2, 3… fingers).
The header dot turns green when the backend is connected.

> Camera access only works on **`http://localhost`** or **`https://`** pages. Opening the app via
> a LAN IP like `http://192.168.x.x:5173` will be blocked by the browser.

Backend tests: `cd backend && pytest -q`

---

## 2. Text-to-speech notes

* Uses the browser's `speechSynthesis`; voices come from your OS/browser. Indian English (`en-IN`)
  and Hindi (`hi-IN`) voices are listed first when installed. If none show up, install them
  (Windows: *Settings → Time & language → Speech → Add voices*; macOS: *System Settings → Accessibility → Spoken Content → System voice → Manage voices*; Android/Chrome uses Google voices).
* Voices load asynchronously; the app handles `voiceschanged` and polls as a fallback (Firefox/Safari).
* Browsers only allow speech after a user gesture. Clicking **Start Camera** / **Speak Aloud** unlocks it, so **Auto-speak** works afterwards.
* **Mute** silences everything, **Stop** cancels the current utterance.

---

## 3. Teach your own gestures (easiest: inside the app)

1. Start the camera. In the **Teach a gesture** box type the meaning (e.g. `HELLO`).
2. Hold the gesture in view and press **● Record**. After a 3-second countdown it captures ~80 frames
   — slowly move/rotate your hand a little and vary the distance so it learns variations.
3. Repeat for every gesture. You need **at least 2 gestures** (more is better; 80–200 samples each).
4. Press **Train model**. It trains in a few seconds and goes **live immediately** (no restart).
   The trained model is saved to `backend/models/isl_model.joblib` and reloaded on the next start.
5. When the sign is detected and held, its meaning is added to the sentence and (with Auto-speak) spoken.

Tips: teach a neutral gesture too (e.g. a relaxed open hand called `NONE`) so the model has something
to choose when you are not signing; use good lighting; record with the same hand(s) you will sign with.
Once a model is trained it **replaces** the built-in finger counter; **Use built-in** switches back.
Samples live in `backend/data/samples.csv` (delete a gesture with ✕).

> Public deployments: set `ENABLE_TEACH=false` on the backend so strangers cannot edit your model.

### Advanced: command line / ISL datasets
```bash
cd backend && source venv/bin/activate
pip install -r requirements-train.txt          # opencv + mediapipe (needs Python <= 3.12 on most platforms)
python collect_data.py --labels A B C 1 2 3 HELLO --samples 200   # SPACE record, N/P next/prev, Q quit
python train_model.py --data data/samples.csv --out models/isl_model.joblib
```
Same CSV format as the app (`label, f0..f125`), so both methods can be mixed. To import an image
dataset, run MediaPipe over each image and write the same 126-float rows.
Static signs are supported (single frame). Motion signs need a sequence model (extend `classifier.py`).

Tunables in `backend/.env`: `MIN_CONFIDENCE`, `SMOOTH_WINDOW`, `STABLE_FRAMES`, `ENABLE_TEACH`.

---

## 4. Deploy to a public HTTPS link

Deploy the **backend first** (you need its URL), then the frontend, then tell the backend the frontend URL.
Push this folder to a GitHub repo first:

```bash
cd isl-recognition
git init && git add . && git commit -m "ISL app"
# create an empty repo on github.com, then:
git remote add origin https://github.com/<you>/isl-recognition.git
git branch -M main && git push -u origin main
```
> If you trained a model and want it deployed, just commit `backend/models/isl_model.joblib` (it is not git-ignored).

### Step A – Backend on Render (free, supports WebSockets)
1. <https://render.com> → **New + → Blueprint** → connect your GitHub repo (it reads `render.yaml`).
   *(Or **New + → Web Service** → Runtime **Docker**, Dockerfile path `./backend/Dockerfile`, context `./backend`, health check `/health`.)*
2. Deploy. You get `https://isl-backend-xxxx.onrender.com`. Verify `…/health` returns ok.
3. Your WebSocket URL is the same host with `wss://`: **`wss://isl-backend-xxxx.onrender.com/ws/predict`**.

*Railway alternative:* New Project → Deploy from GitHub → set **Root Directory** `backend` (it detects the
Dockerfile) → Settings → Networking → **Generate Domain**. Use `wss://<domain>/ws/predict`.
*Free-tier note:* Render's free instances sleep after ~15 min idle; the first connection can take ~30–60 s
(the UI auto-reconnects). Use a paid instance for always-on.

### Step B – Frontend on Vercel (or Netlify)
**Vercel:** <https://vercel.com> → **Add New → Project** → import the repo →
* **Root Directory:** `frontend` (Framework: Vite, build `npm run build`, output `dist` – auto-detected)
* **Environment Variables:**
  * `VITE_WS_URL` = `wss://isl-backend-xxxx.onrender.com/ws/predict`
  * `VITE_API_URL` = `https://isl-backend-xxxx.onrender.com`
* Deploy → you get **`https://your-app.vercel.app`**.

**Netlify:** *Add new site → Import from Git* → Base directory `frontend`, build `npm run build`, publish `frontend/dist` (`netlify.toml` is included), add the same two env vars.

Env vars are baked in at build time – if you change them, **redeploy** the frontend.

### Step C – Allow the frontend origin on the backend
In Render → your service → **Environment** → set
`CORS_ORIGINS=https://your-app.vercel.app` (comma-separate multiple origins, no trailing slash) → save (auto-redeploys).

### Done
Open **`https://your-app.vercel.app`** in Chrome, Edge, Firefox or Safari, click **Start Camera**.
The page is HTTPS, so camera access works and the `wss://` socket is allowed (an `https` page cannot use `ws://`).

### Docker (self-host the backend anywhere)
```bash
docker compose up --build            # backend on http://localhost:8000
# or: cd backend && docker build -t isl-backend . && docker run -p 8000:8000 -e CORS_ORIGINS=https://your-app.vercel.app isl-backend
```
For a VPS, put it behind Caddy/Nginx with TLS so clients can use `wss://`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Camera access requires HTTPS or localhost" | Use `http://localhost:5173` or the deployed `https://` URL |
| Permission denied | Click the camera icon in the address bar → Allow → Start Camera |
| Backend: offline (red dot) | Backend not running / wrong `VITE_WS_URL`; on HTTPS it must be `wss://` |
| Socket connects then drops in production | `CORS_ORIGINS` doesn't match the frontend URL exactly |
| "Could not load the hand-tracking model" | No internet / blocked `storage.googleapis.com`; self-host via `VITE_HAND_MODEL_URL` |
| No Hindi/Indian voice | Install the OS voice pack, then reload |
| Safari is silent | Click a button first (Start Camera / Speak Aloud) so speech is unlocked |
