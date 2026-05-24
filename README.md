# Chan MR Scanner

Full-stack mean-reversion stock screener based on Ernest Chan's framework.

**Stack:** FastAPI · yfinance · React · Vite

---

## Local Development

### 1. Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

API will be at `http://localhost:8000`
Docs at `http://localhost:8000/docs`

### 2. Frontend

```bash
cd frontend
npm install
cp .env.example .env.local   # set VITE_API_URL=http://localhost:8000
npm run dev
```

App will be at `http://localhost:3000`

---

## Deploy to Render (free tier)

### Backend

1. Push the `backend/` folder to a GitHub repo
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your repo
4. Set:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Environment:** Python 3.11
5. Deploy — note your service URL, e.g. `https://chan-mr-scanner-api.onrender.com`

### Frontend

Option A — **Vercel** (easiest):
1. Push `frontend/` to GitHub
2. Import to [vercel.com](https://vercel.com)
3. Set env var: `VITE_API_URL=https://your-api.onrender.com`
4. Deploy

Option B — **Render Static Site**:
1. New → Static Site → connect repo
2. Build command: `npm install && npm run build`
3. Publish directory: `dist`
4. Set env var: `VITE_API_URL=https://your-api.onrender.com`

---

## MR Tests

| Test | Threshold | Pass condition |
|------|-----------|----------------|
| Hurst (R/S) | H < 0.50 | Mean-reverting regime |
| ADF p-value | p < 0.05 | Stationary price series |
| Half-life (OU) | 5–50 bars | Tradeable reversion speed |
| Variance Ratio | VR < 1.0 | Sub-random-walk variance |

All 4 must pass, plus price and volume filters.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| GET | `/tickers/{market}` | Get default ticker list (HK/MY/US) |
| POST | `/scan` | Run MR scan on a list of tickers |

### POST /scan payload

```json
{
  "tickers": ["0005.HK", "0700.HK"],
  "lookback": 252,
  "price_min": null,
  "price_max": null,
  "vol_min": 500000,
  "hurst_max": 0.50,
  "adf_max": 0.05,
  "hl_min": 5,
  "hl_max": 50,
  "vr_max": 1.0
}
```
