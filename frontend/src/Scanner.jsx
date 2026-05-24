import { useState, useCallback, useRef } from "react";
import "./Scanner.css";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

const MARKETS = {
  HK: "🇭🇰 Hong Kong",
  MY: "🇲🇾 Malaysia",
  US: "🇺🇸 United States",
};

const DEFAULT_THRESHOLDS = {
  hurst_max: 0.50,
  adf_max: 0.05,
  hl_min: 5,
  hl_max: 50,
  vr_max: 1.0,
};

function fmt(v, dec = 3) {
  if (v === null || v === undefined) return "—";
  if (!isFinite(v)) return "∞";
  return v.toFixed(dec);
}

function fmtVol(v) {
  if (!v) return "—";
  if (v >= 1e9) return (v / 1e9).toFixed(1) + "B";
  if (v >= 1e6) return (v / 1e6).toFixed(1) + "M";
  return (v / 1e3).toFixed(0) + "K";
}

function Dot({ ok }) {
  return <span className={`dot ${ok ? "dot-pass" : "dot-fail"}`} />;
}

function Badge({ pass }) {
  return (
    <span className={`badge ${pass ? "badge-pass" : "badge-fail"}`}>
      {pass ? "PASS" : "FAIL"}
    </span>
  );
}

export default function Scanner() {
  const [market, setMarket] = useState("HK");
  const [priceMin, setPriceMin] = useState("");
  const [priceMax, setPriceMax] = useState("");
  const [volMin, setVolMin] = useState("500000");
  const [lookback, setLookback] = useState("252");
  const [customTickers, setCustomTickers] = useState("");
  const [thresholds, setThresholds] = useState(DEFAULT_THRESHOLDS);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [results, setResults] = useState([]);
  const [status, setStatus] = useState("idle"); // idle | loading | done | error
  const [errMsg, setErrMsg] = useState("");
  const [sortCol, setSortCol] = useState("pass_all");
  const [sortDir, setSortDir] = useState("desc");

  const abortRef = useRef(null);

  const runScan = useCallback(async () => {
    setStatus("loading");
    setResults([]);
    setErrMsg("");
    abortRef.current = new AbortController();

    try {
      // Get tickers
      let tickers;
      if (customTickers.trim()) {
        tickers = customTickers.split(/[\n,]+/).map(t => t.trim()).filter(Boolean);
      } else {
        const res = await fetch(`${API_BASE}/tickers/${market}`, {
          signal: abortRef.current.signal,
        });
        const data = await res.json();
        tickers = data.tickers;
      }

      const payload = {
        tickers,
        lookback: parseInt(lookback) || 252,
        vol_min: parseFloat(volMin) || 0,
        price_min: priceMin ? parseFloat(priceMin) : null,
        price_max: priceMax ? parseFloat(priceMax) : null,
        ...thresholds,
      };

      const res = await fetch(`${API_BASE}/scan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: abortRef.current.signal,
      });

      if (!res.ok) throw new Error(`Server error ${res.status}`);
      const data = await res.json();
      setResults(data);
      setStatus("done");
    } catch (e) {
      if (e.name === "AbortError") {
        setStatus("idle");
      } else {
        setErrMsg(e.message);
        setStatus("error");
      }
    }
  }, [market, priceMin, priceMax, volMin, lookback, customTickers, thresholds]);

  const stopScan = () => {
    abortRef.current?.abort();
    setStatus("idle");
  };

  // Sorting
  const handleSort = (col) => {
    if (sortCol === col) setSortDir(d => d === "asc" ? "desc" : "asc");
    else { setSortCol(col); setSortDir("desc"); }
  };

  const sorted = [...results].sort((a, b) => {
    let av = a[sortCol], bv = b[sortCol];
    if (typeof av === "boolean") av = av ? 1 : 0;
    if (typeof bv === "boolean") bv = bv ? 1 : 0;
    if (av === null || av === undefined) av = -Infinity;
    if (bv === null || bv === undefined) bv = -Infinity;
    return sortDir === "asc" ? av - bv : bv - av;
  });

  const passCount = results.filter(r => r.pass_all).length;

  const downloadCsv = () => {
    const headers = [
      "ticker","name","price","currency","avg_volume","bars",
      "hurst","adf_pvalue","halflife","variance_ratio",
      "hurst_ok","adf_ok","hl_ok","vr_ok","price_ok","vol_ok","pass_all","error",
    ];
    const rows = sorted.map(r =>
      headers.map(h => {
        const v = r[h];
        if (v === null || v === undefined) return "";
        if (typeof v === "string" && (v.includes(",") || v.includes('"') || v.includes("\n")))
          return `"${v.replace(/"/g, '""')}"`;
        return v;
      }).join(",")
    );
    const csv = [headers.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `mr-scan-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const SortTh = ({ col, children }) => (
    <th onClick={() => handleSort(col)} className={`th-sort ${sortCol === col ? "th-active" : ""}`}>
      {children}
      <span className="sort-arrow">{sortCol === col ? (sortDir === "asc" ? " ↑" : " ↓") : " ·"}</span>
    </th>
  );

  return (
    <div className="scanner">
      {/* ── Header ── */}
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <img src="/rezilient-logo.png" alt="Rezilient" className="logo-mark" />
            <div>
              <div className="logo-title">CHAN MR SCANNER</div>
              <div className="logo-sub">Mean-Reversion Regime Screener</div>
            </div>
          </div>
          <div className="header-pills">
            <span className="pill">Hurst R/S</span>
            <span className="pill">ADF</span>
            <span className="pill">Half-Life OU</span>
            <span className="pill">Variance Ratio</span>
          </div>
        </div>
      </header>

      {/* ── Controls ── */}
      <section className="controls">
        <div className="controls-grid">
          {/* Market */}
          <div className="field">
            <label className="label">MARKET</label>
            <select value={market} onChange={e => setMarket(e.target.value)} className="select">
              {Object.entries(MARKETS).map(([k, v]) => (
                <option key={k} value={k}>{v}</option>
              ))}
            </select>
          </div>

          {/* Price range */}
          <div className="field">
            <label className="label">PRICE MIN</label>
            <input type="number" value={priceMin} onChange={e => setPriceMin(e.target.value)}
              placeholder="any" step="0.01" className="input" />
          </div>
          <div className="field">
            <label className="label">PRICE MAX</label>
            <input type="number" value={priceMax} onChange={e => setPriceMax(e.target.value)}
              placeholder="any" step="0.01" className="input" />
          </div>

          {/* Volume */}
          <div className="field">
            <label className="label">MIN AVG VOLUME</label>
            <input type="number" value={volMin} onChange={e => setVolMin(e.target.value)}
              className="input" />
          </div>

          {/* Lookback */}
          <div className="field">
            <label className="label">LOOKBACK (BARS)</label>
            <input type="number" value={lookback} onChange={e => setLookback(e.target.value)}
              className="input" />
          </div>
        </div>

        {/* Custom tickers */}
        <div className="field field-full">
          <label className="label">CUSTOM TICKERS <span className="label-sub">(optional — overrides market list)</span></label>
          <textarea value={customTickers} onChange={e => setCustomTickers(e.target.value)}
            rows={2} placeholder="1760.HK, 2225.HK, 0340.HK  or  one per line"
            className="textarea" />
        </div>

        {/* Advanced thresholds */}
        <div className="advanced-toggle" onClick={() => setShowAdvanced(s => !s)}>
          {showAdvanced ? "▾" : "▸"} Advanced thresholds
        </div>

        {showAdvanced && (
          <div className="controls-grid advanced-grid">
            {[
              ["HURST MAX", "hurst_max", 0.01],
              ["ADF MAX", "adf_max", 0.01],
              ["HL MIN", "hl_min", 1],
              ["HL MAX", "hl_max", 1],
              ["VR MAX", "vr_max", 0.01],
            ].map(([label, key, step]) => (
              <div className="field" key={key}>
                <label className="label">{label}</label>
                <input type="number" value={thresholds[key]}
                  onChange={e => setThresholds(t => ({ ...t, [key]: parseFloat(e.target.value) }))}
                  step={step} className="input" />
              </div>
            ))}
          </div>
        )}

        {/* Action */}
        <div className="actions">
          {status === "loading" ? (
            <button onClick={stopScan} className="btn btn-stop">■ STOP</button>
          ) : (
            <button onClick={runScan} className="btn btn-scan">▶ RUN SCAN</button>
          )}
          {status === "loading" && (
            <div className="loading-bar"><div className="loading-fill" /></div>
          )}
        </div>
      </section>

      {/* ── Error ── */}
      {status === "error" && (
        <div className="error-banner">
          ✗ {errMsg}
          <span className="error-hint"> — Is the backend running at {API_BASE}?</span>
        </div>
      )}

      {/* ── Results ── */}
      {results.length > 0 && (
        <section className="results">
          <div className="results-header">
            <div className={`results-summary ${passCount > 0 ? "summary-pass" : "summary-fail"}`}>
              <span className="summary-count">{passCount}</span>
              <span className="summary-text"> / {results.length} pass all MR tests</span>
            </div>
            <div className="fail-breakdown">
              {["hurst_ok","adf_ok","hl_ok","vr_ok"].map(k => {
                const label = { hurst_ok:"Hurst", adf_ok:"ADF", hl_ok:"HL", vr_ok:"VR" }[k];
                const n = results.filter(r => !r[k]).length;
                return <span key={k} className="breakdown-pill">{label} ✗{n}</span>;
              })}
            </div>
            <button onClick={downloadCsv} className="btn btn-csv">↓ CSV</button>
          </div>

          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <SortTh col="ticker">Ticker</SortTh>
                  <th className="th">Name</th>
                  <SortTh col="price">Price</SortTh>
                  <SortTh col="avg_volume">Vol</SortTh>
                  <SortTh col="bars">Bars</SortTh>
                  <SortTh col="hurst">Hurst</SortTh>
                  <SortTh col="adf_pvalue">ADF p</SortTh>
                  <SortTh col="halflife">Half-Life</SortTh>
                  <SortTh col="variance_ratio">VR</SortTh>
                  <SortTh col="pass_all">Result</SortTh>
                </tr>
              </thead>
              <tbody>
                {sorted.map((r, i) => (
                  r.error ? (
                    <tr key={i} className="tr-error">
                      <td className="td td-ticker">{r.ticker}</td>
                      <td className="td td-error" colSpan={9}>{r.error}</td>
                    </tr>
                  ) : (
                    <tr key={i} className={`tr ${r.pass_all ? "tr-pass" : ""}`}>
                      <td className="td td-ticker">{r.ticker}</td>
                      <td className="td td-name">{r.name}</td>
                      <td className="td"><Dot ok={r.price_ok} />{fmt(r.price, 2)} <span className="currency">{r.currency}</span></td>
                      <td className="td"><Dot ok={r.vol_ok} />{fmtVol(r.avg_volume)}</td>
                      <td className="td td-dim">{r.bars}</td>
                      <td className="td"><Dot ok={r.hurst_ok} />{fmt(r.hurst)}</td>
                      <td className="td"><Dot ok={r.adf_ok} />{fmt(r.adf_pvalue)}</td>
                      <td className="td"><Dot ok={r.hl_ok} />{fmt(r.halflife, 1)}</td>
                      <td className="td"><Dot ok={r.vr_ok} />{fmt(r.variance_ratio)}</td>
                      <td className="td"><Badge pass={r.pass_all} /></td>
                    </tr>
                  )
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {status === "done" && results.length === 0 && (
        <div className="empty">No results returned. Check your tickers or backend connection.</div>
      )}

      <footer className="footer">
        Data: EODHD ·
        Tests: Hurst R/S · ADF · OU Half-Life · Variance Ratio (lag-2)
      </footer>
    </div>
  );
}
