"""
F1 Lap Lab - web interface for the 2026 F1 lap-time ANN.

This file does NOT modify your model code. It imports your script as a module,
trains the model once at start-up (exactly like your main() does), and then
serves a dashboard at http://127.0.0.1:8765 that calls model.predict().

Usage (put this file and f1_dashboard.html in the same folder as your script):
    python f1_ui.py                      # auto-detects your script in this folder
    python f1_ui.py my_f1_script.py      # or name it explicitly
Optional:  --port 9000   --no-browser
"""
import argparse
import contextlib
import importlib.util
import io
import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
HTML_FILE = HERE / "f1_dashboard.html"

# --------------------------------------------------------------------------- #
# Locate and import the user's (unchanged) model script
# --------------------------------------------------------------------------- #


def find_model_script(explicit):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            raise SystemExit(f"Cannot find script: {p}")
        return p
    for p in sorted(HERE.glob("*.py")):
        if p.resolve() == Path(__file__).resolve():
            continue
        try:
            if "PureNumPyLapANN" in p.read_text(encoding="utf-8", errors="ignore"):
                return p
        except OSError:
            pass
    raise SystemExit(
        "Could not find your model script next to f1_ui.py.\n"
        "Run:  python f1_ui.py path/to/your_script.py"
    )


def load_backend(path):
    spec = importlib.util.spec_from_file_location("f1_backend", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # your __main__ guard keeps main() from running
    return mod


# --------------------------------------------------------------------------- #
# Shared state + training thread
# --------------------------------------------------------------------------- #

STATE = {
    "status": "loading",   # loading -> training -> ready | error
    "progress": 0.0,
    "message": "Starting...",
    "metrics": None,
    "error": None,
}
F1 = None
PIPELINE = None
MODEL = None
LOCK = threading.Lock()


class EpochSniffer(io.TextIOBase):
    """Reads the 'Epoch 025/100' lines your fit() prints to drive a progress bar."""

    def __init__(self, real):
        self.real = real

    def write(self, s):
        self.real.write(s)
        m = re.search(r"Epoch\s+(\d+)/(\d+)", s)
        if m:
            e, n = int(m.group(1)), int(m.group(2))
            STATE["progress"] = e / n
            STATE["message"] = f"Training network - epoch {e}/{n}"
        return len(s)

    def flush(self):
        self.real.flush()


def train_in_background():
    global PIPELINE, MODEL
    import sys

    try:
        STATE.update(status="training", progress=0.0, message="Generating 2026 lap data...")
        raw, y = F1.build_f1_dataset(n_samples=10000, seed=42)
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.2, random_state=42)
        X_tr_raw, X_te_raw = F1.slice_features(raw, tr), F1.slice_features(raw, te)
        y_tr, y_te = y[tr], y[te]

        pipe = F1.LapFeaturePipeline()
        X_tr = pipe.fit_transform(X_tr_raw)
        X_te = pipe.transform(X_te_raw)

        model = F1.PureNumPyLapANN(input_dim=X_tr.shape[1], h1=112, h2=56, seed=42)
        with contextlib.redirect_stdout(EpochSniffer(sys.stdout)):
            model.fit(X_tr, y_tr, epochs=100, batch_size=64, lr=0.004, weight_decay=1e-4)

        preds = model.predict(X_te)
        PIPELINE, MODEL = pipe, model
        STATE["metrics"] = {
            "mae": float(mean_absolute_error(y_te, preds)),
            "rmse": float(root_mean_squared_error(y_te, preds)),
            "train_rows": int(len(tr)),
            "test_rows": int(len(te)),
            "features": int(X_tr.shape[1]),
        }
        STATE.update(status="ready", progress=1.0, message="Model ready")
        print(f"\nModel ready - Test MAE {STATE['metrics']['mae']:.3f}s | RMSE {STATE['metrics']['rmse']:.3f}s")
    except Exception as exc:  # noqa: BLE001
        STATE.update(status="error", error=str(exc), message="Training failed")
        raise


# --------------------------------------------------------------------------- #
# Prediction helpers (same feature layout as your run_lap_simulator)
# --------------------------------------------------------------------------- #

NUM_KEYS = ["lap_number", "tyre_life", "air_temp", "track_temp", "humidity",
            "rainfall", "top_speed_kph", "similar_car_prev_lap"]
CAT_KEYS = ["track", "team", "driver", "compound"]


def predict_rows(rows):
    feat = {k: np.array([r[k] for r in rows]) for k in CAT_KEYS}
    feat.update({k: np.array([float(r[k]) for r in rows]) for k in NUM_KEYS})
    with LOCK:
        X = PIPELINE.transform(feat)
        return MODEL.predict(X)


def suggested_prev(track, team, compound):
    return round(F1.TRACK_BASE_SEC[track] + F1.TEAM_OFFSET_SEC[team] + F1.COMPOUND_OFFSET_SEC[compound], 2)


def clean_row(d):
    track, team, driver, compound = d.get("track"), d.get("team"), d.get("driver"), d.get("compound")
    if track not in F1.TRACK_BASE_SEC:
        raise ValueError(f"Unknown circuit: {track}")
    if team not in F1.TEAM_OFFSET_SEC:
        raise ValueError(f"Unknown constructor: {team}")
    if driver not in F1.TEAM_DRIVERS_2026[team]:
        raise ValueError(f"{driver} does not drive for {team}")
    if compound not in F1.COMPOUND_OFFSET_SEC:
        raise ValueError(f"Unknown compound: {compound}")
    row = {"track": track, "team": team, "driver": driver, "compound": compound}
    for k in NUM_KEYS:
        row[k] = float(d[k])
    return row


def api_predict(d):
    row = clean_row(d)
    pred = float(predict_rows([row])[0])
    prev = row["similar_car_prev_lap"]
    return {
        "pred": pred,
        "lap_str": F1.format_lap(pred),
        "delta_vs_prev": pred - prev,
        "sectors": [pred * 0.31, pred * 0.39, pred * 0.30],
    }


def api_sweep(d):
    """Predicted lap time vs tyre age for each compound (same conditions otherwise)."""
    row = clean_row(d)
    wet = row["compound"] in ("INTERMEDIATE", "WET")
    compounds = ["INTERMEDIATE", "WET"] if wet else ["SOFT", "MEDIUM", "HARD"]
    ages = list(range(1, 33))
    rows = []
    for c in compounds:
        for a in ages:
            r = dict(row)
            r["compound"], r["tyre_life"] = c, float(a)
            r["similar_car_prev_lap"] = suggested_prev(row["track"], row["team"], c)
            rows.append(r)
    out = predict_rows(rows).reshape(len(compounds), len(ages))
    return {"ages": ages, "series": {c: out[i].tolist() for i, c in enumerate(compounds)}}


def api_meta():
    return {
        "tracks": [{"name": t, "base": s, "round": i + 1} for i, (t, s) in enumerate(F1.TRACK_BASE_SEC.items())],
        "teams": [
            {"name": t, "offset": F1.TEAM_OFFSET_SEC[t], "drivers": F1.TEAM_DRIVERS_2026[t]}
            for t in F1.TEAM_OFFSET_SEC
        ],
        "compounds": [{"name": c, "offset": o} for c, o in F1.COMPOUND_OFFSET_SEC.items()],
        "metrics": STATE["metrics"],
    }


# --------------------------------------------------------------------------- #
# HTTP server
# --------------------------------------------------------------------------- #


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            if not HTML_FILE.exists():
                return self._send(500, b"f1_dashboard.html not found next to f1_ui.py", "text/plain")
            return self._send(200, HTML_FILE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self._send(200, {k: STATE[k] for k in ("status", "progress", "message", "error")})
        if self.path == "/api/meta":
            if STATE["status"] != "ready":
                return self._send(503, {"error": "model not ready"})
            return self._send(200, api_meta())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if STATE["status"] != "ready":
            return self._send(503, {"error": "model not ready"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/predict":
                return self._send(200, api_predict(payload))
            if self.path == "/api/sweep":
                return self._send(200, api_sweep(payload))
            self._send(404, {"error": "not found"})
        except (ValueError, KeyError, TypeError) as exc:
            self._send(400, {"error": str(exc)})


def main():
    global F1
    ap = argparse.ArgumentParser()
    ap.add_argument("script", nargs="?", help="path to your F1 model script")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    script = find_model_script(args.script)
    print(f"Using model script: {script.name}")
    F1 = load_backend(script)

    threading.Thread(target=train_in_background, daemon=True).start()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"F1 Lap Lab running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()
