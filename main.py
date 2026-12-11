import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Official 2026 Circuits (23 races held; Saudi Arabian GP at Jeddah was cancelled)
TRACK_BASE_SEC = {
    "Albert Park Grand Prix Circuit": 79.4,      # Round 1 - Australia
    "Shanghai International Circuit": 93.1,      # Round 2 - China
    "Suzuka Circuit": 89.8,                      # Round 3 - Japan
    "Miami International Autodrome": 88.6,       # Round 4 - Miami
    "Circuit Gilles Villeneuve": 73.5,           # Round 5 - Canada
    "Circuit de Monaco": 73.0,                   # Round 6 - Monaco
    "Circuit de Barcelona-Catalunya": 75.8,      # Round 7 - Barcelona-Catalunya
    "Red Bull Ring": 67.1,                       # Round 8 - Austria
    "Silverstone Circuit": 89.2,                 # Round 9 - Great Britain
    "Circuit de Spa-Francorchamps": 105.4,       # Round 10 - Belgium
    "Hungaroring": 78.2,                         # Round 11 - Hungary
    "Circuit Zandvoort": 72.1,                   # Round 12 - Netherlands
    "Autodromo Nazionale Monza": 82.6,           # Round 13 - Italy
    "Madring": 92.7,                             # Round 14 - Spain (Madrid)
    "Baku City Circuit": 103.8,                  # Round 15 - Azerbaijan
    "Sepang International Circuit": 96.2,        # Round 16 - Bahrain GP in Malaysia
    "Marina Bay Street Circuit": 92.4,           # Round 17 - Singapore
    "Circuit of The Americas": 95.0,             # Round 18 - United States
    "Autodromo Hermanos Rodriguez": 77.5,        # Round 19 - Mexico City
    "Autodromo Jose Carlos Pace": 72.3,          # Round 20 - Sao Paulo
    "Las Vegas Strip Circuit": 94.9,             # Round 21 - Las Vegas
    "Lusail International Circuit": 82.8,        # Round 22 - Qatar
    "Yas Marina Circuit": 85.0,                  # Round 23 - Abu Dhabi
}

# All 11 Constructors from the 2026 F1 Season (relative car pace offsets in seconds)
TEAM_OFFSET_SEC = {
    "Mercedes": -0.75,
    "Ferrari": -0.55,
    "Red Bull Racing": -0.50,
    "McLaren": -0.48,
    "Racing Bulls": -0.05,
    "Alpine": 0.10,
    "Haas": 0.30,
    "Audi": 0.35,
    "Williams": 0.45,
    "Aston Martin": 0.70,
    "Cadillac": 0.95,
}

# 2026 Drivers mapped to their constructor(s) and individual driver pace delta (seconds)
TEAM_DRIVERS_2026 = {
    "Mercedes": ["Kimi Antonelli", "George Russell"],
    "Ferrari": ["Charles Leclerc", "Lewis Hamilton"],
    "Red Bull Racing": ["Max Verstappen", "Isack Hadjar", "Liam Lawson"],
    "McLaren": ["Lando Norris", "Oscar Piastri"],
    "Racing Bulls": ["Liam Lawson", "Arvid Lindblad", "Yuki Tsunoda"],
    "Alpine": ["Pierre Gasly", "Franco Colapinto"],
    "Haas": ["Oliver Bearman", "Esteban Ocon", "Ryo Hirakawa", "Rafael Camara"],
    "Audi": ["Nico Hulkenberg", "Gabriel Bortoleto"],
    "Williams": ["Carlos Sainz", "Alexander Albon"],
    "Aston Martin": ["Fernando Alonso", "Lance Stroll"],
    "Cadillac": ["Sergio Perez", "Valtteri Bottas"],
}

DRIVER_OFFSET_SEC = {
    "Kimi Antonelli": -0.14,
    "George Russell": -0.11,
    "Max Verstappen": -0.18,
    "Isack Hadjar": -0.05,
    "Charles Leclerc": -0.12,
    "Lewis Hamilton": -0.11,
    "Lando Norris": -0.12,
    "Oscar Piastri": -0.09,
    "Liam Lawson": -0.04,
    "Arvid Lindblad": 0.02,
    "Yuki Tsunoda": 0.00,
    "Pierre Gasly": -0.06,
    "Franco Colapinto": 0.03,
    "Oliver Bearman": -0.04,
    "Esteban Ocon": -0.02,
    "Ryo Hirakawa": 0.09,
    "Rafael Camara": 0.07,
    "Nico Hulkenberg": -0.05,
    "Gabriel Bortoleto": -0.02,
    "Carlos Sainz": -0.07,
    "Alexander Albon": -0.05,
    "Fernando Alonso": -0.08,
    "Lance Stroll": 0.08,
    "Sergio Perez": -0.03,
    "Valtteri Bottas": -0.04,
}

COMPOUND_OFFSET_SEC = {
    "SOFT": -0.85,
    "MEDIUM": 0.00,
    "HARD": 0.65,
    "INTERMEDIATE": 7.80,
    "WET": 13.50,
}


def build_f1_dataset(n_samples: int = 10000, seed: int = 42):
    """Generates realistic 2026 F1 lap data across all 23 circuits, 11 teams, and 2026 drivers."""
    rng = np.random.default_rng(seed)

    track_names = list(TRACK_BASE_SEC.keys())
    team_names = list(TEAM_OFFSET_SEC.keys())
    compound_names = list(COMPOUND_OFFSET_SEC.keys())

    tracks = rng.choice(track_names, size=n_samples)
    teams = rng.choice(team_names, size=n_samples)

    drivers = np.empty(n_samples, dtype=object)
    for i, tm in enumerate(teams):
        roster = TEAM_DRIVERS_2026[tm]
        if len(roster) == 2:
            drivers[i] = rng.choice(roster)
        elif len(roster) == 3:
            drivers[i] = rng.choice(roster, p=[0.46, 0.46, 0.08])
        else:
            drivers[i] = rng.choice(roster, p=[0.46, 0.38, 0.04, 0.12])

    compounds = rng.choice(
        compound_names,
        size=n_samples,
        p=[0.27, 0.41, 0.22, 0.07, 0.03],
    )

    lap_number = rng.integers(2, 62, size=n_samples).astype(float)
    tyre_life = rng.integers(1, 32, size=n_samples).astype(float)
    air_temp = rng.normal(23.5, 5.5, size=n_samples)
    track_temp = air_temp + rng.normal(11.0, 3.5, size=n_samples)
    humidity = np.clip(rng.normal(54.0, 17.0, size=n_samples), 15.0, 98.0)

    is_wet_tyre = np.isin(compounds, ["INTERMEDIATE", "WET"])
    rainfall = (is_wet_tyre | (rng.random(n_samples) < 0.03)).astype(float)
    top_speed_kph = rng.normal(326.0, 10.0, size=n_samples)

    base_s = np.array([TRACK_BASE_SEC[t] for t in tracks])
    team_s = np.array([TEAM_OFFSET_SEC[tm] for tm in teams])
    driver_s = np.array([DRIVER_OFFSET_SEC[d] for d in drivers])
    tyre_s = np.array([COMPOUND_OFFSET_SEC[c] for c in compounds])

    similar_car_prev_lap = base_s + team_s + tyre_s + rng.normal(0.0, 0.35, size=n_samples)

    lap_time = (
        0.50 * similar_car_prev_lap
        + 0.50 * (base_s + team_s + tyre_s)
        + driver_s
        + 0.048 * tyre_life
        - 0.032 * lap_number
        + 0.018 * (track_temp - 34.0)
        + 0.008 * np.maximum(humidity - 65.0, 0.0)
        + 5.2 * rainfall
        - 0.016 * (top_speed_kph - 325.0)
        + rng.normal(0.0, 0.20, size=n_samples)
    )

    features = {
        "track": tracks,
        "team": teams,
        "driver": drivers,
        "compound": compounds,
        "lap_number": lap_number,
        "tyre_life": tyre_life,
        "air_temp": air_temp,
        "track_temp": track_temp,
        "humidity": humidity,
        "rainfall": rainfall,
        "top_speed_kph": top_speed_kph,
        "similar_car_prev_lap": similar_car_prev_lap,
    }
    return features, lap_time


class PureNumPyLapANN:
    """Two-hidden-layer regression ANN trained with mini-batch gradient descent."""

    def __init__(self, input_dim: int, h1: int = 112, h2: int = 56, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, h1))
        self.b1 = np.zeros((1, h1))
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / h1), size=(h1, h2))
        self.b2 = np.zeros((1, h2))
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / h2), size=(h2, 1))
        self.b3 = np.zeros((1, 1))

    @staticmethod
    def _relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    def forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        a1 = self._relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = self._relu(z2)
        out = a2 @ self.W3 + self.b3
        return out, (X, z1, a1, z2, a2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds, _ = self.forward(X)
        return preds.ravel()

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 100,
        batch_size: int = 64,
        lr: float = 0.004,
        weight_decay: float = 1e-4,
    ):
        y_col = y_train.reshape(-1, 1)
        n = X_train.shape[0]
        rng = np.random.default_rng(42)

        for epoch in range(1, epochs + 1):
            indices = rng.permutation(n)
            X_shuf = X_train[indices]
            y_shuf = y_col[indices]

            for start in range(0, n, batch_size):
                xb = X_shuf[start : start + batch_size]
                yb = y_shuf[start : start + batch_size]
                m = xb.shape[0]

                preds, (x_in, z1, a1, z2, a2) = self.forward(xb)

                d_out = (2.0 / m) * (preds - yb)
                dW3 = a2.T @ d_out + weight_decay * self.W3
                db3 = np.sum(d_out, axis=0, keepdims=True)

                da2 = d_out @ self.W3.T
                dz2 = da2 * (z2 > 0.0)
                dW2 = a1.T @ dz2 + weight_decay * self.W2
                db2 = np.sum(dz2, axis=0, keepdims=True)

                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0.0)
                dW1 = x_in.T @ dz1 + weight_decay * self.W1
                db1 = np.sum(dz1, axis=0, keepdims=True)

                self.W3 -= lr * dW3
                self.b3 -= lr * db3
                self.W2 -= lr * dW2
                self.b2 -= lr * db2
                self.W1 -= lr * dW1
                self.b1 -= lr * db1

            if epoch % 25 == 0 or epoch == 1:
                mae = mean_absolute_error(y_train, self.predict(X_train))
                print(f"Epoch {epoch:03d}/{epochs} | Train MAE: {mae:.3f}s")


class LapFeaturePipeline:
    """Encodes categoricals (track, team, driver, compound) and scales numeric features."""

    def __init__(self):
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.scaler = StandardScaler()

    @staticmethod
    def _pack_raw(feat_dict: dict) -> tuple[np.ndarray, np.ndarray]:
        cat_mat = np.column_stack([
            feat_dict["track"],
            feat_dict["team"],
            feat_dict["driver"],
            feat_dict["compound"],
        ])
        num_mat = np.column_stack([
            feat_dict["lap_number"],
            feat_dict["tyre_life"],
            feat_dict["air_temp"],
            feat_dict["track_temp"],
            feat_dict["humidity"],
            feat_dict["rainfall"],
            feat_dict["top_speed_kph"],
            feat_dict["similar_car_prev_lap"],
        ]).astype(float)
        return cat_mat, num_mat

    def fit_transform(self, feat_dict: dict) -> np.ndarray:
        cat_mat, num_mat = self._pack_raw(feat_dict)
        return np.hstack([self.ohe.fit_transform(cat_mat), self.scaler.fit_transform(num_mat)])

    def transform(self, feat_dict: dict) -> np.ndarray:
        cat_mat, num_mat = self._pack_raw(feat_dict)
        return np.hstack([self.ohe.transform(cat_mat), self.scaler.transform(num_mat)])


def slice_features(feat_dict: dict, idx: np.ndarray) -> dict:
    return {k: v[idx] for k, v in feat_dict.items()}


def format_lap(seconds: float) -> str:
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    return f"{mins}:{rem:06.3f} ({seconds:.3f}s)"


def prompt_numbered_choice(title: str, options: list[str], default: str) -> str:
    print(f"\n{title}:")
    for idx, opt in enumerate(options, start=1):
        print(f"  {idx:2d}. {opt}")
    raw = input(f"Select {title} by number or name (default={default}): ").strip()
    if not raw:
        return default
    if raw.isdigit():
        choice_idx = int(raw) - 1
        if 0 <= choice_idx < len(options):
            return options[choice_idx]
    for opt in options:
        if raw.lower() == opt.lower():
            return opt
    print(f"  -> Using default '{default}'.")
    return default


def prompt_float(label: str, default: float) -> float:
    raw = input(f"{label} (default={default}): ").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"  -> Invalid number, using default {default}.")
        return default


def run_lap_simulator(pipeline: LapFeaturePipeline, model: PureNumPyLapANN):
    tracks = list(TRACK_BASE_SEC.keys())
    teams = list(TEAM_OFFSET_SEC.keys())
    compounds = list(COMPOUND_OFFSET_SEC.keys())

    print("\n" + "=" * 64)
    print("   2026 F1 SINGLE-LAP SIMULATOR (PRESS ENTER FOR DEFAULT)")
    print("=" * 64)

    while True:
        track = prompt_numbered_choice("2026 Circuit", tracks, "Silverstone Circuit")
        team = prompt_numbered_choice("2026 Constructor", teams, "Mercedes")
        team_roster = TEAM_DRIVERS_2026[team]
        driver = prompt_numbered_choice(f"{team} Driver", team_roster, team_roster[0])
        compound = prompt_numbered_choice("Tyre Compound", compounds, "MEDIUM")

        suggested_prev = round(
            TRACK_BASE_SEC[track] + TEAM_OFFSET_SEC[team] + COMPOUND_OFFSET_SEC[compound],
            2,
        )

        lap_number = prompt_float("Current Lap Number", 24.0)
        tyre_life = prompt_float("Tyre Age (laps on set)", 11.0)
        air_temp = prompt_float("Air Temp (C)", 22.0)
        track_temp = prompt_float("Track Temp (C)", 36.0)
        humidity = prompt_float("Humidity (%)", 50.0)
        default_rain = 1.0 if compound in ("INTERMEDIATE", "WET") else 0.0
        rainfall = prompt_float("Rain (0 = dry, 1 = wet)", default_rain)
        top_speed = prompt_float("Car Top Speed Trap (km/h)", 328.0)
        prev_lap = prompt_float("Similar Car Recent Lap (sec)", suggested_prev)

        single_feat = {
            "track": np.array([track]),
            "team": np.array([team]),
            "driver": np.array([driver]),
            "compound": np.array([compound]),
            "lap_number": np.array([lap_number]),
            "tyre_life": np.array([tyre_life]),
            "air_temp": np.array([air_temp]),
            "track_temp": np.array([track_temp]),
            "humidity": np.array([humidity]),
            "rainfall": np.array([rainfall]),
            "top_speed_kph": np.array([top_speed]),
            "similar_car_prev_lap": np.array([prev_lap]),
        }

        X_sim = pipeline.transform(single_feat)
        pred_sec = float(model.predict(X_sim)[0])
        delta_vs_prev = pred_sec - prev_lap

        s1 = pred_sec * 0.31
        s2 = pred_sec * 0.39
        s3 = pred_sec * 0.30

        print("\n--- SIMULATED 2026 F1 LAP RESULT ---")
        print(f"Circuit      : {track}")
        print(f"Driver & Car : {driver} ({team}) | {compound} ({int(tyre_life)} laps old) on Lap {int(lap_number)}")
        print(f"Weather/Car  : Track {track_temp:.1f}C | Humidity {humidity:.0f}% | Rain={int(bool(rainfall))} | Vmax {top_speed:.0f} km/h")
        print(f"Predicted Lap: {format_lap(pred_sec)}  (vs similar car: {delta_vs_prev:+.3f}s)")
        print(f"Sector Split : S1 {s1:.3f}s  |  S2 {s2:.3f}s  |  S3 {s3:.3f}s")
        print("-" * 38)

        again = input("Simulate another lap? [y/N]: ").strip().lower()
        if again != "y":
            print("Exiting simulator.")
            break


def main():
    raw_features, y = build_f1_dataset(n_samples=10000, seed=42)
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

    X_train_raw = slice_features(raw_features, train_idx)
    X_test_raw = slice_features(raw_features, test_idx)
    y_train, y_test = y[train_idx], y[test_idx]

    pipeline = LapFeaturePipeline()
    X_train = pipeline.fit_transform(X_train_raw)
    X_test = pipeline.transform(X_test_raw)

    model = PureNumPyLapANN(input_dim=X_train.shape[1], h1=112, h2=56, seed=42)
    model.fit(X_train, y_train, epochs=100, batch_size=64, lr=0.004, weight_decay=1e-4)

    test_preds = model.predict(X_test)
    print(f"\nTest MAE : {mean_absolute_error(y_test, test_preds):.3f}s")
    print(f"Test RMSE: {root_mean_squared_error(y_test, test_preds):.3f}s")

    run_lap_simulator(pipeline, model)


if __name__ == "__main__":
    main()
