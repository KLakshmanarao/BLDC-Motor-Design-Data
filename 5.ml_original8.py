"""
ML validation of the BLDC design dataset with the eight regression algorithms of the original submission:
Linear Regression (LR), SVR, Decision Tree (DT), Random Forest (RF), XGBoost, LightGBM, AdaBoost, Extra Trees (ET).

Requires: numpy, pandas, scikit-learn, xgboost, lightgbm.

Predictors : the 15 independently sampled inputs ONLY (no derived/loss columns -> no feature leakage).
Targets    : efficiency (headline), total loss, stator OD, stack length, power density,
             power input (kept only as the near-trivial reference case).

  python ml_original8.py H                 # random 70:30 hold-out, all targets   -> o8_H.pkl, o8_pred_eff.pkl
  python ml_original8.py CV 0,1            # 5-fold CV for targets 0,1             -> o8_CV_0_1.pkl
  python ml_original8.py X                 # train P<20 kW, test P>=20 kW          -> o8_X.pkl
  python ml_original8.py LC 0              # learning curve for target 0           -> o8_LC_0.pkl
"""
import sys, warnings, time
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold, train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")
df = pd.read_csv("2.BLDC_Dataset_v3_5000.csv", float_precision="round_trip")   # run from the folder containing the CSV
INPUTS = ["Rated Output Power (kW)", "Rated Speed (Sr) (rpm)", "Num Poles (Nm)", "Slots/Pole/Phase (Nspp)",
          "Rotor Shear Stress (sigma) (Pa)", "Aspect Ratio (lambda)", "Max Steel Flux Density (Bmax) (T)",
          "Design Current Density (Jd) (A/mm^2)", "Air Gap Scale (g_u)", "Magnet/Gap Ratio (lm/g)",
          "Magnet Fraction (alpha_m)", "Magnet Remanence (Br) (T)", "Packing Factor (kcp)",
          "Slot Opening Ratio (ws/taus)", "DC Bus Voltage (Vdc) (V)"]
df["Total Loss (W)"] = df[["Ohmic Loss (Pr) (W)", "Core Loss (Pcl) (W)", "Mech Loss (Pmech) (W)",
                           "Stray Loss (Pstray) (W)"]].sum(axis=1)
TARGETS = ["Efficiency (eta) (%)", "Total Loss (W)", "Stator OD (Rso) (m)", "Stack Length (L) (m)",
           "Power Density (W/m^3)", "Power Input (kW)"]
LOGT = set(TARGETS[1:])          # wide-range positive targets are modelled on a log scale (all models alike)
X = df[INPUTS].values
MODELS = ["LR", "SVR", "DT", "RF", "XGBoost", "LightGBM", "AdaBoost", "ET"]


class TargetScaled(BaseEstimator, RegressorMixin):
    """Optional log transform + standardisation of the target; features standardised for LR/SVR."""
    def __init__(self, base, log=False):
        self.base, self.log = base, log

    def fit(self, X, y):
        yt = np.log(y) if self.log else np.asarray(y, float)
        self.mu_, self.sd_ = yt.mean(), yt.std()
        self.m_ = clone(self.base).fit(X, (yt - self.mu_) / self.sd_)
        return self

    def predict(self, X):
        p = self.m_.predict(X) * self.sd_ + self.mu_
        return np.exp(p) if self.log else p


def make(name, target):
    b = {
        "LR": make_pipeline(StandardScaler(), LinearRegression()),
        "SVR": make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.01, gamma="scale")),
        "DT": DecisionTreeRegressor(random_state=0),
        "RF": RandomForestRegressor(100, min_samples_leaf=1, n_jobs=-1, random_state=0),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=6, subsample=0.9,
                                n_jobs=-1, random_state=0, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=400, learning_rate=0.06, num_leaves=31, random_state=0,
                                  verbose=-1, n_jobs=1),
        "AdaBoost": AdaBoostRegressor(n_estimators=100, random_state=0),
        "ET": ExtraTreesRegressor(100, n_jobs=-1, random_state=0),
    }[name]
    return TargetScaled(b, log=(target in LOGT))


def metr(y, p):
    return mean_absolute_error(y, p), np.sqrt(mean_squared_error(y, p)), r2_score(y, p)


mode = sys.argv[1]
t0 = time.time()
if mode == "H":
    tr, te = train_test_split(np.arange(len(df)), test_size=0.30, random_state=42)   # random 70:30
    rows, pred = [], {}
    for t in TARGETS:
        y = df[t].values
        for n in MODELS:
            m = make(n, t).fit(X[tr], y[tr]); p = m.predict(X[te])
            rows.append((t, n) + metr(y[te], p))
            if t == TARGETS[0]:
                pred[n] = p
    pd.DataFrame(rows, columns=["target", "model", "MAE", "RMSE", "R2"]).to_pickle("o8_H.pkl")
    pd.to_pickle(dict(idx_test=te, y_true=df[TARGETS[0]].values[te], pred=pred), "o8_pred_eff.pkl")
elif mode == "CV":
    sub = [int(i) for i in sys.argv[2].split(",")]
    rows = []
    for t in [TARGETS[i] for i in sub]:
        y = df[t].values
        for n in MODELS:
            sc = []
            for a, b in KFold(5, shuffle=True, random_state=1).split(X):
                m = make(n, t).fit(X[a], y[a]); sc.append(metr(y[b], m.predict(X[b])))
            sc = np.array(sc)
            rows.append((t, n, sc[:, 2].mean(), sc[:, 2].std(), sc[:, 0].mean(), sc[:, 1].mean()))
    pd.DataFrame(rows, columns=["target", "model", "R2_mean", "R2_sd", "MAE", "RMSE"]).to_pickle(
        "o8_CV_" + "_".join(map(str, sub)) + ".pkl")
elif mode == "X":
    tr = (df["Rated Output Power (kW)"] < 20).values; te = ~tr
    rows = []
    for t in TARGETS:
        y = df[t].values
        for n in MODELS:
            m = make(n, t).fit(X[tr], y[tr]); rows.append((t, n) + metr(y[te], m.predict(X[te])))
    pd.DataFrame(rows, columns=["target", "model", "MAE", "RMSE", "R2"]).to_pickle("o8_X.pkl")
elif mode == "LC":
    ti = int(sys.argv[2]); t = TARGETS[ti]; y = df[t].values
    fracs = [0.1, 0.2, 0.4, 0.7, 1.0]
    rows = []
    for n in MODELS:
        for a, b in KFold(5, shuffle=True, random_state=1).split(X):
            for f in fracs:
                k = max(30, int(len(a) * f)); idx = a[:k]
                m = make(n, t).fit(X[idx], y[idx])
                rows.append((n, k, f, r2_score(y[idx], m.predict(X[idx])), r2_score(y[b], m.predict(X[b]))))
    pd.DataFrame(rows, columns=["model", "n_train", "frac", "R2_train", "R2_val"]).to_pickle(f"o8_LC_{ti}.pkl")
print(mode, "done in %.0f s" % (time.time() - t0))
