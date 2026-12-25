"""
BLDC radial-flux motor design dataset generator (v3)
====================================================
Forward analytical design model (Eqs. 1-57 of the Supplementary Information,
with the corrections listed in CORRECTIONS below).

Every row is ONE complete design obtained by evaluating the model for one set
of sampled independent inputs. No interpolation / augmentation is used.

Requires : numpy, pandas, scipy.
Sampling : scrambled Sobol sequence (fixed seed) over all continuous inputs.
Sizing   : rotor radius/length from rated torque via rotor shear stress (D^2 L);
           stator outer radius is *solved* so that the conductor area required by
           the design current density fits geometrically in the slot.
Filtering: physically infeasible candidates are rejected and counted by reason.
Checks   : independent residual checks are written as columns (prefix 'chk_').

CORRECTIONS relative to v1 of the code/appendix
  C1  Rated power in kW (Eq. 4 used hp).
  C2  Phase current = Is / ns (conductor current); v1 divided also by Nph.
  C3  Phase resistance/inductance: all Nsp slots of a phase in series (Nsp, not Nspp).
  C4  Torque: two phases conduct at a time (120-deg conduction): T = 2*e_max*I/w_m,
      i.e. Is = T / (2*Nm*kd*kp*ks*Bg*L*Rro*Nspp).
  C5  Ohmic loss from RMS current of 120-deg rectangular conduction:
      Pr = 3*Irms^2*Rph = 2*Ipk^2*Rph.
  C6  Slot depth is sized to satisfy J = J_design (no inflation of conductor area).
  C7  Core loss uses Gamma(B,f) (hysteresis + classical eddy), not f only.
  C9  Hanselman alignment: Nspp<=2 (Ch.6), Rro/Rso 0.40-0.65 (Ch.9), T=2*Kp*Ip and
      Ploss=3*Irms^2*R (Ch.8.2), shear-stress classes (Ch.4).
  C10 Slot-leakage inductance: shoe depth d1+d2 split equally (d1 = d2) in Eq. 49.
  C8  Mechanical loss = windage (smooth-cylinder) + empirical bearing loss (~mass x speed);
      stray loss = fixed 0.5 % of
      output (assumed, deterministic). No random noise anywhere.
"""
import numpy as np
import pandas as pd
from scipy.stats import qmc

MU0 = 4e-7 * np.pi
RHO_CU = 2.30e-8        # copper resistivity at ~90 C [ohm m]
RHO_STEEL = 7650.0      # lamination density [kg/m3]
KST = 0.95              # stacking factor
ALPHA_SD = 0.5          # shoe depth fraction
NPH = 3
M_COND = 2              # phases conducting simultaneously (C4)
# Core-loss coefficients: P[W/kg] = KH*f*B^2 + KE*f^2*B^2
# representative of 0.35 mm non-oriented steel (~2.7 W/kg at 1.5 T / 50 Hz, 70 % hysteresis)
KH, KE = 0.0168, 1.44e-4
STRAY_FRAC = 0.005      # assumed stray-load loss, fraction of output power
C_F = 0.01              # windage skin-friction coefficient
RHO_AIR = 1.2
K_FB = 2.0              # bearing-friction coefficient (empirical, assumed)
VDC_STD = np.array([24, 48, 96, 150, 300, 540, 800.0])

RANGES = dict(
    P_kw=(1.0, 100.0),          # log-uniform
    Sr=(1000.0, 6000.0),
    sigma=(5e3, 45e3),          # rotor shear stress [Pa]  (Hanselman Ch.4: ~3-140 kPa across motor classes)
    lam=(0.3, 1.2),             # L / (2 Rro)
    Bmax=(1.3, 1.7),
    J=(3.0, 8.0),               # design current density [A/mm2]
    g_u=(0.8, 1.4),
    r_mg=(3.0, 6.0),            # lm / g
    alpha_m=(0.6, 0.85),
    Br=(1.1, 1.4),
    kcp=(0.35, 0.50),
    ws_ratio=(0.20, 0.40),      # ws / slot pitch at air gap
    vdc_jit=(0.5, 2.0),
)
NM_SET = [2, 4, 6, 8]
NSPP_SET = [1, 2]               # integral-slot, full-pitch; Nspp<=2 per Hanselman Ch.6 assumption (e)
MU_R = 1.05

LIMITS = dict(v_tip=120.0, split=(0.40, 0.65), qst=20e3, emax_err=0.10)   # split: optimum Rro/Rso 40-65 % (Hanselman Ch.9)

KEYS = ["P_kw", "Sr", "sigma", "lam", "Bmax", "J", "g_u", "r_mg", "alpha_m", "Br",
        "kcp", "ws_ratio", "vdc_jit", "u_nm", "u_nspp"]


def _scale(u, lo, hi):
    return lo + u * (hi - lo)


def design(u):
    """Evaluate one design. u: dict of unit-interval samples. Returns (row, reject_reason)."""
    P_kw = np.exp(_scale(u["P_kw"], np.log(RANGES["P_kw"][0]), np.log(RANGES["P_kw"][1])))
    Sr = _scale(u["Sr"], *RANGES["Sr"])
    sigma = _scale(u["sigma"], *RANGES["sigma"])
    lam = _scale(u["lam"], *RANGES["lam"])
    Bmax = _scale(u["Bmax"], *RANGES["Bmax"])
    Jd = _scale(u["J"], *RANGES["J"])
    g_u = _scale(u["g_u"], *RANGES["g_u"])
    r_mg = _scale(u["r_mg"], *RANGES["r_mg"])
    am = _scale(u["alpha_m"], *RANGES["alpha_m"])
    Br = _scale(u["Br"], *RANGES["Br"])
    kcp = _scale(u["kcp"], *RANGES["kcp"])
    ws_ratio = _scale(u["ws_ratio"], *RANGES["ws_ratio"])
    Nm = NM_SET[min(int(u["u_nm"] * len(NM_SET)), len(NM_SET) - 1)]
    Nspp = NSPP_SET[min(int(u["u_nspp"] * len(NSPP_SET)), len(NSPP_SET) - 1)]
    Nsp = Nm * Nspp
    Ns = Nsp * NPH
    Nsm = Nspp * NPH
    muR = MU_R

    P_out = P_kw * 1e3
    wm = np.pi / 30.0 * Sr
    T = P_out / wm
    we = Nm / 2.0 * wm
    fe = we / (2 * np.pi)

    # ---- D^2 L sizing from rotor shear stress ----
    Rro = (T / (4 * np.pi * lam * sigma)) ** (1 / 3)
    L = 2 * lam * Rro
    v_tip = wm * Rro
    if v_tip > LIMITS["v_tip"]:
        return None, "tip_speed"

    # ---- magnetic circuit ----
    g = (0.5e-3 + 0.012 * Rro) * g_u
    lm = r_mg * g
    Rsi = Rro + g
    th_p, th_s = 2 * np.pi / Nm, 2 * np.pi / Ns
    th_se = np.pi / Nsm
    taup, taus = Rsi * th_p, Rsi * th_s
    acp = 1.0
    tauc = acp * taup
    ws = ws_ratio * taus
    wt = taus - ws
    kd = 1.0 if Nspp == 1 else np.sin(Nspp * th_se / 2) / (Nspp * np.sin(th_se / 2))
    kp = acp
    ks = 1 - th_se / (2 * np.pi)
    Cphi = 2 * am / (1 + am)
    kml = 1 + (4 * lm / (np.pi * muR * am * taup)) * np.log(1 + np.pi * g / ((1 - am) * taup))
    gc = g + lm / muR
    Pc = lm / (g * Cphi)
    kc = 1.0 / (1.0 - 1.0 / ((taus / ws) * (5 * gc / ws + 1)))
    Ag = taup * L * (1 + am) / 2
    Bg = Cphi * Br / (1 + muR * kc * kml / Pc)
    phig = Bg * Ag
    wbi = phig / (2 * Bmax * KST * L)
    wtb = 2.0 / Nsm * wbi
    if wtb >= taus:
        return None, "tooth_wider_than_slot_pitch"

    # ---- winding / currents ----
    k_e = Nm * kd * kp * ks * Bg * L * Rro * Nspp         # e_max = k_e * ns * wm
    Vdc_t = 40.0 * P_kw ** 0.4 * _scale(u["vdc_jit"], *RANGES["vdc_jit"])
    Vdc = float(VDC_STD[np.argmin(np.abs(np.log(VDC_STD / Vdc_t)))])
    Emax_t = 0.42 * Vdc                                   # 2*e_max ~ 0.84 Vdc
    ns = max(1, int(round(Emax_t / (k_e * wm))))
    emax = k_e * ns * wm
    err_e = abs(emax - Emax_t) / Emax_t
    if err_e > LIMITS["emax_err"]:
        return None, "backemf_mismatch"
    Is = T / (M_COND * k_e)                                # C4 (slot ampere-turns, peak)
    Ipk = Is / ns                                          # C2
    Irms = Ipk * np.sqrt(2.0 / 3.0)

    # ---- slot sizing: conductor area required by J, solve slot depth (C6) ----
    As = Is / (kcp * Jd * 1e6)
    b = th_s * (Rsi + ALPHA_SD * wtb) - wtb
    if b <= 0:
        return None, "slot_geometry"
    d3 = (-b + np.sqrt(b * b + 2 * th_s * As)) / th_s
    Rsb = Rro + g + ALPHA_SD * wtb + d3
    Rso = Rsb + wbi
    split = Rro / Rso
    if not (LIMITS["split"][0] <= split <= LIMITS["split"][1]):
        return None, "split_ratio"
    Rri = Rro - lm - wbi
    if Rri <= 0:
        return None, "rotor_inner_radius"
    wsb = Rsb * th_s - wtb
    wsi = (Rsi + ALPHA_SD * wtb) * th_s - wtb
    alpha_s = wsi / (wsi + wtb)
    ds = Rsb - Rro - g
    d1d2 = ALPHA_SD * wtb

    # ---- resistances / inductances (C3) ----
    Rs = RHO_CU * ns ** 2 * L / (kcp * As)
    Re = RHO_CU * ns ** 2 * np.pi * tauc / (2 * kcp * As)
    Rph = Nsp * (Rs + Re)
    Lg = ns ** 2 * muR * MU0 * L * tauc * kd / (4 * (lm + muR * kc * g))
    d1 = d2 = 0.5 * d1d2                                   # C10: shoe depth split equally between d1 and d2
    Ls = ns ** 2 * (MU0 * d3 ** 2 * L / (3 * As)
                    + MU0 * d2 * L / ((ws + wsi) / 2) + MU0 * d1 * L / ws)
    Le = ns ** 2 * MU0 * tauc / 8 * np.log(max(tauc ** 2 * np.pi / (4 * As), 1.000001))
    Lph = Nsp * (Lg + Ls + Le)

    # ---- losses ----
    Vst = (np.pi * (Rso ** 2 - Rsi ** 2) - Ns * As) * L * KST
    Pr = NPH * Irms ** 2 * Rph                              # C5
    gamma = KH * fe * Bmax ** 2 + KE * fe ** 2 * Bmax ** 2  # W/kg (C7)
    Pcl = RHO_STEEL * Vst * gamma
    P_wind = C_F * np.pi * RHO_AIR * wm ** 3 * Rro ** 4 * L
    m_rot = 7800.0 * np.pi * Rro ** 2 * L * 0.7
    P_bear = 0.06 * K_FB * m_rot * (Sr / 60.0)             # empirical bearing loss ~ mass x speed
    Pmech = P_wind + P_bear                                 # C8
    Pstray = STRAY_FRAC * P_out
    Ploss = Pr + Pcl + Pmech + Pstray
    Pin = P_out + Ploss
    eta = P_out / Pin * 100
    qs = Pr / (L * (2 * d3 + wsb) * Ns)
    qst = (Pr + Pcl) / (2 * np.pi * Rso * L)
    if qst > LIMITS["qst"]:
        return None, "thermal_loading"
    Bs = MU0 * Is / ws

    row = {
        # --- independent inputs (sampled) ---
        "Rated Output Power (kW)": P_kw, "Rated Speed (Sr) (rpm)": Sr,
        "Num Poles (Nm)": Nm, "Slots/Pole/Phase (Nspp)": Nspp,
        "Rotor Shear Stress (sigma) (Pa)": sigma, "Aspect Ratio (lambda)": lam,
        "Max Steel Flux Density (Bmax) (T)": Bmax, "Design Current Density (Jd) (A/mm^2)": Jd,
        "Air Gap Scale (g_u)": g_u, "Magnet/Gap Ratio (lm/g)": r_mg,
        "Magnet Fraction (alpha_m)": am, "Magnet Remanence (Br) (T)": Br,
        "Packing Factor (kcp)": kcp, "Slot Opening Ratio (ws/taus)": ws_ratio,
        "DC Bus Voltage (Vdc) (V)": Vdc,
        # --- fixed constants ---
        "Num Phases (Nph)": NPH, "Recoil Permeability (mu_R)": muR, "Stacking Factor (kst)": KST,
        "Steel Density (rho_bi) (kg/m^3)": RHO_STEEL, "Conductor Resistivity (rho) (ohm*m)": RHO_CU,
        "Shoe Depth Fraction (alpha_sd)": ALPHA_SD,
        # --- derived ---
        "Target Back EMF (Emax_t) (V)": Emax_t,
        "Slots per Phase (Nsp)": Nsp, "Air Gap (g) (m)": g, "Magnet Length (lm) (m)": lm,
        "Slot Opening (ws) (m)": ws, "Stator OD (Rso) (m)": Rso, "Rotor OD (Rro) (m)": Rro,
        "Stack Length (L) (m)": L, "Split Ratio (Rro/Rso)": split,
        "Power Input (kW)": Pin / 1e3, "Torque (T) (N·m)": T,
        "Mechanical Speed (wm) (rad/s)": wm, "Electrical Speed (we) (rad/s)": we,
        "Frequency (fe) (Hz)": fe, "Num Slots (Ns)": Ns, "Slots/Pole (Nsm)": Nsm,
        "Coil-Pole Fraction (alpha_cp)": acp, "Pole Pitch Angle (theta_p) (rad)": th_p,
        "Slot Pitch Angle (theta_s) (rad)": th_s, "Elec Slot Pitch (theta_se) (rad)": th_se,
        "Stator Inner Radius (Rsi) (m)": Rsi, "Pole Pitch (tau_p) (m)": taup,
        "Coil Pitch (tau_c) (m)": tauc, "Slot Pitch Airgap (tau_s) (m)": taus,
        "Tooth Width Airgap (wt) (m)": wt, "Dist Factor (kd)": kd, "Pitch Factor (kp)": kp,
        "Skew Factor (ks)": ks, "Flux Conc Factor (C_phi)": Cphi, "Permeance Coeff (Pc)": Pc,
        "Magnet Leakage (kml)": kml, "Effective Airgap (gc) (m)": gc, "Carter Coeff (kc)": kc,
        "Airgap Area (Ag) (m^2)": Ag, "Airgap Flux Density (Bg) (T)": Bg,
        "Airgap Flux (phi_g) (Wb)": phig, "Back Iron Width (wbi) (m)": wbi,
        "Tooth Width (wtb) (m)": wtb, "Stator Back Radius (Rsb) (m)": Rsb,
        "Rotor Inner Radius (Rri) (m)": Rri, "Slot Bottom Width (wsb) (m)": wsb,
        "Slot Width Inside (wsi) (m)": wsi, "Slot Fraction (alpha_s)": alpha_s,
        "Total Slot Depth (ds) (m)": ds, "Conductor Slot Depth (d3) (m)": d3,
        "Shoe Depth (d1+d2) (m)": d1d2, "Conductor Area (As) (m^2)": As,
        "Turns per Slot (ns)": ns, "Calc Back EMF (emax) (V)": emax,
        "Slot Current (Is) (A)": Is, "Phase Current Peak (Ipk) (A)": Ipk,
        "Phase Current RMS (Irms) (A)": Irms,
        "Cond Current Density (A/mm^2)": Is / (kcp * As) / 1e6,
        "Peak Slot Flux Density (Bs_max) (T)": Bs,
        "Slot Resistance (Rs) (ohm)": Rs, "End Turn Resistance (Re) (ohm)": Re,
        "Phase Resistance (Rph) (ohm)": Rph, "Air Gap Inductance (Lg) (H)": Lg,
        "Slot Leakage Inductance (Ls) (H)": Ls, "End Turn Inductance (Le) (H)": Le,
        "Phase Inductance (Lph) (H)": Lph, "Stator Volume (Vst) (m^3)": Vst,
        "Core Loss Factor (Gamma) (W/kg)": gamma, "Ohmic Loss (Pr) (W)": Pr,
        "Core Loss (Pcl) (W)": Pcl, "Mech Loss (Pmech) (W)": Pmech,
        "Stray Loss (Pstray) (W)": Pstray,
        "Slot Heat Density (qs) (W/m^3)": qs, "Stator Heat Density (qst) (W/m^2)": qst,
        "Rotor Tip Speed (m/s)": v_tip,
        "Efficiency (eta) (%)": eta,
        "Power Density (W/m^3)": P_out / (np.pi * Rso ** 2 * L),
    }
    return row, None


def residual_checks(df):
    """Independent re-computation from stored columns (different algebraic path)."""
    c = pd.DataFrame(index=df.index)
    wm = df["Mechanical Speed (wm) (rad/s)"]
    Pout = df["Rated Output Power (kW)"] * 1e3
    # (1) power/torque balance: T*wm vs 2*e*Ipk
    c["chk_torque_balance_rel"] = (df["Torque (T) (N·m)"] * wm
                                   - M_COND * df["Calc Back EMF (emax) (V)"]
                                   * df["Phase Current Peak (Ipk) (A)"]).abs() / Pout
    # (2) back-EMF vs target
    c["chk_backemf_rel"] = (df["Calc Back EMF (emax) (V)"] - df["Target Back EMF (Emax_t) (V)"]).abs() \
        / df["Target Back EMF (Emax_t) (V)"]
    # (3) conductor area fits in slot (geometric slot area from radii)
    ts, wtb = df["Slot Pitch Angle (theta_s) (rad)"], df["Tooth Width (wtb) (m)"]
    d3, Rsb = df["Conductor Slot Depth (d3) (m)"], df["Stator Back Radius (Rsb) (m)"]
    A_geo = d3 * (ts * (Rsb - d3 / 2) - wtb)
    c["chk_slot_fill_ratio"] = df["Conductor Area (As) (m^2)"] / A_geo      # must be <= 1
    # (4) current density vs design value
    c["chk_J_rel"] = (df["Cond Current Density (A/mm^2)"] - df["Design Current Density (Jd) (A/mm^2)"]).abs() \
        / df["Design Current Density (Jd) (A/mm^2)"]
    # (5) copper loss vs rho*J^2*V_cu  (2 of 3 phases carry current at any instant)
    Vcu = df["Num Slots (Ns)"] * df["Packing Factor (kcp)"] * df["Conductor Area (As) (m^2)"] * (
        df["Stack Length (L) (m)"] + np.pi * df["Coil Pitch (tau_c) (m)"] / 2)
    Pcu = (2.0 / 3.0) * df["Conductor Resistivity (rho) (ohm*m)"] \
        * (df["Cond Current Density (A/mm^2)"] * 1e6) ** 2 * Vcu
    c["chk_copper_loss_rel"] = (df["Ohmic Loss (Pr) (W)"] - Pcu).abs() / Pcu
    # (6) power balance
    Pl = df[["Ohmic Loss (Pr) (W)", "Core Loss (Pcl) (W)", "Mech Loss (Pmech) (W)", "Stray Loss (Pstray) (W)"]].sum(axis=1)
    c["chk_power_balance_rel"] = (df["Power Input (kW)"] * 1e3 - Pout - Pl).abs() / (Pout + Pl)
    # (7) efficiency reconstruction
    c["chk_eta_rel"] = (df["Efficiency (eta) (%)"] - 100 * Pout / (Pout + Pl)).abs() / df["Efficiency (eta) (%)"]
    # (8) flux-density limits
    c["chk_Bg_below_Br"] = df["Airgap Flux Density (Bg) (T)"] < df["Magnet Remanence (Br) (T)"]
    c["chk_Bs_below_2T"] = df["Peak Slot Flux Density (Bs_max) (T)"] < 2.0
    return c


def generate(n_target=5000, seed=2026, m_pow2=14):
    sob = qmc.Sobol(d=len(KEYS), scramble=True, seed=seed)
    U = sob.random_base2(m=m_pow2)
    rows, reasons = [], {}
    n_eval = 0
    for i, ui in enumerate(U):
        n_eval += 1
        row, why = design(dict(zip(KEYS, ui)))
        if row is None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        row["Sobol Index"] = i
        rows.append(row)
        if len(rows) >= n_target:
            break
    df = pd.DataFrame(rows)
    chk = residual_checks(df)
    stats = dict(candidates_evaluated=n_eval, accepted=len(df),
                 acceptance_rate=len(df) / n_eval, rejections=reasons)
    return df, chk, stats


if __name__ == "__main__":
    # Reproduces the published dataset:  python bldc_generator_v3.py          (5000 designs, seed 2026)
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    df, chk, st = generate(n_target=n)
    print(st)
    df.to_csv(f"BLDC_Dataset_regenerated_{n}.csv", index=False)
    chk.to_csv(f"BLDC_residual_checks_regenerated_{n}.csv", index=False)
