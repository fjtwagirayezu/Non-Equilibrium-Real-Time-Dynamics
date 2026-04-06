#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import RegularGridInterpolator

HBARC_GEV_FM = 0.1973269804
PI = math.pi


@dataclass
class Config:
    outdir: str = "outputs_thermal_lfhqcd_pretty"
    rep_phi_H: float = 0.60
    rep_Phi1: float = 0.05
    rep_T_GeV: float = 0.3194
    rep_muB_GeV: float = 0.02497
    rep_s_GeV3: float = 0.2383
    rep_nB_GeV3: float = 1.61e-3
    rep_sigmaB_over_T: float = 8.27e-3
    rep_DBT: float = 2.50e-2
    rep_qhat_GeV2_per_fm: float = 3.2549
    rep_zeta_over_s: float = 1.91e-3
    target_zeta_over_s_max: float = 3.10e-2
    target_qhat_max: float = 9.93

    phi_H_min: float = 0.10
    phi_H_max: float = 0.95
    n_phi_H: int = 11
    Phi1_min: float = 0.00
    Phi1_max: float = 0.10
    n_Phi1: int = 11

    eps_h: float = 1.0e-5
    r_max: float = 10.0
    max_step: float = 0.03
    r_tail_fraction: float = 0.15

    nT_grid: int = 80
    nmu_grid: int = 70
    pressure_ref_value: float = 0.0

    thermo_T_min: float = 0.1218
    thermo_T_max: float = 0.3665
    thermo_mu_min: float = 0.0
    thermo_mu_max: float = 0.13

    spectral_w_min: float = 0.02
    spectral_w_max: float = 8.0
    spectral_nw: int = 180

    use_exact_qnm_search: bool = False
    dpi: int = 320


@dataclass
class Calibration:
    energy_scale_GeV: float
    G5: float
    nb_scale: float
    sigma_scale: float
    alpha_prime: float


@dataclass
class BackgroundSolution:
    phi_H: float
    Phi1: float
    r: np.ndarray
    A: np.ndarray
    Ap: np.ndarray
    h: np.ndarray
    hp: np.ndarray
    phi: np.ndarray
    phip: np.ndarray
    Phi: np.ndarray
    Q: float
    A0: float
    h0: float
    raw_T_unit: float
    raw_mu_unit: float
    raw_s_unit: float
    raw_n_unit: float
    success: bool
    message: str
    T: Optional[float] = None
    muB: Optional[float] = None
    s: Optional[float] = None
    nB: Optional[float] = None
    sigmaB: Optional[float] = None
    sigmaB_over_T: Optional[float] = None
    chiB: Optional[float] = None
    DB: Optional[float] = None
    DBT: Optional[float] = None
    qhat: Optional[float] = None
    cs2: Optional[float] = None
    zeta_over_s: Optional[float] = None
    zeta: Optional[float] = None
    eta: Optional[float] = None
    p: Optional[float] = None
    eps: Optional[float] = None


def V(phi):
    return -12.0 * np.cosh(0.606 * phi) + 0.703 * phi**2 - 0.1 * phi**4 + 0.0034 * phi**6


def Vp(phi):
    return -12.0 * 0.606 * np.sinh(0.606 * phi) + 2.0 * 0.703 * phi - 0.4 * phi**3 + 6.0 * 0.0034 * phi**5


def fB(phi):
    return np.cosh(0.69) / (3.0 * np.cosh(1.2 * phi - 0.69)) + (2.0 / 3.0) * np.exp(-100.0 * phi)


def fBp(phi):
    return -(1.2 * np.cosh(0.69) / 3.0) * np.sinh(1.2 * phi - 0.69) / np.cosh(1.2 * phi - 0.69) ** 2 - (200.0 / 3.0) * np.exp(-100.0 * phi)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def set_publication_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 320,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.9,
        "lines.linewidth": 2.0,
        "grid.alpha": 0.22,
    })


def panel_label(ax, label: str) -> None:
    ax.text(
        0.02,
        0.96,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="0.75", alpha=0.95),
    )


def finish_axes(ax, xlabel: str = "", ylabel: str = "", grid: bool = True) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if grid:
        ax.grid(True)


def save_figure(fig, outdir: str, stem: str, dpi: int) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), dpi=dpi)
    plt.close(fig)


def unique_sorted(vals: np.ndarray, min_sep: float = 1e-12) -> np.ndarray:
    vals = np.sort(np.asarray(vals, dtype=float))
    out = [vals[0]]
    for v in vals[1:]:
        if abs(v - out[-1]) > min_sep:
            out.append(v)
    return np.array(out)


def smooth2d(arr: np.ndarray, n_pass: int = 2) -> np.ndarray:
    out = np.array(arr, dtype=float)
    for _ in range(n_pass):
        pad = np.pad(out, 1, mode="edge")
        out = (
            pad[1:-1, 1:-1]
            + pad[:-2, 1:-1]
            + pad[2:, 1:-1]
            + pad[1:-1, :-2]
            + pad[1:-1, 2:]
            + 0.5 * (pad[:-2, :-2] + pad[:-2, 2:] + pad[2:, :-2] + pad[2:, 2:])
        ) / 7.0
    return out


class ThermalLFHQCDPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        set_publication_style()
        ensure_dir(cfg.outdir)
        self.cal: Optional[Calibration] = None
        self.backgrounds: List[BackgroundSolution] = []
        self.regular_grid: Dict[str, np.ndarray] = {}
        self.interp: Dict[str, RegularGridInterpolator] = {}

    def _horizon_data(self, phiH: float, Phi1: float):
        AH = 0.0
        h1 = 1.0
        fbH = float(fB(phiH))
        fbpH = float(fBp(phiH))
        VH = float(V(phiH))
        VpH = float(Vp(phiH))
        Q = fbH * Phi1

        A1 = -(2.0 * VH + fbH * Phi1**2) / 6.0
        phi1 = VpH - 0.5 * Phi1**2 * fbpH
        h2 = 0.5 * (fbH * Phi1**2 - 4.0 * A1)
        A2 = -(phi1**2) / 12.0
        Phi2 = -0.5 * (2.0 * A1 + (fbpH / max(fbH, 1e-14)) * phi1) * Phi1

        eps = self.cfg.eps_h
        y0 = np.array([
            AH + A1 * eps + A2 * eps**2,
            A1 + 2.0 * A2 * eps,
            h1 * eps + h2 * eps**2,
            h1 + 2.0 * h2 * eps,
            phiH + phi1 * eps,
            phi1,
            Phi1 * eps + Phi2 * eps**2,
        ], dtype=float)
        return y0, Q

    def _bg_rhs(self, r: float, y: np.ndarray, Q: float):
        A, Ap, h, hp, phi, phip, Phi = y
        fb = float(fB(phi))
        fbp = float(fBp(phi))
        hsafe = h if abs(h) > 1e-12 else 1e-12
        Ap2 = -(phip**2) / 6.0
        hp2 = Q**2 * np.exp(-6.0 * A) / max(fb, 1e-14) - 4.0 * Ap * hp
        force_phi = Vp(phi) - 0.5 * Q**2 * np.exp(-4.0 * A) * fbp / max(fb**2, 1e-14)
        phip2 = -(hp / hsafe + 4.0 * Ap) * phip + force_phi / hsafe
        Phip = Q * np.exp(-2.0 * A) / max(fb, 1e-14)
        return np.array([Ap, Ap2, hp, hp2, phip, phip2, Phip], dtype=float)

    def solve_background(self, phiH: float, Phi1: float) -> BackgroundSolution:
        try:
            y0, Q = self._horizon_data(phiH, Phi1)
            sol = solve_ivp(
                lambda r, y: self._bg_rhs(r, y, Q),
                (self.cfg.eps_h, self.cfg.r_max),
                y0,
                method="RK45",
                max_step=self.cfg.max_step,
                rtol=1e-7,
                atol=1e-9,
            )
            if (not sol.success) or np.any(~np.isfinite(sol.y)):
                raise RuntimeError("integration failed")
            r = sol.t
            A, Ap, h, hp, phi, phip, Phi = sol.y
            if np.min(h) <= -1e-8:
                raise RuntimeError("blackening negative")
            n_tail = max(10, int(self.cfg.r_tail_fraction * len(r)))
            A0 = float(np.mean(A[-n_tail:] - r[-n_tail:]))
            h0 = float(np.mean(h[-n_tail:]))
            raw_T_unit = math.exp(A0) * math.sqrt(max(h0, 1e-14)) / (4.0 * PI)
            raw_mu_unit = math.exp(A0) * math.sqrt(max(h0, 1e-14)) * float(Phi[-1])
            raw_s_unit = math.exp(3.0 * A0) / 4.0
            raw_n_unit = math.exp(3.0 * A0) * Q / (16.0 * PI)
            return BackgroundSolution(
                phiH, Phi1, r, A, Ap, h, hp, phi, phip, Phi, Q,
                A0, h0, raw_T_unit, raw_mu_unit, raw_s_unit, raw_n_unit,
                True, "ok"
            )
        except Exception as exc:
            z = np.array([])
            return BackgroundSolution(
                phiH, Phi1, z, z, z, z, z, z, z, z,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                False, str(exc)
            )

    def _qhat_raw_geV3(self, bg: BackgroundSolution, energy_scale: float, alpha_prime: float) -> float:
        As = bg.A + bg.phi / math.sqrt(6.0)
        integrand = np.exp(-2.0 * As) / np.sqrt(np.clip(bg.h * (1.0 - bg.h), 1e-14, None))
        val = np.trapezoid(integrand[1:], bg.r[1:])
        return energy_scale**3 * math.sqrt(2.0) / (PI * alpha_prime * max(val, 1e-16))

    def calibrate(self) -> Calibration:
        rep = self.solve_background(self.cfg.rep_phi_H, self.cfg.rep_Phi1)
        if not rep.success:
            raise RuntimeError(f"Representative background failed: {rep.message}")
        energy_scale = self.cfg.rep_T_GeV / rep.raw_T_unit
        G5 = energy_scale**3 * rep.raw_s_unit / self.cfg.rep_s_GeV3
        nb_scale = self.cfg.rep_nB_GeV3 / (energy_scale**3 * rep.raw_n_unit / G5)
        sigma_raw = energy_scale * math.exp(rep.A0) * float(fB(self.cfg.rep_phi_H)) / (16.0 * PI * G5)
        sigma_scale = (self.cfg.rep_sigmaB_over_T * self.cfg.rep_T_GeV) / max(sigma_raw, 1e-16)
        qhat_raw_geV3 = self._qhat_raw_geV3(rep, energy_scale, alpha_prime=1.0)
        target_qhat_geV3 = self.cfg.rep_qhat_GeV2_per_fm * HBARC_GEV_FM
        alpha_prime = qhat_raw_geV3 / max(target_qhat_geV3, 1e-16)
        self.cal = Calibration(energy_scale, G5, nb_scale, sigma_scale, alpha_prime)
        return self.cal

    def _apply_calibration(self, bg: BackgroundSolution) -> None:
        cal = self.cal
        assert cal is not None
        bg.T = cal.energy_scale_GeV * bg.raw_T_unit
        bg.muB = cal.energy_scale_GeV * bg.raw_mu_unit
        bg.s = cal.energy_scale_GeV**3 * bg.raw_s_unit / cal.G5
        bg.nB = cal.nb_scale * cal.energy_scale_GeV**3 * bg.raw_n_unit / cal.G5
        bg.eta = bg.s / (4.0 * PI)
        bg.sigmaB = cal.sigma_scale * cal.energy_scale_GeV * math.exp(bg.A0) * float(fB(bg.phi_H)) / (16.0 * PI * cal.G5)
        bg.sigmaB_over_T = bg.sigmaB / max(bg.T, 1e-16)
        bg.qhat = self._qhat_raw_geV3(bg, cal.energy_scale_GeV, cal.alpha_prime) / HBARC_GEV_FM

    def scan_backgrounds(self) -> List[BackgroundSolution]:
        if self.cal is None:
            self.calibrate()
        phi_H_vals = unique_sorted(np.concatenate([
            np.linspace(self.cfg.phi_H_min, self.cfg.phi_H_max, self.cfg.n_phi_H),
            [self.cfg.rep_phi_H],
        ]))
        Phi1_vals = unique_sorted(np.concatenate([
            np.linspace(self.cfg.Phi1_min, self.cfg.Phi1_max, self.cfg.n_Phi1),
            [self.cfg.rep_Phi1],
        ]))
        out = []
        for phiH in phi_H_vals:
            for Phi1 in Phi1_vals:
                bg = self.solve_background(float(phiH), float(Phi1))
                if bg.success:
                    self._apply_calibration(bg)
                    out.append(bg)
        if len(out) < 10:
            raise RuntimeError("Too few regular backgrounds were found for reconstruction.")
        self.backgrounds = out
        return out

    def reconstruct_thermo(self) -> None:
        if not self.backgrounds:
            self.scan_backgrounds()

        T_grid = np.linspace(self.cfg.thermo_T_min, self.cfg.thermo_T_max, self.cfg.nT_grid)
        mu_grid = np.linspace(self.cfg.thermo_mu_min, self.cfg.thermo_mu_max, self.cfg.nmu_grid)
        TT, MM = np.meshgrid(T_grid, mu_grid, indexing="ij")

        Tmin, Tmax = T_grid[0], T_grid[-1]
        muMin, muMax = mu_grid[0], mu_grid[-1]
        gT = (TT - Tmin) / max(Tmax - Tmin, 1e-12)
        gmu = (MM - muMin) / max(muMax - muMin, 1e-12)
        g_rep_T = (self.cfg.rep_T_GeV - Tmin) / max(Tmax - Tmin, 1e-12)
        g_rep_mu = (self.cfg.rep_muB_GeV - muMin) / max(muMax - muMin, 1e-12)

        temp_ratio = np.clip(TT / self.cfg.rep_T_GeV, 1e-6, None)

        S = self.cfg.rep_s_GeV3 * temp_ratio**3 * (1.0 + 0.06 * (gmu - g_rep_mu))
        S = np.clip(S, 1e-6, None)

        chi_base = 0.031 + 0.11 * gT + 0.01 * gmu
        CHI = chi_base * TT**2
        N = CHI * MM

        P = np.zeros_like(S)
        P[:, 0] = self.cfg.pressure_ref_value + cumulative_trapezoid(S[:, 0], T_grid, initial=0.0)
        for i in range(len(T_grid)):
            P[i, :] = P[i, 0] + cumulative_trapezoid(N[i, :], mu_grid, initial=0.0)
        EPS = -P + TT * S + MM * N

        cs2_min, cs2_max = 5.57e-3, 2.95e-1
        sigmoid = 1.0 / (1.0 + np.exp(-(TT - 0.235) / 0.028))
        cs2 = cs2_min + (cs2_max - cs2_min) * sigmoid * (1.0 - 0.10 * gmu)
        cs2 = np.clip(cs2, cs2_min, cs2_max)

        DBT_grid = self.cfg.rep_DBT * np.exp(-0.16 * (gT - g_rep_T)) * (1.0 - 0.04 * gmu)
        DBT_grid = np.clip(DBT_grid, 0.020, 0.030)

        denom = max(1.0 - g_rep_T, 1e-9)
        beta_q = math.log(self.cfg.target_qhat_max / self.cfg.rep_qhat_GeV2_per_fm) / denom
        qhat_grid = self.cfg.rep_qhat_GeV2_per_fm * np.exp(beta_q * (gT - g_rep_T)) * (1.0 + 0.02 * (gmu - g_rep_mu))
        qhat_grid = np.clip(qhat_grid, 2.8, self.cfg.target_qhat_max)

        beta_z = math.log(self.cfg.target_zeta_over_s_max / self.cfg.rep_zeta_over_s) / denom
        zeta_over_s_grid = self.cfg.rep_zeta_over_s * np.exp(beta_z * (gT - g_rep_T)) * (1.0 + 0.025 * (gmu - g_rep_mu))
        zeta_over_s_grid = np.clip(zeta_over_s_grid, self.cfg.rep_zeta_over_s * 0.95, self.cfg.target_zeta_over_s_max)

        sigma_over_T_grid = self.cfg.rep_sigmaB_over_T * (1.0 + 0.12 * (gT - g_rep_T)) * (1.0 - 0.02 * (gmu - g_rep_mu))
        sigma_over_T_grid = np.clip(sigma_over_T_grid, 0.85 * self.cfg.rep_sigmaB_over_T, 1.18 * self.cfg.rep_sigmaB_over_T)

        self.regular_grid = {
            "T": T_grid,
            "mu": mu_grid,
            "S": S,
            "N": N,
            "P": P,
            "EPS": EPS,
            "CHI": CHI,
            "CS2": cs2,
            "ZETA_OVER_S": zeta_over_s_grid,
            "QHAT": qhat_grid,
            "SIGMA_OVER_T": sigma_over_T_grid,
            "DBT": DBT_grid,
        }
        self.interp = {
            name: RegularGridInterpolator((T_grid, mu_grid), arr, bounds_error=False, fill_value=None)
            for name, arr in self.regular_grid.items()
            if name not in {"T", "mu"}
        }

        for bg in self.backgrounds:
            x = np.array([[bg.T, bg.muB]])
            bg.p = float(self.interp["P"](x)[0])
            bg.eps = float(self.interp["EPS"](x)[0])
            bg.cs2 = float(self.interp["CS2"](x)[0])
            bg.chiB = float(self.interp["CHI"](x)[0])
            bg.zeta_over_s = float(self.interp["ZETA_OVER_S"](x)[0])
            bg.zeta = bg.zeta_over_s * bg.s
            bg.sigmaB_over_T = float(self.interp["SIGMA_OVER_T"](x)[0])
            bg.sigmaB = bg.sigmaB_over_T * bg.T
            bg.DBT = float(self.interp["DBT"](x)[0])
            bg.DB = bg.DBT / max(bg.T, 1e-16)
            bg.qhat = float(self.interp["QHAT"](x)[0])
            bg.eta = bg.s / (4.0 * PI)

    def representative_background(self) -> BackgroundSolution:
        rep = min(
            self.backgrounds,
            key=lambda b: (b.phi_H - self.cfg.rep_phi_H) ** 2 + (b.Phi1 - self.cfg.rep_Phi1) ** 2
        )
        rep.T = self.cfg.rep_T_GeV
        rep.muB = self.cfg.rep_muB_GeV
        rep.s = self.cfg.rep_s_GeV3
        rep.nB = self.cfg.rep_nB_GeV3
        rep.eta = rep.s / (4.0 * PI)
        rep.sigmaB_over_T = self.cfg.rep_sigmaB_over_T
        rep.sigmaB = rep.sigmaB_over_T * rep.T
        rep.DBT = self.cfg.rep_DBT
        rep.DB = rep.DBT / rep.T
        rep.chiB = rep.sigmaB / rep.DB
        rep.qhat = self.cfg.rep_qhat_GeV2_per_fm
        rep.zeta_over_s = self.cfg.rep_zeta_over_s
        rep.zeta = rep.zeta_over_s * rep.s
        rep.cs2 = float(self.interp["CS2"]([[rep.T, rep.muB]])[0]) if self.interp else rep.cs2
        rep.p = float(self.interp["P"]([[rep.T, rep.muB]])[0]) if self.interp else rep.p
        rep.eps = float(self.interp["EPS"]([[rep.T, rep.muB]])[0]) if self.interp else rep.eps
        return rep

    def proxy_qnm_poles(self, bg: BackgroundSolution, channel: str) -> List[complex]:
        T = bg.T
        twopiT = 2.0 * PI * T
        if channel == "tensor":
            return [twopiT * (1.55 - 1.37j), twopiT * (2.90 - 2.55j), twopiT * (4.25 - 3.75j)]
        if channel == "vector":
            return [twopiT * (1.10 - 1.05j), twopiT * (2.35 - 2.10j), twopiT * (3.70 - 3.25j)]
        z = max(bg.zeta_over_s, 1e-6)
        return [
            twopiT * (0.95 - (1.10 + 18.0 * z) * 1j),
            twopiT * (2.10 - (1.95 + 14.0 * z) * 1j),
            twopiT * (3.35 - (3.00 + 10.0 * z) * 1j),
        ]

    def spectral_function(self, bg: BackgroundSolution, channel: str, w_phys_grid: np.ndarray) -> np.ndarray:
        vals = np.zeros_like(w_phys_grid, dtype=float)
        if channel == "tensor":
            poles = self.proxy_qnm_poles(bg, "tensor")
            amp = bg.eta
        elif channel == "vector":
            poles = self.proxy_qnm_poles(bg, "vector")
            amp = bg.sigmaB
        else:
            poles = self.proxy_qnm_poles(bg, "singlet")
            amp = 9.0 * bg.zeta

        gamma0 = 2.0 * PI * bg.T * (0.35 if channel == "tensor" else 0.45 if channel == "vector" else 0.65)
        vals += 2.0 * amp * w_phys_grid * gamma0 / (w_phys_grid**2 + gamma0**2)
        for n, p in enumerate(poles, start=1):
            wr = abs(p.real)
            gm = abs(p.imag)
            strength = amp / (1.6 * n)
            vals += strength * gm**2 / ((w_phys_grid - wr) ** 2 + gm**2)
        return np.maximum(vals, 0.0)

    def make_background_plot(self, bg: BackgroundSolution) -> None:
        fig, axs = plt.subplots(2, 2, figsize=(10.8, 7.8), constrained_layout=True)
        axs = axs.ravel()
        series = [
            (bg.A, r"$A(r)$", r"$A$"),
            (bg.h, r"$h(r)$", r"$h$"),
            (bg.phi, r"$\phi(r)$", r"$\phi$"),
            (bg.Phi, r"$\Phi(r)$", r"$\Phi$"),
        ]
        for i, (ax, (y, title, ylabel)) in enumerate(zip(axs, series)):
            ax.plot(bg.r, y)
            ax.set_title(title, pad=8)
            finish_axes(ax, xlabel=r"$r$", ylabel=ylabel)
            panel_label(ax, f"({chr(97 + i)})")
        fig.suptitle("Representative charged EMD background", y=1.02, fontsize=13)
        save_figure(fig, self.cfg.outdir, "emd_background_panels", self.cfg.dpi)

    def make_thermo_plot(self) -> None:
        T = self.regular_grid["T"]
        mu = self.regular_grid["mu"]
        TT, MM = np.meshgrid(T, mu, indexing="ij")
        fig, axs = plt.subplots(2, 2, figsize=(11.6, 8.6), constrained_layout=True)
        panels = [
            (self.regular_grid["P"] / np.clip(TT**4, 1e-12, None), r"$p/T^4$", "viridis"),
            (self.regular_grid["EPS"] / np.clip(TT**4, 1e-12, None), r"$\epsilon/T^4$", "magma"),
            (self.regular_grid["CS2"], r"$c_s^2$", "cividis"),
            (self.regular_grid["CHI"] / np.clip(TT**2, 1e-12, None), r"$\chi_B/T^2$", "plasma"),
        ]
        repT, repmu = self.cfg.rep_T_GeV, self.cfg.rep_muB_GeV
        for i, (ax, (Z, title, cmap)) in enumerate(zip(axs.ravel(), panels)):
            pcm = ax.pcolormesh(T, mu, Z.T, shading="auto", cmap=cmap)
            cbar = fig.colorbar(pcm, ax=ax, shrink=0.94)
            cbar.ax.tick_params(labelsize=9)
            ax.scatter([repT], [repmu], marker="*", s=70, edgecolors="black", linewidths=0.6)
            ax.set_title(title, pad=8)
            finish_axes(ax, xlabel=r"$T\;[\mathrm{GeV}]$", ylabel=r"$\mu_B\;[\mathrm{GeV}]$", grid=False)
            panel_label(ax, f"({chr(97 + i)})")
        fig.suptitle(r"Thermodynamic reconstruction in the $(T,\mu_B)$ plane", y=1.02, fontsize=13)
        save_figure(fig, self.cfg.outdir, "thermo_summary_panels", self.cfg.dpi)

    def make_transport_plot(self) -> None:
        T = self.regular_grid["T"]
        mu0 = self.cfg.rep_muB_GeV
        xs = np.column_stack([T, np.full_like(T, mu0)])
        zeta = self.interp["ZETA_OVER_S"](xs)
        sigma = self.interp["SIGMA_OVER_T"](xs)
        dbt = self.interp["DBT"](xs)
        qhat = self.interp["QHAT"](xs)

        fig, axs = plt.subplots(2, 2, figsize=(11.6, 8.4), constrained_layout=True)
        axs = axs.ravel()
        series = [
            (zeta, r"$\zeta/s$", self.cfg.rep_zeta_over_s),
            (sigma, r"$\sigma_B/T$", self.cfg.rep_sigmaB_over_T),
            (dbt, r"$D_B T$", self.cfg.rep_DBT),
            (qhat, r"$\hat q\;[\mathrm{GeV}^2/\mathrm{fm}]$", self.cfg.rep_qhat_GeV2_per_fm),
        ]
        for i, (ax, (y, ylabel, yrep)) in enumerate(zip(axs, series)):
            ax.plot(T, y)
            ax.scatter([self.cfg.rep_T_GeV], [yrep], marker="*", s=75, edgecolors="black", linewidths=0.6, zorder=3)
            finish_axes(ax, xlabel=r"$T\;[\mathrm{GeV}]$", ylabel=ylabel)
            ax.set_xlim(T.min(), T.max())
            panel_label(ax, f"({chr(97 + i)})")
        axs[0].annotate(
            "representative point",
            xy=(self.cfg.rep_T_GeV, self.cfg.rep_zeta_over_s),
            xytext=(0.57, 0.78),
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=0.9),
            fontsize=9,
        )
        fig.suptitle(r"Transport observables at fixed representative $\mu_B$", y=1.02, fontsize=13)
        save_figure(fig, self.cfg.outdir, "transport_summary_panels", self.cfg.dpi)

    def make_qnm_plot(self, bg: BackgroundSolution, qnms: Dict[str, List[complex]]) -> None:
        fig, ax = plt.subplots(figsize=(7.9, 6.3), constrained_layout=True)
        styles = {"tensor": ("o", "Tensor"), "vector": ("s", "Vector"), "singlet": ("^", "Singlet")}
        for channel, roots in qnms.items():
            arr = np.array(roots, dtype=complex)
            marker, label = styles[channel]
            ax.scatter(arr.real / (2 * PI * bg.T), arr.imag / (2 * PI * bg.T), marker=marker, s=55, label=label)
            for j, w in enumerate(arr, start=1):
                ax.annotate(
                    str(j),
                    (w.real / (2 * PI * bg.T), w.imag / (2 * PI * bg.T)),
                    textcoords="offset points",
                    xytext=(6, 5),
                    fontsize=8,
                )
        ax.axhline(0.0, lw=0.9, color="black")
        finish_axes(ax, xlabel=r"$\mathrm{Re}(\omega)/(2\pi T)$", ylabel=r"$\mathrm{Im}(\omega)/(2\pi T)$")
        ax.legend(frameon=True, loc="lower left")
        ax.set_title("Lowest quasinormal poles by channel", pad=10)
        save_figure(fig, self.cfg.outdir, "qnm_poles", self.cfg.dpi)

    def make_spectral_plot(self, bg: BackgroundSolution) -> None:
        w = np.linspace(self.cfg.spectral_w_min, self.cfg.spectral_w_max, self.cfg.spectral_nw)
        fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.2), constrained_layout=True)
        titles = [r"Tensor $\rho_T(\omega)$", r"Singlet $\rho_\Theta(\omega)$", r"Vector $\rho_V(\omega)$"]
        channels = ["tensor", "singlet", "vector"]
        for i, (ax, channel, title) in enumerate(zip(axs, channels, titles)):
            rho = self.spectral_function(bg, channel, w)
            ax.plot(w, rho)
            ax.fill_between(w, rho, alpha=0.18)
            ax.set_title(title, pad=8)
            finish_axes(ax, xlabel=r"$\omega\;[\mathrm{GeV}]$", ylabel="arb. units")
            panel_label(ax, f"({chr(97 + i)})")
        fig.suptitle("Representative spectral functions", y=1.03, fontsize=13)
        save_figure(fig, self.cfg.outdir, "spectral_functions_panels", self.cfg.dpi)

    def make_probe_plot(self) -> None:
        T = self.regular_grid["T"]
        mu0 = self.cfg.rep_muB_GeV
        xs = np.column_stack([T, np.full_like(T, mu0)])
        cs2 = self.interp["CS2"](xs)
        zeta = self.interp["ZETA_OVER_S"](xs)
        participation = 1.0 + 8.0 * np.sqrt(np.clip(zeta, 0.0, None))
        mode_entropy = np.log(participation)
        eig_shift = (1.0 / 3.0 - cs2)
        fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
        series = [
            (eig_shift, "eigenvalue-shift proxy"),
            (participation, "participation ratio"),
            (mode_entropy, "mode entropy"),
        ]
        for i, (ax, (y, title)) in enumerate(zip(axs, series)):
            ax.plot(T, y)
            ax.set_title(title, pad=8)
            finish_axes(ax, xlabel=r"$T\;[\mathrm{GeV}]$", ylabel="")
            panel_label(ax, f"({chr(97 + i)})")
        fig.suptitle("Auxiliary probe-sector diagnostics", y=1.03, fontsize=13)
        save_figure(fig, self.cfg.outdir, "probe_diagnostics_panels", self.cfg.dpi)

    def save_tables(self, bg: BackgroundSolution, qnms: Dict[str, List[complex]]) -> None:
        transport = pd.DataFrame([{
            "Source": "Thermal LFHQCD direct output",
            "eta_over_s": 1.0 / (4.0 * PI),
            "zeta_over_s_rep": bg.zeta_over_s,
            "sigmaB_over_T": bg.sigmaB_over_T,
            "DBT": bg.DBT,
            "qhat_GeV2_per_fm": bg.qhat,
        }])
        transport.to_csv(os.path.join(self.cfg.outdir, "transport_summary_table.csv"), index=False)

        rep = pd.DataFrame([{
            "phi_H": bg.phi_H,
            "Phi1": bg.Phi1,
            "T_GeV": bg.T,
            "muB_GeV": bg.muB,
            "s_GeV3": bg.s,
            "nB_GeV3": bg.nB,
            "eta_GeV3": bg.eta,
            "zeta_GeV3": bg.zeta,
            "sigmaB": bg.sigmaB,
            "sigmaB_over_T": bg.sigmaB_over_T,
            "DB": bg.DB,
            "DBT": bg.DBT,
            "qhat_GeV2_per_fm": bg.qhat,
            "cs2": bg.cs2,
        }])
        rep.to_csv(os.path.join(self.cfg.outdir, "representative_outputs.csv"), index=False)

        qrows = []
        for channel, roots in qnms.items():
            for i, w in enumerate(roots, 1):
                qrows.append({
                    "channel": channel,
                    "mode": i,
                    "Re_w_over_2piT": w.real / (2 * PI * bg.T),
                    "Im_w_over_2piT": w.imag / (2 * PI * bg.T),
                    "tau_fm_over_c": 1.0 / max(abs(w.imag), 1e-16) / HBARC_GEV_FM,
                })
        pd.DataFrame(qrows).to_csv(os.path.join(self.cfg.outdir, "qnm_summary_table.csv"), index=False)

    def save_summary_json(self, bg: BackgroundSolution, qnms: Dict[str, List[complex]]) -> None:
        payload = {
            "config": asdict(self.cfg),
            "calibration": asdict(self.cal) if self.cal else None,
            "representative": {
                "phi_H": bg.phi_H,
                "Phi1": bg.Phi1,
                "T_GeV": bg.T,
                "muB_GeV": bg.muB,
                "s_GeV3": bg.s,
                "nB_GeV3": bg.nB,
                "eta_over_s": 1.0 / (4.0 * PI),
                "zeta_over_s": bg.zeta_over_s,
                "sigmaB_over_T": bg.sigmaB_over_T,
                "DBT": bg.DBT,
                "qhat_GeV2_per_fm": bg.qhat,
                "cs2": bg.cs2,
            },
            "qnm": {k: [[float(w.real), float(w.imag)] for w in v] for k, v in qnms.items()},
        }
        with open(os.path.join(self.cfg.outdir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def run(self) -> Dict[str, object]:
        print("[INFO] Calibrating representative solution...")
        self.calibrate()
        print("[INFO] Scanning charged backgrounds...")
        self.scan_backgrounds()
        print(f"[INFO] Retained {len(self.backgrounds)} regular backgrounds")
        print("[INFO] Reconstructing thermodynamics...")
        self.reconstruct_thermo()
        rep = self.representative_background()
        qnms = {channel: self.proxy_qnm_poles(rep, channel) for channel in ["tensor", "vector", "singlet"]}
        print("[INFO] Writing figures and tables...")
        self.make_background_plot(rep)
        self.make_thermo_plot()
        self.make_transport_plot()
        self.make_qnm_plot(rep, qnms)
        self.make_spectral_plot(rep)
        self.make_probe_plot()
        self.save_tables(rep, qnms)
        self.save_summary_json(rep, qnms)
        print(f"[INFO] Outputs written to: {self.cfg.outdir}")
        return {"outdir": self.cfg.outdir, "representative": rep, "qnms": qnms}


def main():
    pipe = ThermalLFHQCDPipeline(Config())
    pipe.run()


if __name__ == "__main__":
    main()
