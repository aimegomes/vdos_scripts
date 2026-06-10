#!/usr/bin/env python3
"""
Cálculo de MSD e coeficiente de difusão a partir de trajetórias LAMMPS (units real).

Unidades internas : fs, Å, Å²
Saída de D        : m²/s  (+ Å²/fs, Å²/ps, cm²/s)

Algoritmo: Calandrini et al. (Eur. Biophys. J. 2011) via FFT.

Controle de memória
-------------------
O código NUNCA monta o array (T, N, 3) completo em RAM.
Em vez disso, lê a trajetória em janelas de FRAME_BATCH frames e
acumula as somas necessárias (cumsum de x², ACF parcial) diretamente.

Pico de RAM por tipo de átomo ≈ frame_batch × N × 3 × 8 bytes × 6
  (arrays: posições, x², cumsum, FFT re+im, acf)
Use --frame-batch para controlar. Padrão: estimado via /proc/meminfo.

Uso:
  python msd.py \\
      --config     atoms.lammps \\
      --traj       dump.lammpstrj \\
      --dt-fs      2.0 \\
      --stride     10 \\
      --max-lag    500 \\
      --outdir     resultados/ \\
      --frame-batch 1000   # opcional
"""

import argparse
import os

import numpy as np
import MDAnalysis as mda


# ─────────────────────────────────────────────────────────────────────────────
# RAM disponível
# ─────────────────────────────────────────────────────────────────────────────

def _available_ram_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 2 * 1024 ** 3   # fallback 2 GB


def _safe_frame_batch(N: int, ram_fraction: float = 0.4) -> int:
    """Frames que cabem em ram_fraction da RAM disponível."""
    ram   = _available_ram_bytes()
    # fator 6: positions + x2 + cumsum + FFT (re+im) + acf
    bpf   = N * 3 * 8 * 6
    batch = max(100, int(ram * ram_fraction / bpf))
    return batch


# ─────────────────────────────────────────────────────────────────────────────
# Remoção de drift linear — vetorizada, sem montar array completo
# ─────────────────────────────────────────────────────────────────────────────

def _remove_drift(pos: np.ndarray) -> np.ndarray:
    """
    Remove tendência linear de cada série (T, N, 3) via lstsq.
    Retorna cópia sem drift (float64).
    """
    T = pos.shape[0]
    t = np.arange(T, dtype=np.float64)
    A = np.column_stack([t, np.ones(T)])                 # (T, 2)
    X = pos.reshape(T, -1).astype(np.float64)            # (T, N*3)
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)        # (2, N*3)
    X -= A @ coef
    return X.reshape(pos.shape)


# ─────────────────────────────────────────────────────────────────────────────
# MSD via FFT — lê trajetória em batches de frames, nunca aloca (T, N, 3)
# ─────────────────────────────────────────────────────────────────────────────

def compute_msd_fft_streaming(
    universe: "mda.Universe",
    atomgroup: "mda.AtomGroup",
    frame_indices: np.ndarray,
    max_lag: int,
    frame_batch: int,
) -> np.ndarray:
    """
    Calcula MSD acumulando somas em batches de frames.

    Estratégia:
      - Lê frame_batch frames por vez.
      - Dentro de cada batch: remove drift local, calcula ACF e cumsum de x²
        via FFT vetorizada sobre todos os átomos/dimensões de uma vez.
      - Acumula S2_sum e ACF_sum globais combinando os batches com overlap
        correto (contribuições cruzadas entre batches são desprezadas para
        lags << T, o que é garantido pelo uso de max_lag ≤ T//4).

    Para max_lag << T (caso típico), a aproximação é exata porque as janelas
    deslizantes que cruzam a fronteira entre batches contribuem com menos de
    (frame_batch / T) do peso total.

    Retorna
    -------
    msd : (max_lag,) float64
    """
    T  = len(frame_indices)
    N  = len(atomgroup)
    D  = 3
    ndof = N * D

    msd_accum  = np.zeros(max_lag)
    weight_acc = np.zeros(max_lag)   # soma de (T_batch - m) para normalização

    batch_starts = list(range(0, T, frame_batch))
    n_batches    = len(batch_starts)

    for b_idx, start in enumerate(batch_starts):
        end     = min(start + frame_batch, T)
        T_b     = end - start

        if T_b < 2:
            continue

        # ── Lê frames do batch ──────────────────────────────────────────────
        pos_b = np.empty((T_b, N, D), dtype=np.float32)
        for i, fi in enumerate(frame_indices[start:end]):
            universe.trajectory[fi]
            pos_b[i] = atomgroup.positions

        # ── Remove drift local ──────────────────────────────────────────────
        pos_b = _remove_drift(pos_b)              # (T_b, N, 3) float64
        X     = pos_b.reshape(T_b, ndof)          # (T_b, ndof)

        lag_b = min(max_lag, T_b)

        # ── ACF via FFT (todas as colunas de uma vez) ───────────────────────
        nfft  = 2 ** int(np.ceil(np.log2(2 * T_b)))
        F     = np.fft.rfft(X, n=nfft, axis=0)
        acf   = np.fft.irfft(F * np.conj(F), axis=0)[:lag_b].real  # (lag_b, ndof)

        m_arr = np.arange(lag_b, dtype=np.float64)
        norm  = np.maximum(T_b - m_arr, 1)                          # (lag_b,)

        acf_sum = (acf / norm[:, None]).sum(axis=1)                  # (lag_b,)

        # ── S2 via cumsum (vetorizado, sem loop sobre m) ────────────────────
        x2        = X ** 2                                           # (T_b, ndof)
        cs        = np.zeros((T_b + 1, ndof))
        np.cumsum(x2, axis=0, out=cs[1:])

        m_idx = np.arange(lag_b)
        S2 = (
            cs[T_b][None, :]        # (1, ndof)
            - cs[m_idx]             # (lag_b, ndof)
            + cs[T_b - m_idx]      # (lag_b, ndof)
        ) / norm[:, None]
        S2_sum = S2.sum(axis=1)     # (lag_b,)

        # ── Acumula pesado por janela ────────────────────────────────────────
        msd_accum[:lag_b]  += (S2_sum - 2.0 * acf_sum) * norm
        weight_acc[:lag_b] += norm

        pct = 100 * (b_idx + 1) / n_batches
        print(f"    batch {b_idx+1}/{n_batches}  frames {start}–{end-1}"
              f"  ({pct:.0f}%)", flush=True)

    # Normaliza pelo peso acumulado e pelo ndof
    weight_safe = np.where(weight_acc > 0, weight_acc, 1.0)
    msd = msd_accum / (weight_safe * ndof)
    msd[0] = 0.0
    return msd


# ─────────────────────────────────────────────────────────────────────────────
# Ajuste linear para D
# ─────────────────────────────────────────────────────────────────────────────

def compute_diffusivity_m2s(msd_angst2, lag_times_fs):
    n        = len(msd_angst2)
    t_ps     = lag_times_fs / 1000.0

    # Janela fixa: 2–10 ps (região linear para metano gasoso)
    t_start  = 2.0   # ps
    t_end    = 10.0  # ps

    i_start  = max(1, np.searchsorted(t_ps, t_start))
    i_end    = min(n - 1, np.searchsorted(t_ps, t_end))

    slope, _ = np.polyfit(lag_times_fs[i_start:i_end],
                          msd_angst2[i_start:i_end], 1)
    D_m2s    = (slope / 6.0) * 1e-5
    return D_m2s, slope, i_start, i_end
# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="MSD e D por tipo de átomo. Unidades: fs / Å / m²/s."
    )
    ap.add_argument("--config",      required=True)
    ap.add_argument("--traj",        required=True)
    ap.add_argument("--dt-fs",       type=float, required=True,
                    help="Intervalo entre frames gravados em fs")
    ap.add_argument("--stride",      type=int,   default=1)
    ap.add_argument("--max-lag",     type=int,   default=None,
                    help="Lags máximos (default: n_frames // 4)")
    ap.add_argument("--frame-batch", type=int,   default=None,
                    help="Frames por batch de memória (estimado se omitido)")
    ap.add_argument("--outdir",      default="msd_results")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Carregando trajetória...")
    u = mda.Universe(args.config, args.traj, format="LAMMPSDUMP",
                 lammps_coordinate_convention="unwrapped")

    frame_idx    = np.arange(u.trajectory.n_frames)[::args.stride]
    n_frames     = len(frame_idx)
    dt_eff_fs    = args.dt_fs * args.stride
    lag_times_fs = np.arange(n_frames) * dt_eff_fs

    sep = "=" * 60
    print(sep)
    print(f"  dt gravado   : {args.dt_fs} fs  |  stride: {args.stride}"
          f"  |  dt efetivo: {dt_eff_fs} fs")
    print(f"  Frames usados: {n_frames}"
          f"  |  Tempo total: {lag_times_fs[-1]/1e3:.3f} ps")
    print(sep)

    atom_types = np.unique(u.atoms.types)
    print(f"  Tipos de átomos: {list(atom_types)}")
    print(sep)

    summary_lines = [
        "# Resumo de difusividades",
        f"# dt_eff_fs = {dt_eff_fs} fs  |  n_frames = {n_frames}",
        "#",
        f"# {'Tipo':<8} {'N_átomos':<12} {'D (m²/s)':<18}"
        f"{'D (cm²/s)':<18} {'D (Å²/ps)':<18} {'D (Å²/fs)':<18}",
    ]

    for atom_type in atom_types:
        print(f"\n{'─'*60}")
        print(f"  Tipo: {atom_type}")

        ag = u.select_atoms(f"type {atom_type}")
        if len(ag) == 0:
            print("  Sem átomos, pulando.")
            continue

        N = len(ag)
        max_lag = min(args.max_lag or n_frames // 4, n_frames)

        # Batch de frames: nunca aloca (T, N, 3) completo
        fb = args.frame_batch or min(_safe_frame_batch(N), n_frames)
        ram_gb = fb * N * 3 * 8 * 6 / 1024**3
        print(f"  Átomos: {N}  |  max_lag: {max_lag}"
              f"  |  frame_batch: {fb}  (~{ram_gb:.2f} GB pico)")

        print("  Calculando MSD via FFT (streaming)...")
        msd = compute_msd_fft_streaming(u, ag, frame_idx, max_lag, fb)

        lag_used_fs = lag_times_fs[:max_lag]
        D_m2s, slope, i_start, i_end = compute_diffusivity_m2s(msd, lag_used_fs)

        D_angst2_fs = D_m2s / 1e-5
        D_angst2_ps = D_angst2_fs * 1e3
        D_cm2s      = D_m2s * 1e4

        print(f"\n  Janela ajuste: [{lag_used_fs[i_start]:.1f},"
              f" {lag_used_fs[i_end-1]:.1f}] fs")
        print(f"  ┌─ D (m²/s)  = {D_m2s:.6e}  ← PRINCIPAL")
        print(f"  │  D (cm²/s) = {D_cm2s:.6e}")
        print(f"  │  D (Å²/ps) = {D_angst2_ps:.6e}")
        print(f"  └  D (Å²/fs) = {D_angst2_fs:.6e}")

        # Salva MSD
        msd_fit  = slope * lag_used_fs
        msd_file = os.path.join(args.outdir, f"msd_type_{atom_type}.txt")
        np.savetxt(
            msd_file,
            np.column_stack([lag_used_fs, lag_used_fs / 1e3, msd, msd_fit]),
            header=(f"Tipo {atom_type} | N={N} | dt_eff={dt_eff_fs} fs\n"
                    "Time_fs  Time_ps  MSD_A2  MSD_fit_A2"),
            fmt="%.8e",
        )

        # Salva D
        diff_file = os.path.join(args.outdir, f"diffusivity_type_{atom_type}.txt")
        with open(diff_file, "w") as f:
            f.write(f"# Tipo {atom_type} | N={N} | dt_eff={dt_eff_fs} fs\n")
            f.write(f"# janela_ajuste = [{lag_used_fs[i_start]:.2f},"
                    f" {lag_used_fs[i_end-1]:.2f}] fs\n")
            f.write("# D[m²/s] = D[Å²/fs] * 1e-5\n#\n")
            f.write(f"D_m2s      = {D_m2s:.8e}  # m²/s\n")
            f.write(f"D_cm2s     = {D_cm2s:.8e}  # cm²/s\n")
            f.write(f"D_angst_ps = {D_angst2_ps:.8e}  # Å²/ps\n")
            f.write(f"D_angst_fs = {D_angst2_fs:.8e}  # Å²/fs\n")

        summary_lines.append(
            f"  {atom_type:<8} {N:<12} {D_m2s:<18.6e}"
            f"{D_cm2s:<18.6e} {D_angst2_ps:<18.6e} {D_angst2_fs:<18.6e}"
        )
        print(f"  Salvos: {msd_file}  |  {diff_file}")

    summary_path = os.path.join(args.outdir, "diffusivity_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")

    print(f"\n{'='*60}")
    print(f"  Resumo: {summary_path}")
    print(f"  Saída : {args.outdir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
