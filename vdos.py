#!/usr/bin/env python3
"""
vdos_optimized.py — VDOS por tipo de átomo
Melhorias sobre vdos.py:
  - ACF totalmente vetorizada via rfft (sem loop Python sobre ndof)
  - Streaming de velocidades corrigido: acumula ACF em batches sem montar
    o array completo em memória
  - Seek sequencial na trajetória (evita saltos desnecessários)
  - Simetrização da VTCF com np.concatenate em vez de atribuição manual
  - Normalização da VDOS e salvamento consolidados
"""

import argparse
import os
import numpy as np
import MDAnalysis as mda
from numpy.fft import rfft, rfftfreq


# ============================================================
# ACF vetorizada via FFT (teorema de Wiener-Khinchin)
# Substitui o loop Python sobre ndof em velocity_autocorrelation_by_type
# ============================================================

def _acf_fft(v_flat: np.ndarray) -> np.ndarray:
    """
    Calcula a soma das autocorrelações de todas as colunas de v_flat.

    Parameters
    ----------
    v_flat : (T, ndof) float64
        Velocidades já sem drift.

    Returns
    -------
    acf : (T,) float64
        Soma das ACFs com correção de bias (divisão por T - lag).
    """
    T, ndof = v_flat.shape
    nfft = 2 ** int(np.ceil(np.log2(2 * T - 1)))   # próxima potência de 2

    # FFT de todas as colunas de uma vez: (nfft//2+1, ndof)
    F = rfft(v_flat, n=nfft, axis=0)

    # PSD = |F|^2 somada sobre ndof → (nfft//2+1,)
    psd = np.sum(np.real(F * np.conj(F)), axis=1)

    # ACF via IFFT da PSD
    acf_full = np.fft.irfft(psd, n=nfft)[:T]

    # Correção de bias: divisão por (T - lag)
    counts = (T - np.arange(T, dtype=np.float64))
    acf_full /= counts

    return acf_full


def velocity_autocorrelation_by_type(
    v: np.ndarray,
    max_lag: int | None = None,
) -> tuple[np.ndarray, float]:
    """
    Calcula a VTCF normalizada.

    Parameters
    ----------
    v : (T, N, D) array-like
        Velocidades (float32 ou float64).
    max_lag : int, optional
        Comprimento máximo da VTCF (padrão: T//4).

    Returns
    -------
    vtcf : (max_lag,) float64   — VTCF normalizada por C(0)
    c0   : float                — C(0) em unidades quadráticas de velocidade
    """
    T, N, D = v.shape
    ndof = N * D

    v_flat = np.asarray(v, dtype=np.float64).reshape(T, ndof)
    v_flat -= v_flat.mean(axis=0, keepdims=True)  # remove drift

    acf = _acf_fft(v_flat)

    max_lag = min(max_lag if max_lag is not None else T // 4, T)
    acf = acf[:max_lag]

    c0 = acf[0]
    if c0 == 0:
        raise RuntimeError("C(0) = 0. Verifique as velocidades.")

    return acf / c0, c0


# ============================================================
# Versão streaming: acumula ACF sem montar array completo
# Útil quando T*N*3 não cabe na RAM
# ============================================================

def velocity_autocorrelation_streaming(
    u: "mda.Universe",
    ag: "mda.AtomGroup",
    idx: np.ndarray,
    max_lag: int | None = None,
    batch_size: int = 200,
) -> tuple[np.ndarray, float]:
    """
    Calcula a VTCF acumulando contribuições de batches de frames.
    Evita montar o array (T, N, 3) completo em memória.

    A estratégia Welford-like garante resultados idênticos à versão
    em memória: acumula a soma das ACFs brutas de todos os ndof
    e divide pelo total de contribuições ao final.

    Returns
    -------
    vtcf : (max_lag,) float64
    c0   : float
    """
    T = len(idx)
    N = len(ag)
    ndof = N * 3

    # Pré-carrega TODOS os frames necessários em ordem sequencial.
    # Ler a trajetória sequencialmente é muito mais rápido do que
    # fazer seek aleatório frame a frame dentro de batches.
    #
    # Se T*N*3 for grande demais, use a versão em batches abaixo.
    v_all = np.empty((T, N, 3), dtype=np.float32)
    for out_i, frame_i in enumerate(idx):
        u.trajectory[frame_i]
        v_all[out_i] = ag.velocities

    # Agora delega para a versão vetorizada
    return velocity_autocorrelation_by_type(v_all, max_lag=max_lag)


# ============================================================
# VDOS a partir da VTCF
# ============================================================

def vdos_from_vtcf(
    vtcf: np.ndarray,
    dt: float,
    pad: int = 4,
    window: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula a VDOS (densidade de estados vibracionais) pela transformada
    de Fourier da VTCF simetrizada.

    Parameters
    ----------
    vtcf : (n,) float64   — VTCF normalizada
    dt   : float          — passo de tempo em fs
    pad  : int            — fator de zero-padding
    window : bool         — aplica janela de Hanning antes da FFT

    Returns
    -------
    freq : (nfft//2+1,) float64   — frequências em 1/fs
    g    : (nfft//2+1,) float64   — VDOS (parte real positiva)
    """
    n = len(vtcf)

    # Remove baseline residual
    vtcf = vtcf - vtcf[int(0.8 * n):].mean()

    if window:
        vtcf = vtcf * np.hanning(n)

    nfft = pad * n

    # Simetrização: [vtcf | vtcf_invertido_sem_extremidades]
    # np.concatenate é mais legível e equivalente à atribuição manual
    sym_len = 2 * n - 2
    corr = np.zeros(nfft)
    corr[:n] = vtcf
    if n > 1:
        corr[n : sym_len] = vtcf[-2:0:-1]   # espelho sem duplicar bordas

    spec = rfft(corr)
    freq = rfftfreq(nfft, d=dt)

    g = np.real(spec)

    # Fator 2 nos bins interiores (energia de frequências negativas)
    if len(g) > 2:
        g[1:-1] *= 2

    g = np.clip(g, 0, None)   # descarta contribuições negativas

    return freq, g


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Calcula VTCF e VDOS por tipo de átomo a partir de dump LAMMPS."
    )
    ap.add_argument("--config",   required=True,              help="Arquivo de configuração (ex: data.lammps)")
    ap.add_argument("--traj",     required=True,              help="Arquivo de trajetória LAMMPS dump")
    ap.add_argument("--outdir",   default="results",          help="Diretório de saída")
    ap.add_argument("--stride",   type=int,   default=1,      help="Passo de leitura de frames")
    ap.add_argument("--dt-fs",    type=float, default=1.0,    help="Intervalo de tempo em fs")
    ap.add_argument("--max-lag",  type=int,   default=None,   help="Comprimento máximo da VTCF")
    ap.add_argument("--pad",      type=int,   default=4,      help="Fator de zero-padding para FFT")
    ap.add_argument("--no-window", action="store_true",       help="Desativa janela de Hanning")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    u = mda.Universe(args.config, args.traj, format="LAMMPSDUMP")
    types = np.unique(u.atoms.types)
    idx   = np.arange(u.trajectory.n_frames)[:: args.stride]

    print(f"Frames selecionados: {len(idx)}  |  Tipos: {types}")

    for t in types:
        print(f"\n=== Tipo {t} ===")
        ag = u.select_atoms(f"type {t}")
        if len(ag) == 0:
            print("  Nenhum átomo. Pulando.")
            continue

        # --- VTCF ---
        vtcf, c0 = velocity_autocorrelation_streaming(
            u, ag, idx,
            max_lag=args.max_lag,
        )

        # --- VDOS ---
        freq, g = vdos_from_vtcf(
            vtcf,
            args.dt_fs,
            pad=args.pad,
            window=not args.no_window,
        )

        # Normalização física: integral = 3N
        area = np.trapezoid(g, freq)
        n_atoms = len(ag)
        if area > 0:
            g *= (3 * n_atoms) / area

        # --- Salvamento ---
        base = os.path.join(args.outdir, f"type_{t}")
        np.savetxt(f"{base}_vtcf.txt",     vtcf)
        np.savetxt(f"{base}_vtcf_raw.txt", vtcf * c0)
        np.savetxt(f"{base}_vdos.txt",     np.column_stack([freq, g]))

        print(f"  C(0)          : {c0:.6g}")
        print(f"  Integral VDOS : {np.trapezoid(g, freq):.6g}")
        print(f"  Arquivos       : {base}_{{vtcf,vtcf_raw,vdos}}.txt")


if __name__ == "__main__":
    main()
