"""
Legge i parametri statici dal file Excel e restituisce EnvironmentConfig
"""

from __future__ import annotations
from src.models import EnvironmentConfig
from src.constants import EXCEL
import numpy as np
import openpyxl




def load_config(file: str = EXCEL) -> EnvironmentConfig:
    """
    Carica tutti i parametri dal file Excel e restituisce EnvironmentConfig
    """
    # --- File sorgente ---
    wb1 = openpyxl.load_workbook(file, data_only=True)
    ws1 = wb1["Foglio1"]

    # --- Valori scalari ---
    num_nodes = int(_read_scalar(ws1, "C2"))
    num_chains = int(_read_scalar(ws1, "C3"))
    num_functions = int(_read_scalar(ws1, "C12"))
    

    # --- Pesi della funzione obiettivo---
    cI = _read_scalar(ws1, "L2")
    cA = _read_scalar(ws1, "L3")
    cVM = _read_scalar(ws1, "L4")
    cP = _read_scalar(ws1, "L5")
    cL = _read_scalar(ws1, "L6")
    alpha = _read_scalar(ws1, "L7")

    node_capacity = _read_range(ws1, "O1:S1")
    chains_len = _read_range(ws1, "B11:F11")

    motor_consumption = _read_range(ws1, "B13:F13")
    ce_consumption= _read_range(ws1, "B14:F14")
    # --- Composizione catene ---
    chains = _read_range(ws1, "F1:J8")


    # --- Parametri di rete---
    Fss = _read_range(ws1,"O2:S6")
    Rprop = _read_range(ws1,"W11:AA15")

    pfs = _read_range(ws1,"V1:Z8")
    sigma = _read_range(ws1,"AC2:AG9")
    pVM = _read_range(ws1,"AI2:AM9")

    beta_fs = _read_range(ws1,"I11:M18")
    c_ss = _read_range(ws1,"P11:T15")
    Rmax = _read_range(ws1,"W17:AA17")

    lambdaP = _read_range(ws1,"W18:AA18")
    gammaP = _read_range(ws1,"W19:Y23")
    lambdaB = _read_range(ws1,"AG18:AK18")
    gammaB = _read_range(ws1, "AG19:AI23")

    input_flow = _read_range(ws1,"AP32:AW32")
    chi = _read_range(ws1,"B15:F15")

    wb1.close()

    return EnvironmentConfig(
        num_nodes=num_nodes,
        num_chains= num_chains,
        num_functions=num_functions,
        node_capacity= node_capacity,
        chains_len= chains_len,
        motor_consumption= motor_consumption,
        ce_consumption= ce_consumption,
        chains= chains,
        Fss=Fss,
        Rprop= Rprop,
        pfs= pfs,
        sigma= sigma,
        pVM=pVM,
        beta_fs= beta_fs,
        c_ss=c_ss,
        Rmax=Rmax,
        lambdaP=lambdaP,
        gammaP=gammaP,
        lambdaB=lambdaB,
        gammaB=gammaB,
        input_flow=input_flow,
        chi=chi,
        cI=cI,
        cA=cA,
        cVM=cVM, 
        cP=cP, 
        cL=cL,
        alpha=alpha,
    )


# --- Helper ---

def _read_range(ws, cell_range: str) -> np.ndarray:
    """
    Read a rectangular cell range from an openpyxl worksheet.
    Returns a 2-D numpy float64 array (squeezed to 1-D when one row/col).
    """
    rows = []
    for row in ws[cell_range]:
        rows.append([c.value if c.value is not None else 0.0 for c in row])
    arr = np.array(rows, dtype=float)
    if arr.shape[0] == 1:
        arr = arr[0]        # 1-row range → 1-D
    elif arr.shape[1] == 1:
        arr = arr[:, 0]     # 1-col range → 1-D
    return arr

def _read_scalar(ws, cell: str) -> float:
    v = ws[cell].value
    return float(v) if v is not None else 0.0

def _write_scalar(ws, cell: str, value: float) -> None:
    ws[cell] = value

def _write_range(ws, cell: str, arr: np.ndarray) -> None:
    """
    Write a 1-D or 2-D numpy array to a worksheet starting at `cell`.
    """
    from openpyxl.utils import coordinate_to_tuple

    start_row, start_col = coordinate_to_tuple(cell)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)  # treat as single row

    for r_idx, row in enumerate(arr):
        for c_idx, val in enumerate(row):
            ws.cell(row=start_row + r_idx, column=start_col + c_idx, value=float(val))


# --- Test ---
if __name__ == "__main__":
    from dataclasses import asdict
    cfg = load_config()

    for k, v in asdict(cfg).items():
        print(f"{k}:{v}")
