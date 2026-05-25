from __future__ import annotations

from src.config_loader import _read_range, _write_range, _read_scalar
from src.models import OptimalPlacement, CplexResult, ObjectiveComponent
from src.constants import EXCEL, CPLEX_DAT, CPLEX_MOD, RIFERIMENTI
from dataclasses import dataclass
import subprocess
from pathlib import Path
import time

import itertools
import numpy as np
import openpyxl



infeasible_placement_components = ObjectiveComponent(
    attivazione = np.zeros(5, dtype=np.float32),
    attivazione2= np.zeros(5, dtype=np.float32),
    powerVM = np.zeros([8, 5], dtype=np.float32),
    energy_consumption= np.zeros(5, dtype=np.float32),
    delay= np.zeros(5,dtype=np.float32),
    links= 0.0, fonalpha= 0.0,
)


class CplexWrapper:

    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent.parent


        self.excel_path = EXCEL
        self.mod_path = CPLEX_MOD
        self.data_path  = CPLEX_DAT
        self.oplrun_path = r"C:\Program Files\IBM\ILOG\CPLEX_Studio2212\opl\bin\x64_win64\oplrun.exe"


    def _run_oplrun(self) -> tuple[str, str, int]:
        
        cmd = [
            str(self.oplrun_path),
            str(self.mod_path),
            str(self.data_path),
        ]
        print(f"Provo ad eseguire {cmd}\n")
        

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text= True,
                cwd = str(self.base_dir),
                timeout=300.0
            )
            return proc.stdout, proc.stderr, proc.returncode
        except FileNotFoundError:
            raise FileNotFoundError(
                f"oplrun not found at: {self.oplrun_path}"
            )
    
    def solve(self, active_nodes: np.ndarray) -> CplexResult:
        
        wb = openpyxl.load_workbook(self.excel_path, data_only=True, keep_vba=True)
        ws = wb["Foglio1"]

        active_nodes = active_nodes
        # --- Scrivo su Excel i nodi attivi in ZForzata
        _write_range(ws,"Z26", active_nodes)
        wb.save(self.excel_path)
        wb.close()

        t0 = time.perf_counter()
        stdout, stderr, returncode = self._run_oplrun()
        elapsed = time.perf_counter() - t0

        if returncode != 0:
            # Controllo se CPLEX ci sta dicendo che il problema è impossibile
            if "no solution" in stdout.lower() or "infeasible" in stdout.lower():
                print("  -> ATTENZIONE: Scenario impossibile (risorse insufficienti o vincoli violati).")
                wb.close()
                # Restituisco 'None' o un valore altissimo per segnalare che non c'è soluzione
                return CplexResult(z_fs=np.zeros([8, 5], dtype=np.float32),
                                   obj_function=np.inf, 
                                   active_nodes=active_nodes,
                                   components=infeasible_placement_components,
                                   y_k = np.zeros(5, dtype=np.int8)
                                   ) 
            
            # Se NON c'è scritto "no solution", allora è un VERO errore fatale
            raise RuntimeError(
                f"\n ERRORE CPLEX INASPETTATO!\n"
                f"Tempo trascorso: {elapsed:.2f} secondi\n"
                f"Codice Uscita: {returncode}\n"
                f"ERRORE (stderr):\n{stderr}\n"
                f"OUTPUT (stdout):\n{stdout}\n"
            )
        # returncode == 0 -> soluzione possibile
        wb = openpyxl.load_workbook(self.excel_path, data_only=True)
        ws = wb["Foglio1"]
        z_fs = _read_range(ws,"S28:W35")
        obj_val = _read_scalar(ws,"B1")
        z_forzata = _read_range(ws,"Z26:AD26")
        attivazione = _read_range(ws,"AQ10:AU10")
        attivazione2 = _read_range(ws,"AQ11:AU11")
        powerVM = _read_range(ws,"AX10:BB17")
        energy_consumption = _read_range(ws,"AQ13:AU13")
        delay = _read_range(ws,"AZ2:BD2")
        links = _read_scalar(ws,"AQ14")
        fonalpha = _read_scalar(ws,"AQ15")
        y_k = _read_range(ws,"M33:Q33")
        
        wb.close()
        return CplexResult(
            z_fs=z_fs,
            obj_function= obj_val,
            active_nodes=z_forzata,
            y_k = y_k,
            components=ObjectiveComponent(
                attivazione=attivazione,
                attivazione2=attivazione2,
                powerVM=powerVM,
                energy_consumption=energy_consumption,
                delay=delay,
                links=links,
                fonalpha=fonalpha,
            ),
        )
        

if __name__ == "__main__":
    wrapper = CplexWrapper()

    num_nodes = 5
    tutte_combinazioni = list(itertools.product([0,1], repeat=num_nodes))

    combinazioni_valide = [ c for c in tutte_combinazioni if sum(c) >0]

    print(f"Trovate {len(combinazioni_valide)} combinazioni valide da calcolare.\n")
    
    risultati_ottimali = {}

    for combo in combinazioni_valide:
        active_nodes_array = np.array(combo, dtype=np.int8)
        
        print(f"Esecuzione CPLEX per scenario nodi: {active_nodes_array} ...")
        res = wrapper.solve(active_nodes_array)

        if not np.isinf(res.obj_function):
            risultati_ottimali[combo] = res #serializziamo tutto CplexResult
        else:
            print(f"Combinazione {combo} scartata per risorse insufficienti")
        
        print(f" -> Obiettivo: {res.obj_function}")
        if res.components is not None:
            print(f" -> Attivazione: {res.components.attivazione}")
    
    print("\n--- RIEPILOGO FINALE ---")
    for k, v in risultati_ottimali.items():
        print(f"Nodi attivi {k} : Obiettivo {v}")

    import pickle

    saves_path = RIFERIMENTI
    with open(saves_path, "wb") as f:
        pickle.dump(risultati_ottimali, f)
    print("Serializzati e salvati")