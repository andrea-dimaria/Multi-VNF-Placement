"""
Esegue episodio di evaluate dell'agente per ogni combinazione di 
nodi disponibili, salva i risultati di step() in un .pkl
"""

from __future__ import annotations
import numpy as np

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from src.environment import Environment
from src.models import CplexResult, ObjectiveComponent
import pickle

from src.config_loader import load_config
from src.constants import EXCEL, RIFERIMENTI, MODELS, RIFERIMENTI_AGENTE

cfg = load_config(EXCEL)

with open(RIFERIMENTI,"rb") as f:
    cplex_results = pickle.load(f)

seed = 13
print("Creo ambiente")
env = Environment(cfg, seed)
print("Carico modello")

model_path = MODELS / "mask_best_0510_1833" / "best_model.zip"
model = MaskablePPO.load(model_path)

sol_cplex = RIFERIMENTI
try:
    with open(sol_cplex,"rb") as f:
        ris_cplex = pickle.load(f)
        chiavi_valide = list(ris_cplex.keys())
except FileNotFoundError:
    print(f"File not found: {sol_cplex}")



risultati_ottimali = {}
for combo in chiavi_valide:
    active_nodes = np.array(combo, dtype=np.int8)
    print(f"Esecuzione RL per scenario nodi: {active_nodes} ...")
    obs, info = env.reset(options={
        "active_nodes" : active_nodes,
    })

    action_masks = env.valid_action_mask()
    action, _states = model.predict(obs, action_masks=action_masks, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    z_fs = info["placement"]
    obj_function = info.get("obj",-np.inf)
    y_k = info.get("y_k")
    components = info.get("components")
    risultati_ottimali[combo] = CplexResult(
        z_fs=z_fs,
        active_nodes=active_nodes,
        obj_function=obj_function,
        components=components,
        y_k = y_k,
        )

print("\n--- RIEPILOGO FINALE ---")
for k,v in risultati_ottimali.items():
    print(f"Nodi attivi {k} : risultato {v}")

saves_path = RIFERIMENTI_AGENTE
with open(saves_path,"wb") as f:
    pickle.dump(risultati_ottimali,f)
print("\n--- FINE ---")


