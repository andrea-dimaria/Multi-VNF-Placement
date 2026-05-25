import pickle
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

from src.models import ObjectiveComponent, CplexResult


# 2. Funzione per estrarre e aggregare i dati
def extract_metrics(data_dict):
    keys = sorted(list(data_dict.keys()))
    
    metrics = {
        'obj_function': [], 'attivazione': [], 'attivazione2': [],
        'powerVM': [], 'energy_consumption': [], 'links': [],
        'fonalpha': [], 'delay': [], 'y_k': [], 'z_fs': [] 
    }
    
    for k in keys:
        res = data_dict[k]
        comp = res.components
        
        # Estrazione diretta da CplexResult
        metrics['obj_function'].append(res.obj_function if res.obj_function is not None else 0)
        metrics['z_fs'].append(res.z_fs)
        
        # Gestione y_k (Somma per ottenere il numero totale di catene soddisfatte)
        metrics['y_k'].append(np.sum(res.y_k) if res.y_k is not None else 0)
        
        # Gestione ObjectiveComponent
        if comp is None:
            for m in ['attivazione', 'attivazione2', 'powerVM', 'energy_consumption', 'links', 'fonalpha', 'delay']:
                metrics[m].append(0)
        else:
            metrics['attivazione'].append(np.sum(comp.attivazione) if comp.attivazione is not None else 0)
            metrics['attivazione2'].append(np.sum(comp.attivazione2) if comp.attivazione2 is not None else 0)
            metrics['powerVM'].append(np.sum(comp.powerVM) if comp.powerVM is not None else 0)
            metrics['energy_consumption'].append(np.sum(comp.energy_consumption) if comp.energy_consumption is not None else 0)
            metrics['links'].append(comp.links if comp.links is not None else 0)
            metrics['fonalpha'].append(comp.fonalpha if comp.fonalpha is not None else 0)
            
            # GESTIONE DELAY (Ignorando i valori np.inf)
            if comp.delay is not None:
                valid_delays = comp.delay[np.isfinite(comp.delay)] 
                val = np.mean(valid_delays) if len(valid_delays) > 0 else np.nan
                metrics['delay'].append(val)
            else:
                metrics['delay'].append(0)
        
    return keys, metrics

# 3. Caricamento dei file
try:
    from src.constants import RIFERIMENTI, RIFERIMENTI_AGENTE
    with open(RIFERIMENTI, "rb") as f:
        data_drl = pickle.load(f)
        
    with open(RIFERIMENTI_AGENTE, "rb") as f:
        data_drl_multi = pickle.load(f)
except FileNotFoundError as e:
    print(f"Errore: {e}. Assicurati di essere nella directory corretta.")
    exit()

keys_drl, metrics_drl = extract_metrics(data_drl)
key_drl_multi, metrics_drl_multi = extract_metrics(data_drl_multi)
keys = keys_drl

# Calcolo differenza per z_fs 
z_fs_diff = []
for z_c, z_d in zip(metrics_drl['z_fs'], metrics_drl_multi['z_fs']):
    if z_c is not None and z_d is not None:
        z_fs_diff.append(np.sum(np.abs(z_c - z_d)))
    else:
        z_fs_diff.append(0)

# --- 4. PLOT PER SINGOLA COMBINAZIONE (Tre figure 2x2) ---
x_indices = np.arange(len(keys))
x_labels = [str(k) for k in keys]

fig1, axes1 = plt.subplots(2, 2, figsize=(14, 10))
fig1.suptitle('Metriche Singole: CPLEX vs DRLM (1/3)', fontsize=16, fontweight='bold')

fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
fig2.suptitle('Metriche Singole: CPLEX vs DRLM (2/3)', fontsize=16, fontweight='bold')

fig3, axes3 = plt.subplots(2, 2, figsize=(14, 10))
fig3.suptitle('Metriche Singole: CPLEX vs DRLM (3/3)', fontsize=16, fontweight='bold')

axes_flat = axes1.flatten().tolist() + axes2.flatten().tolist() + axes3.flatten().tolist()

plot_metrics = [
    ('obj_function', 'Funzione Obiettivo', axes_flat[0]),
    ('energy_consumption', 'Consumo Energetico', axes_flat[1]),
    ('attivazione', 'Attivazione (Sum)', axes_flat[2]),
    ('attivazione2', 'Attivazione2 (Sum)', axes_flat[3]),
    ('powerVM', 'Consumo VM', axes_flat[4]),
    ('links', 'Consumo Link', axes_flat[5]),
    ('fonalpha', 'Fonalpha', axes_flat[6]),
    ('delay', 'Ritardo Medio', axes_flat[7]),
    ('y_k', 'Catene Soddisfatte ', axes_flat[8])
]

for key_metric, title, ax in plot_metrics:
    ax.plot(x_indices, metrics_drl[key_metric], marker='o', label='CPLEX', linewidth=2, color='blue')
    ax.plot(x_indices, metrics_drl_multi[key_metric], marker='x', label='DRLM', linewidth=2, color='orange')
    ax.set_title(title)
    ax.set_ylabel('Valore')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    ax.set_xticks(x_indices)
    ax.set_xticklabels(x_labels, rotation=90, fontsize=8) 

ax_z = axes_flat[9] # Scalato a indice 9
ax_z.plot(x_indices, z_fs_diff, marker='s', color='red', linewidth=2)
ax_z.fill_between(x_indices, 0, z_fs_diff, color='red', alpha=0.1)
ax_z.set_title('Posizionamento: Differenze Assolute (CPLEX - DRLM)')
ax_z.set_ylabel('Differenza Assoluta')
ax_z.grid(True, linestyle='--', alpha=0.6)
ax_z.set_xticks(x_indices)
ax_z.set_xticklabels(x_labels, rotation=90, fontsize=8)

# Nascondi i plot inutilizzati nella terza figura (10, 11)
for i in range(10, 12):
    axes_flat[i].axis('off')

fig1.tight_layout(); fig2.tight_layout(); fig3.tight_layout()


# --- 5. RAGGRUPPAMENTO PER NUMERO DI NODI DISPONIBILI (BAR CHARTS) ---
grouped_cplex = defaultdict(lambda: defaultdict(list))
grouped_drl = defaultdict(lambda: defaultdict(list))
grouped_z_fs = defaultdict(list)

# Aggiunto y_k alla lista delle metriche
metric_names = ['obj_function', 'attivazione', 'attivazione2', 'powerVM', 'energy_consumption', 'links', 'fonalpha', 'delay', 'y_k']

for i, k in enumerate(keys):
    num_nodi_disp = sum(k) 
    for metric in metric_names:
        grouped_cplex[num_nodi_disp][metric].append(metrics_drl[metric][i])
        grouped_drl[num_nodi_disp][metric].append(metrics_drl_multi[metric][i])
    grouped_z_fs[num_nodi_disp].append(z_fs_diff[i])

x_grouped = sorted(list(grouped_cplex.keys()))
x_pos = np.arange(len(x_grouped)) 
width = 0.35 

def safe_mean(arr):
    arr = np.array(arr)
    valid = arr[~np.isnan(arr)]
    return np.mean(valid) if len(valid) > 0 else np.nan

mean_cplex = defaultdict(list)
mean_drl = defaultdict(list)
mean_z_fs = []

for n in x_grouped:
    for metric in metric_names:
        mean_cplex[metric].append(safe_mean(grouped_cplex[n][metric]))
        mean_drl[metric].append(safe_mean(grouped_drl[n][metric]))
    mean_z_fs.append(safe_mean(grouped_z_fs[n]))

fig4, axes4 = plt.subplots(2, 2, figsize=(14, 10))
fig4.suptitle('Medie per Nodi Disponibili - Bar Charts (1/3)', fontsize=16, fontweight='bold')
fig5, axes5 = plt.subplots(2, 2, figsize=(14, 10))
fig5.suptitle('Medie per Nodi Disponibili - Bar Charts (2/3)', fontsize=16, fontweight='bold')
fig6, axes6 = plt.subplots(2, 2, figsize=(14, 10))
fig6.suptitle('Medie per Nodi Disponibili - Bar Charts (3/3)', fontsize=16, fontweight='bold')

axes_flat_grouped = axes4.flatten().tolist() + axes5.flatten().tolist() + axes6.flatten().tolist()

plot_metrics_grouped = [
    ('obj_function', 'Media Funzione Obiettivo', axes_flat_grouped[0]),
    ('energy_consumption', 'Media Consumo Energetico', axes_flat_grouped[1]),
    ('attivazione', 'Media Attivazione', axes_flat_grouped[2]),
    ('attivazione2', 'Media Attivazione2', axes_flat_grouped[3]),
    ('powerVM', 'Media Consumo VM', axes_flat_grouped[4]),
    ('links', 'Media Consumo Links', axes_flat_grouped[5]),
    ('fonalpha', 'Media Fonalpha', axes_flat_grouped[6]),
    ('delay', 'Media Ritardo', axes_flat_grouped[7]),
    ('y_k', 'Media Catene Soddisfatte', axes_flat_grouped[8]) 
]

for key_metric, title, ax in plot_metrics_grouped:
    # Aggiungiamo dinamicamente il suggerimento (y_k e fonalpha sono migliori se alti)
    if key_metric in ['fonalpha', 'y_k']:
        subtitle = "(Higher is better)"
    else:
        subtitle = "(Lower is better)"
        
    ax.bar(x_pos - width/2, mean_cplex[key_metric], width, label='CPLEX', color='blue', alpha=0.7)
    ax.bar(x_pos + width/2, mean_drl[key_metric], width, label='DRLM', color='orange', alpha=0.7)
    
    ax.set_title(f"{title}\n{subtitle}", fontsize=11)
    ax.set_xlabel('Numero di nodi disponibili')
    ax.set_ylabel('Valore Medio')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_grouped)
    ax.grid(axis='y', linestyle='--', alpha=0.6) 
    ax.legend()

# Grafico z_fs
ax_z_grouped = axes_flat_grouped[9] # Scalato a indice 9
ax_z_grouped.bar(x_pos, mean_z_fs, width=width, color='red', alpha=0.7)
ax_z_grouped.set_title('Media Differenza Assoluta z_fs (CPLEX - DRLM)\n(Lower is better)', fontsize=11)
ax_z_grouped.set_xlabel('Numero di nodi disponibili')
ax_z_grouped.set_ylabel('Media Differenza Assoluta')
ax_z_grouped.set_xticks(x_pos)
ax_z_grouped.set_xticklabels(x_grouped)
ax_z_grouped.grid(axis='y', linestyle='--', alpha=0.6)

# Nascondi i plot inutilizzati (10, 11)
for i in range(10, 12):
    axes_flat_grouped[i].axis('off')

fig4.tight_layout(); fig5.tight_layout(); fig6.tight_layout()

import os
from src.constants import FIGURES
# Crea una cartella per non creare disordine
fig_path = FIGURES / "CPLEX-DRLM2"
os.makedirs(fig_path, exist_ok=True)

# Salva le prime 3 figure (grafici lineari puntuali)
fig1.savefig(fig_path / "singole_1.svg", format="svg", bbox_inches="tight")
fig2.savefig(fig_path / "singole_2.svg", format="svg", bbox_inches="tight")
fig3.savefig(fig_path / "singole_3.svg", format="svg", bbox_inches="tight")

# Salva le ultime 3 figure (grafici a barre raggruppati)
fig4.savefig(fig_path / "medie_barre_1.svg", format="svg", bbox_inches="tight")
fig5.savefig(fig_path / "medie_barre_2.svg", format="svg", bbox_inches="tight")
fig6.savefig(fig_path / "medie_barre_3.svg", format="svg", bbox_inches="tight")


plt.show() 




# --- ESPORTAZIONE GRAFICI SINGOLI VETTORIALI ---
print("Salvataggio grafici singoli in corso...")
os.makedirs(fig_path / "singoli", exist_ok=True)

for key_metric, title, _ in plot_metrics_grouped:
    # Creiamo una figura temporanea con un solo asse
    fig_singola, ax_singolo = plt.subplots(figsize=(8, 6))
    
    if key_metric in ['fonalpha', 'y_k']:
        subtitle = "(Higher is better)"
    else:
        subtitle = "(Lower is better)"
        
    ax_singolo.bar(x_pos - width/2, mean_cplex[key_metric], width, label='CPLEX', color='blue', alpha=0.7)
    ax_singolo.bar(x_pos + width/2, mean_drl[key_metric], width, label='DRLM', color='orange', alpha=0.7)
    
    ax_singolo.set_title(f"{title}\n{subtitle}", fontsize=12)
    ax_singolo.set_xlabel('Numero di nodi disponibili', fontsize=11)
    ax_singolo.set_ylabel('Valore Medio', fontsize=11)
    ax_singolo.set_xticks(x_pos)
    ax_singolo.set_xticklabels(x_grouped)
    ax_singolo.grid(axis='y', linestyle='--', alpha=0.6) 
    ax_singolo.legend()
    
    # Rimuoviamo gli spazi vuoti attorno al grafico
    fig_singola.tight_layout()
    
    # Salviamo in SVG
    nome_file = f"{fig_path}/singoli/media_{key_metric}.svg"
    fig_singola.savefig(nome_file, format="svg", bbox_inches="tight")
    fig_singola.savefig(nome_file+".pdf", format="pdf",bbox_inches = "tight")
    # Chiudiamo la figura per non consumare RAM inutilmente
    plt.close(fig_singola)

# Stessa cosa per il grafico z_fs (che non è nel ciclo standard)
fig_z, ax_z_singolo = plt.subplots(figsize=(8, 6))
ax_z_singolo.bar(x_pos, mean_z_fs, width=width, color='red', alpha=0.7)
ax_z_singolo.set_title('Media Differenza Assoluta z_fs (CPLEX - DRLM)\n(Lower is better)', fontsize=12)
ax_z_singolo.set_xlabel('Numero di nodi disponibili', fontsize=11)
ax_z_singolo.set_ylabel('Media Differenza Assoluta', fontsize=11)
ax_z_singolo.set_xticks(x_pos)
ax_z_singolo.set_xticklabels(x_grouped)
ax_z_singolo.grid(axis='y', linestyle='--', alpha=0.6)

fig_z.tight_layout()
fig_z.savefig(fig_path / "singoli/media_z_fs.svg", format="svg", bbox_inches="tight")
fig_z.savefig(fig_path / "singoli/media_z_fs.svg.pdf", format="pdf", bbox_inches="tight")
plt.close(fig_z)

print("Salvataggio completato!")