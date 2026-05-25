import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from src.constants import FIGURES


# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------

# Cartelle dei run TensorBoard (contengono i file .tfevents)
#cartella_modello_a = r"logs/ppo_0427_1001"
cartella_modello_b = r"logs/mask_ppo_0507_2131/MaskPPO_1"

# Nomi che vuoi far apparire nella legenda del grafico
#nome_modello_a = 'PPO'
nome_modello_b = 'MaskablePPO'

limite_step = 1_200_000

# Smoothing: valore tra 0 e 1, identico allo slider di TensorBoard
# 0 = nessuno smoothing, 0.6 = default TensorBoard, 0.99 = molto liscio
SMOOTHING = 0.6

# Cartella di output per i PDF
OUTPUT_DIR = FIGURES / "training"


# ---------------------------------------------------------------------------
# Funzioni di supporto
# ---------------------------------------------------------------------------

def carica_accumulator(cartella: str) -> EventAccumulator:
    acc = EventAccumulator(cartella)
    acc.Reload()
    return acc


def leggi_tag(acc: EventAccumulator, tag: str) -> pd.DataFrame:
    """Restituisce DataFrame ['Step', 'Value'] per il tag richiesto, o None se assente."""
    if tag not in acc.Tags().get("scalars", []):
        return None
    eventi = acc.Scalars(tag)
    return pd.DataFrame({"Step": [e.step for e in eventi],
                         "Value": [e.value for e in eventi]})


def smoothing_tensorboard(values: pd.Series, weight: float) -> pd.Series:
    """
    Exponential Moving Average identico allo smoothing di TensorBoard browser.
    weight=0 → nessuno smoothing; weight→1 → curva piatta sulla media.
    """
    smoothed, last = [], values.iloc[0]
    for v in values:
        last = last * weight + (1 - weight) * v
        smoothed.append(last)
    return pd.Series(smoothed, index=values.index)


def tag_to_filename(tag: str) -> str:
    """Converte un tag tipo 'train/valid_placement_pct' in un nome file sicuro."""
    return re.sub(r'[^\w]', '_', tag)


def plot_tag(tag: str, df_a: pd.DataFrame, df_b: pd.DataFrame, output_dir: str) -> None:
    """Genera e salva il grafico comparativo per un singolo tag."""
    fig, ax = plt.subplots(figsize=(10, 6))
    #(df_a, nome_modello_a, 'blue'),
    for df, nome, colore in [
                              (df_b, nome_modello_b, 'orange')]:
        if df is None:
            continue
        df = df[df['Step'] <= limite_step].reset_index(drop=True)
        smooth = smoothing_tensorboard(df['Value'], SMOOTHING)
        # Curva raw in trasparenza
        ax.plot(df['Step'], df['Value'], color=colore, linewidth=0.8, alpha=0.25)
        # Curva smoothed
        ax.plot(df['Step'], smooth, label=nome, color=colore, linewidth=2)

    ax.set_title(tag, fontsize=13, fontweight='bold')
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_xlim(0, limite_step)
    ax.ticklabel_format(style='plain', axis='x')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(fontsize=11, loc='best')
    fig.tight_layout()

    nome_file = os.path.join(output_dir, f"{tag_to_filename(tag)}.pdf")
    fig.savefig(nome_file, format='pdf', bbox_inches='tight')
    fig.savefig(nome_file+".svg", format='svg', bbox_inches='tight')

    plt.close(fig)
    print(f"  Salvato: {nome_file}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Caricamento run TensorBoard...")
try:
    #acc_a = carica_accumulator(cartella_modello_a)
    acc_b = carica_accumulator(cartella_modello_b)
except Exception as e:
    print(f"Errore nel caricamento delle cartelle: {e}")
    exit()

# Unione dei tag presenti in almeno uno dei due run
#tag_a = set(acc_a.Tags().get("scalars", []))
tag_b = set(acc_b.Tags().get("scalars", []))
#tutti_i_tag = sorted(tag_a | tag_b)
tutti_i_tag = tag_b

print(f"\nTag trovati: {len(tutti_i_tag)}")
for t in tutti_i_tag:
    presenza = []
    #if t in tag_a: presenza.append(nome_modello_a)
    if t in tag_b: presenza.append(nome_modello_b)
    print(f"  {t}  [{', '.join(presenza)}]")

print(f"\nGenerazione grafici in '{OUTPUT_DIR}/'...")
for tag in tutti_i_tag:
    #df_a = leggi_tag(acc_a, tag)
    df_b = leggi_tag(acc_b, tag)
    #plot_tag(tag, df_a, df_b, OUTPUT_DIR)
    plot_tag(tag, df_a=None, df_b=df_b,output_dir= OUTPUT_DIR)

print(f"\nFatto. {len(tutti_i_tag)} grafici salvati in '{OUTPUT_DIR}/'.")