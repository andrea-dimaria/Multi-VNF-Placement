#  Multi-VNF-Placement

> Reinforcement Learning agent for optimal Virtual Network Function placement using **MaskablePPO** on a custom Gymnasium environment — trained against CPLEX optimal solutions.

---

##  Overview

**Multi-VNF-Placement** is a reinforcement learning agent trained to solve the problem of placing virtual network functions (VNFs) on a variable node topology, while minimizing the objective function and adhering to service latency constraints

| Componente | Tecnologia |
|---|---|
| RL Agent | `MaskablePPO` (sb3-contrib) |
| Environment | Custom `gymnasium.Env` |
| Optimal Reference | IBM CPLEX |
| Monitoring | TensorBoard |


---

##  Project Structure

```
Multi-VNF-Placement/
├── data/
│   ├── config.xlsx              # Configurazione topologia e VNF
│   ├── dati.dat                 # Dati CPLEX
│   └── modello.mod              # Modello CPLEX
├── figures/                     # Grafici e visualizzazioni
├── logs/                        # Log TensorBoard
├── models/                      # Modelli salvati (.zip)
├── results/
│   ├── risultati_ottimali.pkl          # Risultati ottimi CPLEX
│   └── risultati_ottimali_agente.pkl   # Risultati agente RL
└── src/
    ├── config_loader.py         # Caricamento configurazione Excel
    ├── constants.py             # Costanti globali (path, device, ecc.)
    ├── cplex_runner.py          # Interfaccia con il solver CPLEX
    ├── environment.py           # Ambiente Gymnasium custom
    ├── get_agent_results.py     # Raccolta risultati agente
    ├── maskable_training.py     # Training & valutazione MaskablePPO
    ├── models.py                # Dataclass (EnvironmentConfig, ecc.)
    ├── plot_differences.py      # Visualizzazione comparativa
    └── plot_from_tb.py          # Visualizzazione training
```

---

##  Requirements

- Python **3.10.20**


### Installing dependencies

```bash
pip install -r requirements.txt
```
Disponibile anche l'ambiente Conda in ```environment.yml```

---

##  Configuration

Before running the script, make sure the following are correctly defined in `src/constants.py`:

| Costante | Descrizione |
|---|---|
| `EXCEL` | Path al file di configurazione `.xlsx` |
| `MODELS` | Cartella di salvataggio modelli |
| `LOGS` | Cartella log TensorBoard |
| `RESULTS_DIR` | Cartella risultati |
| `RIFERIMENTI` | Path al file `.pkl` con gli ottimi CPLEX |
| `FLAG` | Path al file flag per stop pulito del training |
| `DEVICE` | `"cpu"` (consigliato) oppure `"cuda"` |

---

##  Training of Agent

### Basic start

```bash
python -m src/maskable_training.py \
  --timesteps 1000000 \
  --n-envs 4 \
  --seed 13
```

### Main Parameters

| Argomento | Default | Descrizione |
|---|---|---|
| `--timesteps` | `1_000_000` | Timesteps totali di training |
| `--n-envs` | `4` | Ambienti paralleli (SubprocVecEnv) |
| `--seed` | `13` | Seed per la riproducibilità |
| `--eval-freq` | `100_000` | Frequenza di valutazione (timesteps) |
| `--n-eval-episodes` | `10` | Episodi per ogni ciclo di valutazione |
| `--lr` | `5e-5` | Learning rate |
| `--n-steps` | `2048` | Steps per rollout per env |
| `--batch-size` | `128` | Mini-batch size |
| `--n-epochs` | `10` | Epoche PPO per aggiornamento |
| `--gamma` | `0.99` | Fattore di sconto |
| `--ent-coef` | `0.01` | Coefficiente entropia |
| `--clip-range` | `0.2` | Clip range PPO |

### Resuming interrupted training

```bash
python -m src/maskable_training.py \
  --resume-from models/mask_ppo_final_<run_id> \
  --timesteps 500000
```

### Clean stop during training

To stop the training without losing the current model, create the flag file defined in `constants.py::FLAG`:

```bash
touch stop_training.flag   # o il path definito in FLAG
```

Il callback `StopTrainingOnFlagCallback` rileva il file, salva lo stato e termina il training in modo pulito.

### Monitoring with TensorBoard

```bash
tensorboard --logdir logs/
```

Le metriche loggate in tempo reale includono:

- `train/mean_episode_reward` — reward media per episodio
- `train/cplex_gap_mean_pct` — gap % medio rispetto all'ottimo CPLEX
- `train/cplex_gap_median_pct` — gap % mediano
- `train/valid_placement_pct` — % di placement strutturalmente validi

---

##  Model Evaluation

```bash
python -m src/maskable_training.py \
  --eval \
  --resume-from models/mask_ppo_final_<run_id> \
  --seed 13
```

L'output mostra per ogni scenario:

- Stato dei nodi attivi
- Matrice di placement `z_fs` dell'agente vs. soluzione CPLEX
- Funzione obiettivo agente e riferimento ottimo
- Distanza percentuale agente-CPLEX
- Catene di servizio soddisfatte
- Differenze 

Esempio di output:

```
--- RISULTATI DEL POSIZIONAMENTO ---
Stato dei Nodi (1=Attivo, 0=Spento): [0 1 0 1 1]
Reward Ottenuta: -0.1025
Catene soddisfatte agente: [1. 1. 0. 0. 0.]
Catene soddisfatte CPLEX: [1. 0. 1. 0. 0.]
Funzione Obiettivo Agente: -652096.4929
Funzione Obiettivo Riferimento (CPLEX): -726568.4598
Distanza Agente-Riferimento: 10.25%

--- DIFFERENZE DI PLACEMENT PER NODO (Agente - CPLEX) ---
  Nodo 0: 0
  Nodo 1: +1 ◄
  ...

--- MAPPA POSIZIONI ---
  Funzione 0 --> Allocata correttamente sui nodi [1]
  Funzione 1 --> Allocata correttamente sui nodi [3]
  ...
Esito posizionamento valido (strutturalmente): SUPERATO
```

---

##  Visualizzazione risultati

```bash
python -m src/plot_differences.py
```

Genera grafici comparativi agente vs. CPLEX salvati nella cartella `figures/`.

<img src= "figures/CPLEX-DRLM/singoli/media_z_fs.svg" alt = "Comparazione posizionamento CPLEX-Agente" width="600"/>
<img src= "figures/CPLEX-DRLM/singoli/media_obj_function.svg" alt = "Comparazione funzione obiettivo CPLEX-Agente" width="600"/>


```bash
python -m src/plot_from_tb
```

Genera grafici relativi all'addestramento dell'agente salvati nella cartella `figures/`.

<img src= "figures/training/train_value_loss.pdf.svg" alt = "Andamento loss addestramento" width="600"/>
<img src= "figures/training/eval_mean_reward.pdf.svg" alt = "Andamento reward addestramento" width="600"/>

---

##  Architettura dell'agente

```
Observation Space (Dict)
        │
        ▼
  MultiInputPolicy
  ┌─────────────────────┐
  │  Actor  [256, 256]  │──► Action (placement VNF)
  │  Critic [256, 256]  │──► Value estimate
  └─────────────────────┘
        │
  Action Masking
  (MaskablePPO)
  └─► Maschera le azioni non valide
      prima del campionamento
```

**Action masking** is the key component: it prevents the agent from selecting structurally impossible actions (e.g., placing a VNF on a node that is powered off), thereby accelerating convergence and ensuring the validity of the placement.

---
