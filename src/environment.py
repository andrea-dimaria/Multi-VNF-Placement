"""
Ambiente di addestramento dell'agente RL imitando la funzione obiettivo di CPLEX
Scenario composto da un solo step -> posizionamento single-shot

Spazio di osservazione
----------------------
    active_nodes    bool

Spazio di azione
----------------
    MultiDiscrete([2] * (F * N))
    Vettore binario appiattito di forma (F*N,): per ogni coppia (funzione, nodo)
    l'agente decide se posizionare (1) o non posizionare (0) una copia della funzione.
    Il reshape in (F, N) ricostruisce la matrice di placement z_fs.

    Il routing delle catene (x_3d) è determinato con strategia best-copy:
    tra tutti i nodi che ospitano una copia della funzione richiesta,
    si sceglie quello che minimizza il contributo al delay della catena,
    tenendo conto del carico già assegnato agli altri step della stessa catena.

Fedeltà al modello CPLEX
------------------------
    z[s]      = 1 se almeno una funzione è piazzata su s  (variabile decisionale,
                NON lo stato fisico del nodo)
    zfs[f][s] = z_fs[f,s]  (binario per coppia funzione-nodo, non per catena)
    x[k][i][s]: ogni catena sceglie UN solo nodo per ogni step (best-copy greedy)

Penalità di capacità
--------------------
    Violazioni di cfg.node_capacity  (capacità computazionale nodo)
    Violazioni di cfg.Fss            (capacità link tra nodi)
    vengono calcolate dopo il routing e riportate in info (non nella reward diretta).
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
import pickle

from gymnasium import spaces
from typing import Optional
import time

from src.models import EnvironmentConfig, ObjectiveComponent, CplexResult
from src.constants import RIFERIMENTI


infeasible_placement_components = ObjectiveComponent(
    attivazione = np.zeros(5, dtype=np.float32),
    attivazione2= np.zeros(5, dtype=np.float32),
    powerVM = np.zeros([8, 5], dtype=np.float32),
    energy_consumption= np.zeros(5, dtype=np.float32),
    delay= np.zeros(5,dtype=np.float32),
    links= 0.0, fonalpha= 0.0,
)


class Environment(gym.Env):
    metadata = {}

    def __init__(self, cfg: EnvironmentConfig, seed: Optional[int]):
        super().__init__()

        self.cfg = cfg
        self.F = cfg.num_functions
        self.N = cfg.num_nodes
        self.seed = seed if seed else int(time.time())

        # --- Carichiamo i valori di riferimento CPLEX ---
        try:
            with open(RIFERIMENTI, "rb") as f:
                self.ottimi_dinamici = pickle.load(f)
        except FileNotFoundError:
            print(f"Attenzione: riferimenti ottimi non trovati in {RIFERIMENTI}")
            self.ottimi_dinamici = {}

        # L'agente decide per ogni coppia (funzione, nodo): 0=non piazzare, 1=piazzare
        self.action_space = spaces.MultiDiscrete(
            [2] * (self.F * self.N),
            seed=seed,
        )

        self.observation_space = spaces.Dict({
            "active_nodes": spaces.MultiBinary(self.N),
        })

        self.rng = np.random.default_rng(seed)
        self.step_count: int = 0
        self.active_nodes: np.ndarray = np.ones(self.N, dtype=np.int8)
        self.z_fs: np.ndarray = np.zeros((self.F, self.N), dtype=np.int8)

        # Pre-calcolo traffico (f, k): costante per tutta la vita dell'environment
        self.traffic_fk: np.ndarray = _precompute_traffic_per_function(cfg)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # 1. Gestione del reset forzato (es. durante la valutazione)
        # Se passiamo dei nodi specifici tramite options, bypassiamo il controllo, utilizzato in get_agent_results
        if options is not None and hasattr(options, "active_nodes"):
             self.active_nodes = options.active_nodes
        elif options is not None and "active_nodes" in options:
             self.active_nodes = options["active_nodes"]
        else:
            # 2. Admission Control (Filtro scenari impossibili per l'addestramento)
            is_feasible = False
            max_attempts = 100  # Rete di sicurezza anti loop infinito
            attempts = 0

            while not is_feasible and attempts < max_attempts:
                attempts += 1
                
                # Generazione candidato
                p_active = 0.8
                candidate_nodes = self.rng.binomial(1, p_active, size=self.N).astype(np.int8)
                if candidate_nodes.sum() == 0:
                    candidate_nodes[self.rng.integers(0, self.N)] = 1
                
                # Controllo nel dizionario di CPLEX
                key = tuple(candidate_nodes.tolist())
                risultato_cplex = self.ottimi_dinamici.get(key, None)

                # È fattibile se esiste nel dizionario E la obj_function non è infinito
                if risultato_cplex is not None and not np.isinf(risultato_cplex.obj_function):
                    is_feasible = True
                    self.active_nodes = candidate_nodes
            
            # 3. Fallback di sicurezza
            if not is_feasible:
                print(f"[Warning] Impossibile trovare uno scenario fattibile in {max_attempts} tentativi.")
                # Attiviamo tutti i nodi come soluzione di ripiego (la più probabile ad essere fattibile)
                self.active_nodes = np.ones(self.N, dtype=np.int8)

        # 4. Reset dello stato interno
        self.z_fs = np.zeros((self.F, self.N), dtype=np.int8)
        self.step_count = 0

        # 5. Costruzione osservazione e info
        obs = self.build_observation()
        info = {"active_nodes": int(self.active_nodes.sum())}
        
        return obs, info

    def step(self, action: np.ndarray):
        self.step_count += 1
        # Valori di default usati nel ramo total_errors > 0
        obj_function = 0.0
        components   = infeasible_placement_components
        y_k          = np.zeros(self.cfg.num_chains)
        node_viol    = 0.0
        link_viol    = 0.0
 
        z_fs = decode_action(action, self.cfg)

        # --- Verifica errori strutturali ---
        # 1. Funzioni piazzate su nodi spenti (con MaskablePPO dovrebbe essere 0)
        off_node_count = int(np.sum((z_fs == 1) & (self.active_nodes == 0)))
        
        # 2. Controllo posizionamento TOTALMENTE degenere 
        #    (True solo se la somma di tutta la matrice z_fs è 0, ovvero nessuna funzione è stata posizionata)
        is_completely_empty = (np.sum(z_fs) == 0)
        
        # Ci sono errori strutturali se ci sono piazzamenti su nodi spenti O se l'azione è totalmente vuota
        has_structural_errors = (off_node_count > 0) or is_completely_empty

        vero_ottimo = np.inf   # default se nessun riferimento disponibile
        risultato_ottimo = None
        self.z_fs = z_fs

        if has_structural_errors:
            
            # Assegniamo la penalità in base al tipo di errore
            if is_completely_empty:
                # Penalità fissa al massimo per aver scelto di non fare assolutamente nulla
                reward = -1.0 
            else:
                # Penalità proporzionale per le funzioni piazzate su nodi spenti
                reward = -float(off_node_count) / self.F

        else:
            # L'agente ha posizionato almeno una funzione (e nessuna su nodi spenti).
            # Può aver scartato alcune funzioni, ma ora sarà compute_obj a valutarne il costo
            obj_function, components, y_k, node_viol, link_viol = compute_obj(
                self.cfg, self.active_nodes, z_fs, self.traffic_fk
            )
            

            # Penalità capacità
            capacity_penalty = 0.5 * (node_viol + link_viol)

            # --- Confronto con ottimo CPLEX ---
            key = tuple(self.active_nodes.tolist())
            risultato_ottimo = self.ottimi_dinamici.get(key, None)

            if risultato_ottimo is None:
                # Nessun riferimento: reward basata solo sulle violazioni
                # adesso non dovrebbe mai verificarsi per scelta in reset()
                reward = 0.0 - capacity_penalty
            else:
                vero_ottimo = risultato_ottimo.obj_function
                if np.isinf(vero_ottimo):
                    # Scenario irrisolvibile anche per CPLEX
                    # Dovrebbe non verificarsi comunque
                    reward = -1.0
                else:
                    # reward > 0: agente migliora CPLEX
                    # reward = 0: agente eguaglia CPLEX
                    # reward < 0: agente è peggiore di CPLEX
                    reward = (vero_ottimo - obj_function) / max(abs(vero_ottimo), 1.0)
                    reward -= capacity_penalty
 
        terminated = True
        truncated  = False
 
        obs = self.build_observation()
        info = {
            "obj":                      obj_function,
            "placement":                z_fs,
            "is_valid":                 (not has_structural_errors) and (node_viol == 0) and (link_viol == 0),
            "active_nodes":             self.active_nodes,
            "components":               components,
            "y_k":                      y_k,
            "cplex_obj":                risultato_ottimo.obj_function if risultato_ottimo is not None else np.inf,
            "cplex_placement":          risultato_ottimo.z_fs         if risultato_ottimo is not None else None,
            "node_capacity_violation":  node_viol,
            "link_capacity_violation":  link_viol,
            "off_node_count":           off_node_count,
        }
 
        return obs, reward, terminated, truncated, info

    def build_observation(self) -> np.ndarray:
        return {"active_nodes": self.active_nodes.copy().astype(np.int8)}

    def valid_action_mask(self) -> np.ndarray:
        """
        Maschera (F, N, 2) appiattita.
        - [:, :, 0] = sempre True (si può sempre scegliere "non piazzare")
        - [:, :, 1] = True solo se il nodo è attivo
        """
        mask = np.ones((self.F, self.N, 2), dtype=np.bool_)
        mask[:, :, 1] = self.active_nodes.astype(np.bool_)
        return mask.flatten()


# ---------------------------------------------------------------------------
# Funzioni di supporto
# ---------------------------------------------------------------------------

def decode_action(action: np.ndarray, cfg: EnvironmentConfig) -> np.ndarray:
    """Converte il vettore binario piatto (F*N,) nella matrice z_fs (F, N)."""
    return action.reshape((cfg.num_functions, cfg.num_nodes)).astype(np.int8)


def _precompute_traffic_per_function(cfg: EnvironmentConfig) -> np.ndarray:
    """
    Pre-calcola traffic_fk[f, k]: traffico portato dalla catena k alla funzione f
    al suo step di appartenenza (lambdaP[k] * prod(gamma upstream)).
    Vale 0 se la catena k non usa f.
    Shape: (F, K)
    """
    F, K = cfg.num_functions, cfg.num_chains
    traffic_fk = np.zeros((F, K), dtype=np.float64)
    for f in range(F):
        for k in range(K):
            pos = int(cfg.chains[f, k])
            if pos == 0:
                continue
            t = float(cfg.lambdaP[k])
            for j in range(pos - 1):
                t *= float(cfg.gammaP[k, j])
            traffic_fk[f, k] = t
    return traffic_fk


# ---------------------------------------------------------------------------
# Routing: costruzione di x_3d con strategia best-copy
# ---------------------------------------------------------------------------

def build_x_from_placement(cfg: EnvironmentConfig, z_fs: np.ndarray,
                            traffic_fk: np.ndarray) -> np.ndarray:
    """
    Costruisce x_3d (K, max_len, N) assegnando ogni step di ogni catena a UN
    solo nodo (fedele a CPLEX: x[k][i][s] è booleano).

    Strategia best-copy
    -------------------
    Per ogni catena k e step i, tra tutti i nodi s con z_fs[f, s]=1:
      - si sceglie il nodo che minimizza sigma[f,s] / max(C[s] - load[s], eps)
      - dove load[s] è il carico già assegnato da tutte le catene precedenti
        (carico routing-aware, aggiornato in modo incrementale)

    Il carico viene aggiornato DOPO aver assegnato ogni catena, in modo che
    l'interferenza tra catene sia calcolata correttamente come in CPLEX.

    Se nessun nodo candidato è disponibile per uno step, la catena viene
    marcata come non servibile (x_3d[k] = 0).
    """
    K = cfg.num_chains
    max_len = int(np.max(cfg.chains_len))
    x_3d = np.zeros((K, max_len, cfg.num_nodes), dtype=np.float64)

    # load_routing[s]: carico effettivo accumulato sul nodo s dal routing corrente
    load_routing = np.zeros(cfg.num_nodes, dtype=np.float64)

    for k in range(K):
        lun = int(cfg.chains_len[k])
        chain_broken = False
        assigned = []  # (step_idx, node_idx, load_contribution)

        for step in range(1, lun + 1):
            f_idx = np.where(cfg.chains[:, k] == step)[0]
            if len(f_idx) == 0:
                continue
            f = int(f_idx[0])

            candidate_nodes = np.where(z_fs[f, :] == 1)[0]
            if len(candidate_nodes) == 0:
                chain_broken = True
                break

            # Score = sigma[f,s] / slack(s): più basso è meglio
            best_s = -1
            best_score = np.inf
            for s in candidate_nodes:
                slack = cfg.node_capacity[s] - load_routing[s]
                if slack <= 0:
                    score = np.inf
                else:
                    score = cfg.sigma[f, s] / slack
                if score < best_score:
                    best_score = score
                    best_s = s

            if best_s < 0 or best_score == np.inf:
                # Tutti i candidati saturi: la catena non è servibile
                chain_broken = True
                break

            x_3d[k, step - 1, best_s] = 1.0
            # Contributo al carico: sigma[f, best_s] * traffico della catena k su f
            load_contribution = cfg.sigma[f, best_s] * traffic_fk[f, k]
            assigned.append((step - 1, best_s, load_contribution))

        if chain_broken:
            # Azzera la catena e rimuovi il suo contributo al carico
            for (step_idx, s, lc) in assigned:
                x_3d[k, step_idx, s] = 0.0
                load_routing[s] -= lc
        else:
            # Conferma il carico
            for (_, s, lc) in assigned:
                load_routing[s] += lc

    return x_3d


# ---------------------------------------------------------------------------
# Ammissione catene: yk
# ---------------------------------------------------------------------------

def build_yk_from_placement_global(cfg: EnvironmentConfig, z_fs: np.ndarray,
                                    x_base: np.ndarray,
                                    traffic_fk: np.ndarray) -> tuple:
    """
    Determina yk[k] ∈ {0,1}: la catena k è ammessa se, una volta inclusa
    nell'insieme delle catene attive, il ritardo di tutte le catene ammesse
    rispetta Rmax.

    Algoritmo
    ---------
    1. Controllo strutturale: scarta le catene con step non coperti da alcuna copia.
    2. Ordinamento per lambdaP decrescente (catene più redditizie prima).
    3. Greedy di ammissione con controllo globale del ritardo (compute_delay
       valuta il ritardo con tutte le catene attualmente ammesse).
    4. Secondo passaggio sulle catene respinte: alcune potrebbero diventare
       ammissibili dopo che altre ad alta priorità hanno "liberato" capacità
       su nodi diversi.

    Nota: x_base viene costruito dalla best-copy, quindi il routing di ogni
    catena è già fissato. yk controlla solo quali catene contribuiscono al
    carico effettivo (x = x_base * yk).
    """
    K = cfg.num_chains
    yk = np.zeros(K, dtype=np.float64)
    final_delays = np.full(K, np.inf, dtype=np.float64)

    # --- Controllo strutturale ---
    is_structurally_valid = np.ones(K, dtype=bool)
    for k in range(K):
        lun = int(cfg.chains_len[k])
        if np.any(x_base[k, :lun, :].sum(axis=1) == 0):
            is_structurally_valid[k] = False

    priority_order = np.argsort(-cfg.lambdaP)

    def _try_admit(candidates) -> Optional[np.ndarray]:
        """
        Tenta di ammettere ogni catena in candidates (in ordine).
        Modifica yk in-place tramite closure.
        Ritorna i delay calcolati all'ultimo aggiornamento, o None se nulla è ammesso.
        """
        last_delays = None
        for k in candidates:
            if not is_structurally_valid[k]:
                continue
            yk[k] = 1.0
            x_current = x_base * yk[:, np.newaxis, np.newaxis]
            current_delays = compute_delay(cfg, x_current, z_fs, traffic_fk)

            # Verifica che TUTTE le catene ammesse rispettino il loro Rmax
            admitted = yk == 1.0
            if np.all(current_delays[admitted] <= cfg.Rmax[admitted] + 1e-6):
                last_delays = current_delays.copy()
            else:
                yk[k] = 0.0  # respinta

        return last_delays

    # --- Primo passaggio ---
    d = _try_admit(priority_order)
    if d is not None:
        final_delays = d

    # --- Secondo passaggio: rivaluta le catene respinte ---
    rejected = priority_order[yk[priority_order] == 0.0]
    rejected = rejected[is_structurally_valid[rejected]]
    if len(rejected) > 0:
        d2 = _try_admit(rejected)
        if d2 is not None:
            final_delays = d2

    return yk, final_delays


# ---------------------------------------------------------------------------
# Calcolo del ritardo (fedele alla formula CPLEX Delay / Ritardo)
# ---------------------------------------------------------------------------

def compute_delay(cfg: EnvironmentConfig, x: np.ndarray, z_fs: np.ndarray,
                  traffic_fk: np.ndarray) -> np.ndarray:
    """
    Calcola il delay a regime per ogni catena k (vettorizzato).

    Formula CPLEX (constraint Ritardo / dexpr Delay):
    --------------------------------------------------
    Delay[k] = sum_{i, s, f: pos[f][k]==i} (
        x[k][i][s] * sum_zfs[s] * sigma[f][s]
        / (C[s] - traffic_to_f_on_s[f,s] * sum_zfs[s] * sigma[f][s])
    )

    dove:
        sum_zfs[s]          = sum_f zfs[f][s]   (numero di funzioni su s)
        traffic_to_f_on_s   = sum_{k2: pos[f][k2]!=0} x[k2][pos[f][k2]-1][s] * traffic_fk[f,k2]

    Parametri
    ---------
    x           : (K, max_len, N)  routing corrente (x_base * yk o x_base)
    z_fs        : (F, N)           placement
    traffic_fk  : (F, K)           traffico pre-calcolato

    Ritorna
    -------
    delay : (K,)  — np.inf se la catena è rotta o un nodo è saturo
    """
    K = cfg.num_chains
    F = cfg.num_functions
    N = cfg.num_nodes

    delay = np.zeros(K, dtype=np.float64)

    # --- Controllo strutturale vettorizzato ---
    broken = np.zeros(K, dtype=bool)
    for k in range(K):
        lun = int(cfg.chains_len[k])
        if np.any(x[k, :lun, :].sum(axis=1) == 0):
            broken[k] = True

    # --- sum_zfs[s]: numero di funzioni distinte piazzate su s ---
    # Fedele a CPLEX: sum(f in functions) zfs[f][s]
    # zfs[f][s] = z_fs[f,s] (binario, non dipende dal numero di catene)
    sum_zfs = z_fs.sum(axis=0).astype(np.float64)  # (N,)

    # --- traffic_to_f_on_s[f, s] ---
    # = sum_{k2} x[k2, pos[f,k2]-1, s] * traffic_fk[f, k2]
    # x_at_pos[f, k2, s] = x[k2, pos[f,k2]-1, s]  se pos > 0, else 0
    pos_matrix = cfg.chains.astype(int)   # (F, K)
    x_at_pos = np.zeros((F, K, N), dtype=np.float64)
    for f in range(F):
        for k2 in range(K):
            pos = pos_matrix[f, k2]
            if pos > 0:
                x_at_pos[f, k2, :] = x[k2, pos - 1, :]

    # (F, K, N) * (F, K, 1) -> sum su k2 -> (F, N)
    traffic_to_f_on_s = (x_at_pos * traffic_fk[:, :, np.newaxis]).sum(axis=1)

    # --- term[f, s] ---
    # numerator[f,s]   = sum_zfs[s] * sigma[f,s]
    # denominator[f,s] = C[s] - traffic_to_f_on_s[f,s] * sum_zfs[s] * sigma[f,s]
    sigma = cfg.sigma.astype(np.float64)                            # (F, N)
    numerator   = sum_zfs[np.newaxis, :] * sigma                    # (F, N)
    denom_sub   = traffic_to_f_on_s * sum_zfs[np.newaxis, :] * sigma  # (F, N)
    denominator = cfg.node_capacity[np.newaxis, :].astype(np.float64) - denom_sub  # (F, N)

    with np.errstate(divide='ignore', invalid='ignore'):
        term = np.where(denominator > 0, numerator / denominator, np.inf)  # (F, N)

    # --- Accumulo delay per catena ---
    for k in range(K):
        if broken[k]:
            delay[k] = np.inf
            continue

        lun = int(cfg.chains_len[k])
        chain_delay = 0.0
        saturated = False

        for i in range(1, lun + 1):
            f_idx = np.where(cfg.chains[:, k] == i)[0]
            if len(f_idx) == 0:
                continue
            f = int(f_idx[0])

            # s_vec: al più un 1 (il nodo scelto dalla best-copy per questo step)
            s_vec = x[k, i - 1, :]                 # (N,)
            contrib = float(np.dot(s_vec, term[f, :]))

            if not np.isfinite(contrib):
                saturated = True
                break
            chain_delay += contrib

        delay[k] = np.inf if saturated else chain_delay

    return delay


# ---------------------------------------------------------------------------
# Funzione obiettivo principale
# ---------------------------------------------------------------------------

def compute_obj(cfg: EnvironmentConfig, active_nodes: np.ndarray,
                z_fs: np.ndarray, traffic_fk: np.ndarray) -> tuple:
    """
    Calcola la funzione obiettivo in modo fedele al modello CPLEX.

    Differenze chiave rispetto alla versione precedente
    ---------------------------------------------------
    1. z[s] = (sum_f z_fs[f,s] > 0): nodi USATI dal placement, non tutti i
       nodi fisicamente disponibili. Così cI e cA vengono pagati solo per i
       nodi effettivamente attivati, come in CPLEX.

    2. energy_consumption e links usano x = x_base (TUTTE le catene piazzate),
       non x_base * yk. In CPLEX il costo di elaborazione è pagato per ogni
       catena il cui traffico transita sul nodo, indipendentemente
       dall'ammissione in yk.

    3. La formula del ritardo usa sum_zfs[s] = sum_f z_fs[f,s], che cresce
       con il numero di funzioni DISTINTE su s (non con il numero di copie
       della stessa funzione, poiché z_fs[f,s] è binario).

    Ritorna
    -------
    obj          : float
    components   : ObjectiveComponent
    yk           : np.ndarray (K,)
    node_viol    : float  — violazione capacità computazionale (normalizzata)
    link_viol    : float  — violazione capacità link (normalizzata)
    """

    # --- z[s]: nodo attivato se e solo se almeno una funzione vi è piazzata ---
    # Fedele a CPLEX: z[s] è derivato dal placement, non dallo stato fisico
    z = (z_fs.sum(axis=0) > 0).astype(np.float64)  # (N,)

    # Costo fisso attivazione (idle power + CE power)
    attivazione  = z * (1.0 - cfg.chi) * cfg.motor_consumption   # cI term
    attivazione2 = z * cfg.ce_consumption                         # cA term

    # Costo VM: zfs[f][s] = z_fs[f,s] (binario per coppia f-s, non per catena)
    powerVM = z_fs.astype(np.float64) * cfg.pVM                  # (F, N)

    # --- Routing ---
    x_base = build_x_from_placement(cfg, z_fs, traffic_fk)
    yk, chain_delays = build_yk_from_placement_global(cfg, z_fs, x_base, traffic_fk)

    # energy_consumption e links: su TUTTE le catene piazzate (x_base, non *yk)
    # Fedele a CPLEX dove il costo elaborazione/link è pagato
    # indipendentemente dall'ammissione della catena al ritardo.
    x = x_base

    energy_consumption = np.zeros(cfg.num_nodes, dtype=np.float64)  # (N,)
    flussi = np.zeros((cfg.num_functions, cfg.num_nodes), dtype=np.float64)
    links = 0.0

    for k in range(cfg.num_chains):
        lun = int(cfg.chains_len[k])

        # --- Costo elaborazione: cP * pfs[f,s] * traffico ---
        for i in range(1, lun + 1):
            f_idx = np.where(cfg.chains[:, k] == i)[0]
            if len(f_idx) == 0:
                continue
            f = int(f_idx[0])

            traffic_P = float(cfg.lambdaP[k])
            for j in range(i - 1):
                traffic_P *= float(cfg.gammaP[k, j])

            for s in range(cfg.num_nodes):
                if x[k, i - 1, s] == 1:
                    flussi[f, s] += traffic_P
                    energy_consumption[s] += cfg.pfs[f, s] * traffic_P

        # --- Costo link: cL * w[s1,s2] * traffico_B ---
        for i in range(1, lun):
            traffic_B = float(cfg.lambdaB[k])
            for j in range(i):
                traffic_B *= float(cfg.gammaB[k, j])

            for s1 in range(cfg.num_nodes):
                if x[k, i - 1, s1] != 1:
                    continue
                for s2 in range(cfg.num_nodes):
                    if x[k, i, s2] == 1:
                        links += cfg.c_ss[s1, s2] * traffic_B

    # --- Verifica vincolo capacità COMPUTAZIONALE ---
    # sum_{k,i,f} sigma[f,s] * x[k,i,s] * lambda[k] * prod(gamma) <= C[s]
    node_load = np.zeros(cfg.num_nodes, dtype=np.float64)
    for k in range(cfg.num_chains):
        lun = int(cfg.chains_len[k])
        for i in range(1, lun + 1):
            f_idx = np.where(cfg.chains[:, k] == i)[0]
            if len(f_idx) == 0:
                continue
            f = int(f_idx[0])
            traffic = float(cfg.lambdaP[k])
            for j in range(i - 1):
                traffic *= float(cfg.gammaP[k, j])
            for s in range(cfg.num_nodes):
                node_load[s] += cfg.sigma[f, s] * x[k, i - 1, s] * traffic

    node_excess = np.maximum(0.0, node_load - cfg.node_capacity)
    node_viol = float(np.sum(node_excess / np.maximum(cfg.node_capacity, 1e-9)))

    # --- Verifica vincolo capacità LINK ---
    # sum_{k,i} x[k,i,s1] * x[k,i+1,s2] * lambdaB[k] * prod(gammaB) <= Fss[s1,s2]
    link_load = np.zeros((cfg.num_nodes, cfg.num_nodes), dtype=np.float64)
    for k in range(cfg.num_chains):
        lun = int(cfg.chains_len[k])
        for i in range(1, lun):
            traffic_B = float(cfg.lambdaB[k])
            for j in range(i):
                traffic_B *= float(cfg.gammaB[k, j])
            for s1 in range(cfg.num_nodes):
                for s2 in range(cfg.num_nodes):
                    link_load[s1, s2] += x[k, i - 1, s1] * x[k, i, s2] * traffic_B

    link_excess = np.maximum(0.0, link_load - cfg.Fss)
    link_viol = float(np.sum(link_excess / np.maximum(cfg.Fss, 1e-9)))

    # --- Valore funzione obiettivo (fedele al minimize di CPLEX) ---
    fonalpha = float(np.sum(yk * cfg.lambdaP))
    foalpha  = cfg.alpha * fonalpha

    obj = (
        float(np.sum(attivazione)  * cfg.cI) +
        float(np.sum(attivazione2) * cfg.cA) +
        float(cfg.cVM * np.sum(powerVM))     +
        float(cfg.cP  * np.sum(energy_consumption)) +
        float(cfg.cL  * links)               -
        foalpha
    )

    components = ObjectiveComponent(
        attivazione=attivazione,
        attivazione2=attivazione2,
        powerVM=powerVM,
        energy_consumption=energy_consumption,
        delay=chain_delays,
        links=links,
        fonalpha=fonalpha,
    )

    return obj, components, yk, node_viol, link_viol


# ---------------------------------------------------------------------------
# Utility: calcolo Delay5 (pre-routing, per diagnostica)
# ---------------------------------------------------------------------------

def compute_delay5(cfg: EnvironmentConfig) -> np.ndarray:
    """
    Calcola Delay5[s, k] (dexpr CPLEX): stima del ritardo massimo per ogni
    coppia (server, catena) assumendo carico pieno (tutti i nodi attivi,
    traffico aggregato di tutte le catene).
    Usato per diagnostica e pre-filtering, non entra nella funzione obiettivo.
    """
    delay5 = np.zeros((cfg.num_nodes, cfg.num_chains), dtype=np.float64)

    for s in range(cfg.num_nodes):
        for k in range(cfg.num_chains):
            lun = int(cfg.chains_len[k])

            for i in range(1, lun + 1):
                f_idx = np.where(cfg.chains[:, k] == i)[0]
                if len(f_idx) == 0:
                    continue
                f = int(f_idx[0])

                numerator = float(cfg.num_functions) * cfg.sigma[f, s]

                traffic_demand = 0.0
                for k2 in range(cfg.num_chains):
                    pos_f_k2 = int(cfg.chains[f, k2])
                    if pos_f_k2 != 0:
                        t = float(cfg.lambdaP[k2])
                        for j in range(pos_f_k2 - 1):
                            t *= float(cfg.gammaP[k2, j])
                        traffic_demand += t

                denominator = (cfg.node_capacity[s]
                               - traffic_demand * cfg.num_functions * cfg.sigma[f, s])

                if denominator != 0:
                    delay5[s, k] += numerator / denominator
                else:
                    delay5[s, k] += np.inf

    return delay5