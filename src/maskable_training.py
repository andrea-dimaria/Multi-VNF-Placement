from __future__ import annotations

import os
import argparse
from datetime import datetime
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces


from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import (
    BaseCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor

from src.config_loader import load_config, EXCEL
from src.models import EnvironmentConfig, OptimalPlacement, CplexResult, ObjectiveComponent
from src.environment import Environment


# ---------------------------------------------------------------------------
# Wrapper per allineare la firma di reset() all'API Gymnasium standard
# in refactor potrebbe non essere necessario
# ---------------------------------------------------------------------------
class EnvironmentWrapper(gym.Wrapper):
    """
    Risolve l'incompatibilità della firma reset() con Gymnasium/SB3:
    - espone reset(seed, options) come richiesto da Gymnasium
    """

    def __init__(self, cfg: EnvironmentConfig, seed: Optional[int]):
        env = Environment(cfg, seed)
        super().__init__(env)
        

    def valid_action_mask(self):
        return self.env.valid_action_mask()

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed)
        return obs, info

    def step(self, action):
        return self.env.step(action)


# ---------------------------------------------------------------------------
# Callback per il logging personalizzato su TensorBoard
# ---------------------------------------------------------------------------
from collections import deque
class TrainingMetricsCallback(BaseCallback):
    """
    Logga su TensorBoard:
      - reward medio per episodio
      - gap % rispetto all'ottimo di CPLEX (minimizzazione)
      - percentuale di placement validi
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        
        self._ep_rewards= deque(maxlen=100)
        self._ep_gaps= deque(maxlen=100)
        self._valid_count: int = 0
        self._total_count: int = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for i, info in enumerate(infos):
            self._total_count += 1

            obj = info.get("obj")
            cplex_obj = info.get("cplex_obj")
            is_valid = info.get("is_valid", False)
            
            # 1. Calcoliamo metriche sull'obiettivo SOLO per i placement validi
            if is_valid:
                self._valid_count += 1
                
                if obj is not None and cplex_obj is not None:
                    if not np.isinf(cplex_obj):
                        # La formula è matematicamente identica alla tua reward
                        gap_pct = ((obj - cplex_obj) / max(abs(cplex_obj), 1.0)) * 100.0
                        self._ep_gaps.append(float(gap_pct))

            if dones[i]:
                ep_info = info.get("episode")
                if ep_info is not None:
                    self._ep_rewards.append(float(ep_info["r"]))

        # Logga ogni 1000 step
        if self.num_timesteps % 1000 == 0:
            if self._ep_rewards:
                # Passa direttamente la deque.
                mean_rew = float(np.mean(self._ep_rewards))
                self.logger.record("train/mean_episode_reward", mean_rew)

            if self._ep_gaps:
                mean_gap = float(np.mean(self._ep_gaps))
                self.logger.record("train/cplex_gap_mean_pct", mean_gap)
                
                median_gap = float(np.median(self._ep_gaps))
                self.logger.record("train/cplex_gap_median_pct", median_gap)

            if self._total_count > 0:
                valid_pct = (self._valid_count / self._total_count) * 100.0
                self.logger.record("train/valid_placement_pct", valid_pct)

        return True

class PlacementSnapshotCallback(BaseCallback):
    """
    Ogni `snapshot_freq` timesteps esegue un episodio deterministico completo
    con il modello corrente e stampa a console il placement scelto (z_fs),
    il valore della funzione obiettivo e il gap % rispetto all'ottimo.
 
    Usa un ambiente dedicato e separato dagli ambienti di training.
    """
 
    def __init__(
        self,
        snapshot_env: gym.Env,
        cfg: EnvironmentConfig,
        ref_placement: OptimalPlacement,
        snapshot_freq: int = 1_000,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self._snap_env = snapshot_env
        self._cfg = cfg
        self._ref = ref_placement
        self._snapshot_freq = snapshot_freq
        self._last_snapshot: int = 0
 
    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_snapshot < self._snapshot_freq:
            return True
        self._last_snapshot = self.num_timesteps
        self._run_snapshot()
        return True
 
    def _run_snapshot(self) -> None:
        obs, _ = self._snap_env.reset()
        done = False
        best_action: Optional[np.ndarray] = None
        best_reward = -np.inf
 
        # Raccoglie tutte le azioni dell'episodio e tiene quella con reward migliore
        while not done:
            action_masks = self._snap_env.valid_action_mask()
            action, _ = self.model.predict(obs,action_masks=action_masks, deterministic=True)
            obs, reward, terminated, truncated, info = self._snap_env.step(action)
            done = terminated or truncated
            if float(reward) > best_reward:
                best_reward = float(reward)
                best_action = action.copy()
 
        if best_action is None:
            return
 
        # Ricostruisce z_fs dal miglior action osservato
        from src.environment import decode_action
        z_fs = decode_action(best_action, self._cfg)
 
        F, N = self._cfg.num_functions, self._cfg.num_nodes
        ref_val = self._ref.obj_function
 
        # Calcola obj se il placement è valido (ogni funzione esattamente su 1 nodo)
        valid = np.all(np.sum(z_fs, axis=1) == 1)
 
        sep = "─" * 52
        print(f"\n{sep}")
        print(f"  PLACEMENT SNAPSHOT @ {self.num_timesteps:,} timesteps")
        print(sep)
        print(f"  {'Funzione':<12} {'Nodo assegnato':>16}  {'Valido':>8}")
        print(f"  {'─'*12} {'─'*16}  {'─'*8}")
        for f in range(F):
            assigned = np.where(z_fs[f] == 1)[0]
            node_str = str(int(assigned[0])) if len(assigned) == 1 else "—"
            ok = "✓" if len(assigned) == 1 else "✗"
            print(f"  f{f:<11} {node_str:>16}  {ok:>8}")
 
        print(f"\n  Placement valido : {'Sì' if valid else 'No'}")
 
        if valid:
            from src.environment import compute_obj
            
            active = self._snap_env.unwrapped.active_nodes
            obj = compute_obj(self._cfg, active, z_fs)
            gap_pct = (obj - ref_val) / abs(ref_val) * 100.0
            print(f"  Obj function     : {obj:.4f}")
            print(f"  Riferimento      : {ref_val:.4f}")
            print(f"  Gap vs ottimo    : {gap_pct:+.2f}%")
            print(f"  Nodi attivi      : {active}")
        else:
            print(f"  Obj function     : N/A (placement non valido)")
 
        print(f"{sep}\n")

class StopTrainingOnFlagCallback(BaseCallback):
    from src.constants import FLAG
    def __init__(self, flag_path: str = FLAG, verbose: int=1):
        super().__init__(verbose)
        self.flag_path = flag_path


    def _on_step(self) -> bool:
        if os.path.exists(self.flag_path):
            if self.verbose > 0:
                print(f"\n[Callback] Trovato il file '{self.flag_path}'!")
                print("[Callback] Interruzione pulita dell'addestramento in corso...")
            try:
                os.remove(self.flag_path)
                if self.verbose > 0:
                    print(f"[Callback] File '{self.flag_path}' rimosso con successo.")
            except OSError as e:
                print(f"[Callback] Impossibile rimuovere il file flag: {e}")
            return False
        return True
# ---------------------------------------------------------------------------
# Funzione di factory per creare l'ambiente (richiesta da make_vec_env)
# togliendo il wrapper da env potrebbe non essere necessario (?)
# ---------------------------------------------------------------------------

def mask_fn(env: gym.Env) ->np.ndarray:
    return env.unwrapped.valid_action_mask()


def make_env(cfg, env_seed):
    def _init():
        # 1. Inizializza l'ambiente base
        env = Environment(cfg, seed=env_seed)
        
        # 2. Applica i wrapper al singolo ambiente PRIMA di vettorizzarlo
        env = Monitor(env) 
        env = ActionMasker(env, action_mask_fn=mask_fn)
        
        return env
    
    return _init

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(
    excel_path: str,
    total_timesteps: int,
    max_steps_per_episode: int,
    n_envs: int,
    seed: int,
    log_dir: str,
    model_save_path: str,
    eval_freq: int,
    n_eval_episodes: int,
    # Iperparametri PPO
    learning_rate: float,
    n_steps: int,
    batch_size: int,
    n_epochs: int,
    gamma: float,
    gae_lambda: float,
    clip_range: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    resume: Optional[str] = None,
):
    from src.constants import LOGS, MODELS
    run_id = datetime.now().strftime("%m%d_%H%M")
    tb_log_dir = os.path.join(log_dir, f"mask_ppo_{run_id}")
    os.makedirs(tb_log_dir, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)

    print(f"[{run_id}] Caricamento configurazione da: {EXCEL}")
    cfg = load_config(EXCEL)
    

    print(f"  num_nodes={cfg.num_nodes}, num_functions={cfg.num_functions}, "
          f"num_chains={cfg.num_chains}")
    

    # Crea ambienti vettorizzati (DummyVecEnv → CPU single-process, più stabile per debug)
    env_fns = [make_env(cfg, seed + i) for i in range(n_envs)]
    #vec_env = DummyVecEnv(env_fns)
    vec_env = SubprocVecEnv(env_fns)

    log_callback = TrainingMetricsCallback(verbose=1)
    stop_callback = StopTrainingOnFlagCallback()
    
    #eval_env = DummyVecEnv([make_env(cfg,env_seed=seed+9999)])
    eval_env = SubprocVecEnv([make_env(cfg,env_seed=seed+9999)])
    callbacks = CallbackList([log_callback, 
                              stop_callback, 
                              MaskableEvalCallback(
                                eval_env,
                                best_model_save_path=os.path.join(MODELS, f"mask_best_{run_id}"),
                                log_path=tb_log_dir,
                                eval_freq=max(eval_freq // n_envs, 1),
                                n_eval_episodes=n_eval_episodes,
                                deterministic=True,
                                render=False,
                                verbose=1,),
                            ])

    # Policy kwargs: rete MLP per obs Dict → MultiInputPolicy
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256],
                      vf=[256, 256]),
    )
    from src.constants import DEVICE
    if resume:
        print(f"Carico modello da {resume} ...")
        model = MaskablePPO.load(resume,
                         env = vec_env,
                         learning_rate=learning_rate,
                         n_steps=n_steps,
                         batch_size=batch_size,
                         n_epochs=n_epochs,
                         gamma=gamma,
                         gae_lambda=gae_lambda,
                         clip_range=clip_range,
                         ent_coef=ent_coef,
                         vf_coef=vf_coef,
                         max_grad_norm=max_grad_norm,
                         device=DEVICE,
                         verbose=1,
                         seed=seed,)
    else:
        model = MaskablePPO(
            policy="MultiInputPolicy",
            env=vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log_dir,
            device=DEVICE,
            verbose=1,
            seed=seed,
        )

    print(f"\nParametri PPO:")
    print(f"  lr={learning_rate}, n_steps={n_steps}, batch_size={batch_size}, "
          f"n_epochs={n_epochs}")
    print(f"  gamma={gamma}, gae_lambda={gae_lambda}, clip_range={clip_range}")
    print(f"  ent_coef={ent_coef}, vf_coef={vf_coef}")
    print(f"\nLog TensorBoard: {tb_log_dir}")
    print(f"Avvio training per {total_timesteps} timesteps...\n")
    

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        tb_log_name="MaskPPO",
        progress_bar=True,
        reset_num_timesteps=not bool(resume),
    )

    final_path = os.path.join(MODELS, f"mask_ppo_final_{run_id}")
    model.save(final_path)
    print(f"\nModello salvato in: {final_path}.zip")
    print(f"TensorBoard: tensorboard --logdir {tb_log_dir}")

    vec_env.close()
    eval_env.close()
    return model

def evaluate(
    excel_path: str,
    model_path: str,
    max_steps_per_episode: int,
    seed: int
):
    from src.constants import RESULTS_DIR, DEVICE, RIFERIMENTI
    import pickle
    import os
    import numpy as np
    from sb3_contrib import MaskablePPO
    

    print(f"\n--- AVVIO VALUTAZIONE ---")
    print(f"Caricamento configurazione da: {excel_path}")
    
    # Carica la configurazione e il posizionamento ottimo di riferimento
    cfg = load_config(EXCEL)
    with open(RIFERIMENTI, "rb") as f:
        ottimi_dinamici = pickle.load(f) 

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Impossibile trovare il modello al percorso: {model_path}")

    env = Environment(cfg, seed)
    
    print(f"Caricamento modello MaskablePPO da: {model_path}")
    model = MaskablePPO.load(model_path)

    # 1. Resettiamo l'ambiente
    obs, info = env.reset()
    nodi_attuali = env.active_nodes
    
    key = tuple(nodi_attuali.tolist())
    risultato_ottimo = ottimi_dinamici.get(key, None)
    
    # Preveniamo il crash se lo scenario non è nel dizionario
    if risultato_ottimo is None or np.isinf(risultato_ottimo.obj_function):
        ottimo_cplex = np.inf
        print("ATTENZIONE: Scenario non presente nel dataset o Infeasible per CPLEX.")
    else:
        ottimo_cplex = risultato_ottimo.obj_function

    # 2. Previsione
    action_masks = env.valid_action_mask()
    action, _states = model.predict(obs, action_masks=action_masks, deterministic=True)

    # 3. Step
    obs, reward, terminated, truncated, info = env.step(action)

    z_fs = info["placement"]
    obj_function = info.get("obj", "Errore: Obj non calcolata")
    chains = info.get("y_k")
    
    # Evitiamo divisioni per zero o calcoli strani se CPLEX è infinito
    if np.isinf(ottimo_cplex):
        perc = np.inf
    else:
        perc = (obj_function - ottimo_cplex) / max(abs(ottimo_cplex), 1.0)

    # --- STAMPA DEI RISULTATI ---
    print("\n--- RISULTATI DEL POSIZIONAMENTO ---")
    print(f"Stato dei Nodi (1=Attivo, 0=Spento): {env.active_nodes}")
    print(f"Reward Ottenuta: {reward:.4f}")
    print(f"Catene soddisfatte agente: {chains}")
    print(f"Catene soddisfatte CPLEX: {risultato_ottimo.y_k}")
    
    if isinstance(obj_function, (int, float)):
        print(f"Funzione Obiettivo Agente: {obj_function:.4f}")
        print(f"Funzione Obiettivo Riferimento (CPLEX): {ottimo_cplex:.4f}")
        if not np.isinf(perc):
            print(f"Distanza Agente-Riferimento: {perc*100:.2f}%")
    else:
        print(f"Valore Funzione Obiettivo: {obj_function}")

    # --- DIFFERENZE DI PLACEMENT PER NODO ---
    # Per ogni nodo: (n. funzioni piazzate dall'agente) - (n. funzioni piazzate da CPLEX)
    # Positivo → agente carica più funzioni; Negativo → agente carica meno funzioni
    print("\n--- DIFFERENZE DI PLACEMENT PER NODO (Agente - CPLEX) ---")
    cplex_z_fs = risultato_ottimo.z_fs
    num_nodes = cfg.num_nodes
    any_diff = False
    for n in range(num_nodes):
        agent_count = int(np.sum(z_fs[:, n]))
        cplex_count = int(np.sum(cplex_z_fs[:, n]))
        diff = agent_count - cplex_count
        sign = f"+{diff}" if diff > 0 else str(diff)
        marker = " ◄" if diff != 0 else ""
        print(f"  Nodo {n}: {sign}{marker}")
        if diff != 0:
            any_diff = True
    if not any_diff:
        print("  Placement identico a CPLEX su tutti i nodi.")

    print("\n--- MATRICE DI PLACEMENT (z_fs) AGENTE ---")
    print(z_fs)
    print("\n--- MATRICE DI PLACEMENT (z_fs) CPLEX ---")
    print(risultato_ottimo.z_fs)

    print("\n--- MAPPA POSIZIONI ---")
    is_valid = True
    
    for f in range(cfg.num_functions):
        nodi_assegnati = np.where(z_fs[f] == 1)[0].tolist()
        
        if len(nodi_assegnati) == 0:
            # L'agente ha deciso di non piazzare la funzione (lecito per risparmiare)
            print(f"  Funzione {f} --> NON ALLOCATA (Disattivata)")
        else:
            nodi_validi = []
            nodi_invalidi = []
            
            # Controlliamo ogni singola copia piazzata per questa funzione
            for nodo in nodi_assegnati:
                if env.active_nodes[nodo] == 1:
                    nodi_validi.append(nodo)
                else:
                    nodi_invalidi.append(nodo)
            
            if len(nodi_validi) > 0:
                print(f"  Funzione {f} --> Allocata correttamente sui nodi {nodi_validi}")
                
            if len(nodi_invalidi) > 0:
                print(f"  Funzione {f} --> Allocata su Nodi SPENTI {nodi_invalidi} (ERRORE STRUTTURALE!)")
                is_valid = False

    print("\nEsito posizionamento valido:", "SUPERATO" if is_valid else "FALLITO")
    print("------------------------------------------\n")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Training PPO per function placement")

    # Percorsi
    p.add_argument("--excel", type=str, default=EXCEL,
                   help="Percorso file Excel con la configurazione")
    p.add_argument("--log-dir", type=str, default="logs",
                   help="Cartella per i log TensorBoard")
    p.add_argument("--save-path", type=str, default="models",
                   help="Cartella dove salvare i modelli")

    # Training
    p.add_argument("--timesteps", type=int, default=1_000_000,
                   help="Numero totale di timesteps")
    p.add_argument("--max-steps", type=int, default=200,
                   help="Step massimi per episodio")
    p.add_argument("--n-envs", type=int, default=4,
                   help="Numero di ambienti paralleli")
    p.add_argument("--seed", type=int, default=13)
    
    p.add_argument("--eval-freq", type=int, default=100_000,
                   help="Frequenza di valutazione (in timesteps)")
    p.add_argument("--n-eval-episodes", type=int, default=10)
    p.add_argument("--resume-from",type=str, default=None)
    p.add_argument("--eval", action="store_true")
    
    # Iperparametri PPO
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--n-steps", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.eval:
        if not args.resume_from:
            print("specifica il path del modello")
        else:
            evaluate(
                excel_path=args.excel,
                model_path=args.resume_from,
                max_steps_per_episode=args.max_steps,
                seed = args.seed,
            )
    else:
        train(
            excel_path=args.excel,
            total_timesteps=args.timesteps,
            max_steps_per_episode=args.max_steps,
            n_envs=args.n_envs,
            seed=int(args.seed),
            log_dir=args.log_dir,
            model_save_path=args.save_path,
            eval_freq=args.eval_freq,
            n_eval_episodes=args.n_eval_episodes,
            resume=args.resume_from,
            
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
        
        )