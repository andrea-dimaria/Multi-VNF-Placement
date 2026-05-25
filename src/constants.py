from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent 
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
FLAG = BASE_DIR / "stop_training.flag"
LOGS = BASE_DIR /"logs"
MODELS = BASE_DIR / "models"

FIGURES = BASE_DIR / "figures"

EXCEL = DATA_DIR / "VNFNEW2_12.xlsm"
CPLEX_MOD = DATA_DIR / "modello.mod"
CPLEX_DAT = DATA_DIR / "dati.dat"

RIFERIMENTI = RESULTS_DIR / "risultati_ottimali.pkl"
RIFERIMENTI_AGENTE = RESULTS_DIR / "risultati_ottimali_agente.pkl"

DEVICE = "cpu" # "cuda"

