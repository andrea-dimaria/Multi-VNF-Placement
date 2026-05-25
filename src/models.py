from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional



@dataclass
class EnvironmentConfig:
    """
    Raggruppa le metriche statiche dell'ambiente di simulazione
    """
    num_nodes: int
    num_chains: int
    num_functions: int      
    node_capacity: np.ndarray     # shape(num_nodes,)               ops/s
    chains_len: np.ndarray        # shape(num_chains,)

    motor_consumption: np.ndarray # shape(num_nodes,)
    ce_consumption: np.ndarray    # shape(num_nodes,)

    chains: np.ndarray          # shape(num_functions,num_chains)

    Fss: np.ndarray  # shape(num_nodes,num_nodes)
    Rprop: np.ndarray     # shape(num_nodes,num_nodes)

    pfs: np.ndarray             # shape(num_functions,num_nodes)    W/pkt
    sigma: np.ndarray        # shape(num_functions,num_nodes)    ops/pkt
    pVM: np.ndarray             # shape(num_functions,num_nodes)    W

    beta_fs:np.ndarray          # shape(num_functions,num_nodes)
    c_ss: np.ndarray            # shape(num_nodes,num_nodes)    
    Rmax:np.ndarray             # shape(num_chains,)

    lambdaP: np.ndarray         # shape(num_chains,)                pkt/s
    gammaP: np.ndarray          # shape(num_chains,chains_len)
    lambdaB: np.ndarray         # shape(num_chains,)                Mb/s
    gammaB: np.ndarray          # shape(num_chains, chains_len)

    input_flow: np.ndarray      # shape(num_functions)          pkt/s
    chi: np.ndarray             # shape(num_nodes)

    cI:float
    cA:float
    cVM:float
    cP:float
    cL:float
    alpha:float

@dataclass
class OptimalPlacement:
    obj_function: np.float32
    z_fs: np.ndarray

@dataclass
class ObjectiveComponent:
    attivazione: Optional[np.ndarray] = None           #shape(num_nodes,) AQ10:AU10
    attivazione2: Optional[np.ndarray] = None          #shape(num_nodes,) AQ11:AU11
    powerVM: Optional[np.ndarray] = None               #shape(num_functions,num_nodes) AX10:BB17
    energy_consumption: Optional[np.ndarray] = None    #shape(num_nodes,) AQ13:AU13
    delay: Optional[np.ndarray] = None                 #shape(num_chains,) AZ2:BD2
    links: Optional[np.float32] = None                 #AQ14 
    fonalpha: Optional[np.float32] = None              #AQ15
    

@dataclass
class CplexResult:
    z_fs: Optional[np.ndarray] 
    active_nodes : Optional[np.ndarray] 
    obj_function: Optional[np.float32]
    y_k: Optional[np.ndarray]                      #shape(num_chains,) M33:Q33
    components: Optional[ObjectiveComponent] = field(
        default_factory=ObjectiveComponent
    )
    
