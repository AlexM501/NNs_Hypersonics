

import numpy as np
import os

data_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else r"C:\Users\alexm\JAX\BlasiusBL"

u_data = np.loadtxt(os.path.join(data_dir, "sol_u.csv"), delimiter=",")
v_data = np.loadtxt(os.path.join(data_dir, "sol_v.csv"), delimiter=",")