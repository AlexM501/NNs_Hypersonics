# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 12:02:40 2026

@author: alexm
"""

# %%

import jax.numpy as jnp
from jax import grad, jit, vmap
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from tqdm import trange
from matplotlib.lines import Line2D
from pathlib import Path

#Number of grid points in each direction

dx = 0.0002
dy = 0.001
Re = 10000

x_lim, y_lim = [[-0.5,1.5], [0,0.4]]   #Domain Limits

Nx = int(round((x_lim[1] - x_lim[0]) / dx + 1, 0))
Ny = int(round((y_lim[1] - y_lim[0])/ dy + 1, 0))

x = np.linspace(x_lim[0], x_lim[1], Nx) #create array of x coordinates
y = np.linspace(y_lim[0], y_lim[1], Ny) #create array of y coordinates


X, Y = np.meshgrid(x, y, indexing='ij')

#initialise solution 

sol = np.zeros((2, Nx, Ny))

#Boundary conditions

idx_s = int(-x_lim[0] / dx)

sol[0,0,:] = 1   #Freestream
sol[1,0,:] = 0   #Freestream

sol[0, 0:idx_s, :] = 1  #no boundary


sol[0,(idx_s):-1,0] = 0  #u = 0 at wall
sol[1,:,0] = 0  #v = 0 at wall
sol[0,:,-1] = 1
sol[1,:,-1] = 0

for i in trange(Nx-1, desc="Marching in x"):
    
    for j in range(Ny)[1:]:
    
        
        u_ij = sol[0,i,j]
        if u_ij < 0:
            raise ValueError(f"Non-physical solution at grid index {i},{j}", )
        

        u_ijm1 = sol[0,i,j-1]
        
        v_ij = sol[1,i,j]
        v_i1jm = sol[1,i+1,j-1]

        if j < Ny-1:

            u_ij1 = sol[0,i,j+1]

            sol[0,i+1,j] =  u_ij + (dx/u_ij)*(  (1/Re)*(( u_ij1 - 2*u_ij +  u_ijm1 )/ (dy**2))  -  v_ij*( (u_ij1-u_ijm1)/(2*dy) )) 
        
        u_i1j = sol[0,i+1,j]
        u_i1jm = sol[0,i+1,j-1]
        
        sol[1,i+1,j] =  v_i1jm - (dy/(2*dx))*( u_i1j -  u_ij + u_i1jm -  u_ijm1 )



def skin_cf(sol):
    
    cf = np.zeros(sol.shape[1])
    
    for i in range(sol.shape[1]):
        
        
        cf[i] = (2/Re)*(   (sol[0,i,1] - sol[0,i,0]) / dy )
    
    return cf
        
# %%
print(sol.shape)

plt.figure(1)
plt.title('u')
#plt.contourf(X, Y, sol[0], cmap='inferno', levels=np.linspace(0, 1, 101))
cf = plt.contourf(X, Y, sol[0], cmap='inferno', levels=np.linspace(0, 1, 101))
plt.colorbar(cf, label="u")              # attach to the filled plot explicitly

cs_n = plt.contour(X, Y, sol[0], levels=[0.99], colors="black", linewidths=1, linestyles="--",label='Numerical δ(99)')
cs_99 = plt.plot(X[idx_s+1:], 5 * np.sqrt(X[idx_s+1:] / Re), "r-", lw=1, label="Blasius δ = 5√(x/Re)")

legend_lines = [
    Line2D([0], [0], color="black", lw=1, linestyle="--",
           label="Numerical δ(99)"),
    Line2D([0], [0], color="red", lw=1, linestyle="-",
           label="Blasius δ = 5√(x/Re)")
]


plt.legend(handles=legend_lines)
plt.show()
plt.ylabel('Y') 
plt.xlabel('X') 


out_dir = Path(__file__).resolve().parent   # save next to this script, not in the working directory
out_file = out_dir / f"sol_Re{Re}.npz"      # Reynolds number in the file name, e.g. sol_Re10000.npz
np.savez_compressed(out_file, u=sol[0], v=sol[1])   # compressed float64, keys 'u' and 'v'
print(f"Saved {out_file}")

plt.figure(2)
plt.title('Skin friction coefficient')
plt.plot(X, skin_cf(sol))
plt.plot(X[idx_s+1:], 0.664/(np.sqrt(Re*X[idx_s+1:])))
plt.show()
plt.ylabel('cf') 
plt.xlabel('X') 
plt.legend(['Numerical', 'Exact']) 



plt.figure(3)
plt.title('v')
plt.contourf(X, Y, sol[1], cmap='inferno', levels=np.linspace(0, 0.3, 101))
plt.colorbar()
plt.ylabel('Y') 
plt.xlabel('X') 
plt.show()


