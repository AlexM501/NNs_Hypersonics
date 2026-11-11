#=====================================================
# Department of Mechanical Engineering, Purdue University
# ME 614: Computational Fluid Dynamics
# Fall 2018
# Julien Brillon
# Python 2.7.15 (ported to Python 3 / NumPy 2)
#=====================================================
# Import libraries
import os
import numpy as np # NumPy: contains basic numerical routines
import matplotlib.pyplot as plt # Matlab-like plotting
#=====================================================
# Resolve paths relative to this script's folder, independent of the working directory
script_dir = os.path.dirname(os.path.abspath(__file__))
data_fileType = 'txt'
subdirectories = [os.path.join(script_dir, 'Data') + os.sep, os.path.join(script_dir, 'Figures') + os.sep]
os.makedirs(subdirectories[1], exist_ok=True)
#=====================================================
# Me_study = [0,2,4,6,8,10,12,16,20]
# atleast_1d: a single-value file would otherwise give a float, not a list
Me_select = np.atleast_1d(np.loadtxt(os.path.join(script_dir, 'Me_select.txt'))).tolist()
# Me_study = [0,2,4,8,10]
wall_temperature_BC_types = ['Dirichlet','Neumann']
wall_temperature_BC_type = wall_temperature_BC_types[0]

def load_profile(var, Me):
    """Load eta and one solution variable for Mach Me; returns None if not generated yet."""
    subdirectory = subdirectories[0] + wall_temperature_BC_type + os.sep
    paths = [subdirectory + "%s_M_%g_BC_%s.%s" % (name, Me, wall_temperature_BC_type, data_fileType)
             for name in ('eta', var)]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        print('  Skipping Me = %g: no data (%s)' % (Me, os.path.basename(missing[0])))
        return None
    return np.loadtxt(paths[0]), np.loadtxt(paths[1])

if wall_temperature_BC_type == 'Dirichlet':
    figure_title = "Velocity Profiles in a Laminar, Compressible\n Boundary Layer over an Isothermal Flat Plate"
    figure_title_print = "Velocity Profiles in a Laminar, Compressible Boundary Layer over an Isothermal Flat Plate"
elif wall_temperature_BC_type == 'Neumann':
    figure_title = "Velocity Profiles in a Laminar, Compressible\n Boundary Layer over an Adiabatic Flat Plate"
    figure_title_print = "Velocity Profiles in a Laminar, Compressible Boundary Layer over an Adiabatic Flat Plate"

print('Plotting: ' + figure_title_print)
fig, ax = plt.subplots(figsize=(7,7))
ax.set_title(figure_title)
ax.set_ylabel(r"$\eta$")
ax.set_xlabel(r"$u/u_{e}$")
# ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0,6.0)
ax.set_aspect(0.25)

for Me in Me_select:
    data = load_profile('f', Me)
    if data is None:
        continue
    eta, f = data
    name = r'$M_{e} = %g$' % Me
    plt.plot(f[:,1],eta,label=name)

plt.grid()
plt.tight_layout()
leg = plt.legend(loc='best', ncol=1, shadow=True, fancybox=True, fontsize=8)
print(' ... Saving figure ...')
figure_name = "velocity_profile_%s" % wall_temperature_BC_type
figure_name = figure_name
figure_fileType = 'png'
subdirectory = subdirectories[1]
plt.savefig(subdirectory + figure_name + '.' + figure_fileType,format=figure_fileType,dpi=500)
plt.close()

if wall_temperature_BC_type == 'Dirichlet':
    figure_title = "Temperature Profiles in a Laminar, Compressible\n Boundary Layer over an Isothermal Flat Plate"
    figure_title_print = "Temperature Profiles in a Laminar, Compressible Boundary Layer over an Isothermal Flat Plate"
elif wall_temperature_BC_type == 'Neumann':
    figure_title = "Temperature Profiles in a Laminar, Compressible\n Boundary Layer over an Adiabatic Flat Plate"
    figure_title_print = "Temperature Profiles in a Laminar, Compressible Boundary Layer over an Adiabatic Flat Plate"

print('Plotting: ' + figure_title_print)
fig, ax = plt.subplots(figsize=(7,7))
ax.set_title(figure_title)
ax.set_ylabel(r"$\eta$")
ax.set_xlabel(r"$T/T_{e}$")
# ax.set_xlim(0.0,.0)
ax.set_ylim(0.0,6.0)

if wall_temperature_BC_type == 'Dirichlet':
    ax.set_aspect(0.1)
elif wall_temperature_BC_type == 'Neumann':
    ax.set_aspect(0.1)

for Me in Me_select:
    data = load_profile('T_ratio', Me)
    if data is None:
        continue
    eta, T_ratio = data
    name = r'$M_{e} = %g$' % Me
    plt.plot(T_ratio,eta,label=name)

plt.grid()
plt.tight_layout()
leg = plt.legend(loc='best', ncol=1, shadow=True, fancybox=True, fontsize=8)
print(' ... Saving figure ...')
figure_name = "temperature_profile_%s" % wall_temperature_BC_type
figure_name = figure_name
figure_fileType = 'png'
subdirectory = subdirectories[1]
plt.savefig(subdirectory + figure_name + '.' + figure_fileType,format=figure_fileType,dpi=500)
plt.close()

#=====================================================
# Wall-normal velocity v
#=====================================================
# From the stream function in Howarth-Dorodnitsyn coordinates:
#   (v/ue)*sqrt(Re_x) = [ I(eta)*f' - (T/Te)*f ] / sqrt(2),   I(eta) = int_0^eta T/Te deta'
# Re_x = rho_e*ue*x/mu_e (edge conditions). Physical v at station x: v/ue = V / sqrt(Re_x).
# Incompressible check (T/Te = 1): V -> (eta*f' - f)/sqrt(2) -> 0.8604 in the freestream.
def v_profile(eta, f, T_ratio):
    I = np.concatenate(([0.0], np.cumsum(0.5*(T_ratio[1:] + T_ratio[:-1])*np.diff(eta))))
    return (I*f[:,1] - T_ratio*f[:,0])/np.sqrt(2.0)

if wall_temperature_BC_type == 'Dirichlet':
    figure_title = "Wall-Normal Velocity Profiles in a Laminar, Compressible\n Boundary Layer over an Isothermal Flat Plate"
elif wall_temperature_BC_type == 'Neumann':
    figure_title = "Wall-Normal Velocity Profiles in a Laminar, Compressible\n Boundary Layer over an Adiabatic Flat Plate"

print('Plotting: ' + figure_title.replace('\n', ''))
fig, ax = plt.subplots(figsize=(7,7))
ax.set_title(figure_title)
ax.set_ylabel(r"$\eta$")
ax.set_xlabel(r"$\frac{v}{u_{e}}\sqrt{Re_{x}}$")
ax.set_ylim(0.0,6.0)

for Me in Me_select:
    data_f = load_profile('f', Me)
    data_T = load_profile('T_ratio', Me)
    if data_f is None or data_T is None:
        continue
    eta, f = data_f
    _, T_ratio = data_T
    V = v_profile(eta, f, T_ratio)
    # Save alongside the solver output, same naming convention
    filename = "vRex_M_%g_BC_%s" % (Me, wall_temperature_BC_type)
    np.savetxt(subdirectories[0] + wall_temperature_BC_type + os.sep + filename + '.' + data_fileType, V)
    plt.plot(V, eta, label=r'$M_{e} = %g$' % Me)

plt.grid()
plt.tight_layout()
leg = plt.legend(loc='best', ncol=1, shadow=True, fancybox=True, fontsize=8)
print(' ... Saving figure ...')
figure_name = "v_velocity_profile_%s" % wall_temperature_BC_type
plt.savefig(subdirectories[1] + figure_name + '.' + figure_fileType,format=figure_fileType,dpi=500)
plt.close()

# filename = "g_M_%g_BC_%s" % (Me,wall_temperature_BC_type)
# np.savetxt(subdirectory+filename+'.'+data_fileType, g)
# filename = "T_ratio_M_%g_BC_%s" % (Me,wall_temperature_BC_type)
# np.savetxt(subdirectory+filename+'.'+data_fileType, T_ratio)
# filename = "yxRex_M_%g_BC_%s" % (Me,wall_temperature_BC_type)
# np.savetxt(subdirectory+filename+'.'+data_fileType, y_xRe_x)



# #=====================================================
# def plot_F():
#   global eta
#   # Post processing
#   figure_title = "Velocity Profile"
#   figure_title_print = figure_title
#   print('Plotting: ' + figure_title_print)
#   fig, ax = plt.subplots(figsize=(7,7))
#   ax.set_title(figure_title)
#   ax.set_ylabel(r"$\frac{y}{x}\sqrt{Re_{x}}$")
#   ax.set_xlabel(r"$u/u_{e}$")
    
#   ax.set_xlim(0.0, 1.0)
#   # ax.set_ylim(0.0, 40)
#   # ax.set_aspect(0.06)
#   # plt.ylim(a,b)
#   plt.plot(f[:,0],eta,label="f")
#   plt.plot(f[:,1],eta,label="f'")
#   plt.plot(f[:,2],eta,label="f''")

#   plt.grid()
#   plt.tight_layout()
#   leg = plt.legend(loc='best', ncol=1, shadow=True, fancybox=True, fontsize=8)
    
#   plt.show()
    
#   # print(' ... Saving figure ...')
#   # figure_name = "iters_vs_omega_n_%i_log10Re_%i" % (n[j],np.abs(Re))
#   # figure_name = figure_name+file_ext
#   # figure_fileType = 'png'
#   # subdirectory = subdirectories[1]
#   # plt.savefig(subdirectory + figure_name + '.' + figure_fileType,format=figure_fileType,dpi=500)
#   # plt.close()
# #=====================================================
# def plot_G(g):
#   global eta
#   # Post processing
#   figure_title = "Total Enthalpy Profile"
#   figure_title_print = figure_title
#   print('Plotting: ' + figure_title_print)
#   fig, ax = plt.subplots()
#   ax.set_title(figure_title)
#   ax.set_ylabel(r"$\frac{y}{x}\sqrt{Re_{x}}$")
#   ax.set_xlabel(r"$h_0/(h_0)_{e}$")

#   # plt.ylim(a,b)

#   plt.plot(g[:,0],eta,label="g")
#   plt.plot(g[:,1],eta,label="g'")

#   plt.grid()
#   plt.tight_layout()
#   leg = plt.legend(loc='best', ncol=1, shadow=True, fancybox=True, fontsize=8)

#   plt.show()
#   # leg = plt.legend(loc='best', ncol=1, shadow=True, fancybox=True, fontsize=8)
#   # print(' ... Saving figure ...')
#   # figure_name = "iters_vs_omega_n_%i_log10Re_%i" % (n[j],np.abs(Re))
#   # figure_name = figure_name+file_ext
#   # figure_fileType = 'png'
#   # subdirectory = subdirectories[1]
#   # plt.savefig(subdirectory + figure_name + '.' + figure_fileType,format=figure_fileType,dpi=500)
#   # plt.close()
# #=====================================================
# def plot_T(T_ratio):
#   global eta, y_var
#   # Post processing
#   figure_title = "Temperature Profile"
#   figure_title_print = figure_title
#   print('Plotting: ' + figure_title_print)
#   fig, ax = plt.subplots(figsize=(7,7))
#   ax.set_title(figure_title)

#   if y_var == 'eta':
#       ax.set_ylabel(r"$\eta$")
#   elif y_var == 'y_xRe_x':
#       ax.set_ylabel(r"$\frac{y}{x}\sqrt{Re_{x}}$")
#   ax.set_xlabel(r"$T/T_{e}$")
    
#   # ax.set_xlim(0.0, 4.0) # 4.0
#   # ax.set_ylim(0.0, 10) #40.0
#   # ax.set_aspect(0.5)

#   plt.plot(T_ratio,eta)

#   plt.grid()
#   plt.tight_layout()

#   plt.show()
#   # leg = plt.legend(loc='best', ncol=1, shadow=True, fancybox=True, fontsize=8)
#   # print(' ... Saving figure ...')
#   # figure_name = "iters_vs_omega_n_%i_log10Re_%i" % (n[j],np.abs(Re))
#   # figure_name = figure_name+file_ext
#   # figure_fileType = 'png'
#   # subdirectory = subdirectories[1]
#   # plt.savefig(subdirectory + figure_name + '.' + figure_fileType,format=figure_fileType,dpi=500)
#   # plt.close()
# #=====================================================