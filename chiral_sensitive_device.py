import meep as mp
from meep.materials import Au
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# KONFIGURACJA
# ==========================================
resolution = 30 # 120 dla gap = 0.05 daje 6 pxl ale brakuje ramu :)))       
s_cell = 4.0 # wymiar xy komórki obliczeniowej
cell_z = 3.0 # wymiar z komórki obliczeniowej           
pml_thick = 0.5     
fcen = 1.0              
df = 0.5                
nfreq = 50              

# Materiały
#Au = mp.Medium(epsilon=1, E_susceptibilities=[mp.DrudeSusceptibility(frequency=0.5, gamma=0.1, sigma=10.0)])
Si = mp.Medium(index=3.4)

# ==========================================
# GEOMETRIA asymetryczna
# ==========================================
L = 1.4  
W = 0.3  
h_gold = 0.1 
asymmetry_factor = 2.0 # aby dostroić wydajność można to zwiększyć?
gap = 0.1 # zmniejszenie przerwy zwiększy czułość?

def build_geometry():
    geometry = []
    
    # Podłoże (Krzem)
    geometry.append(mp.Block(mp.Vector3(mp.inf, mp.inf, 2.0), 
                             center=mp.Vector3(0, 0, -1.0),
                             material=Si))
    
    z_gold = h_gold/2
    L_y = L * asymmetry_factor
    
    # KRZYŻ CENTRALNY
    # Pionowa belka
    geometry.append(mp.Block(mp.Vector3(W, L_y, h_gold), 
                             center=mp.Vector3(0,0,z_gold), material=Au))
    # Pozioma belka
    geometry.append(mp.Block(mp.Vector3(L, W, h_gold), 
                             center=mp.Vector3(0,0,z_gold), material=Au))
    
    # RAMIONA 
    # długości ramion
    len_arm_vertical   = L_y/2 - W/2 - gap
    len_arm_horizontal = L/2   - W/2 - gap
    
    # Pozycjonowanie
    # Ramiona prawe i lewe
    pos_x_vert = L/2 + gap + W/2
    pos_y_vert = -W/2 + len_arm_vertical/2
    
    # Ramiona górne i dolne
    pos_y_horiz = L_y/2 + gap + W/2
    pos_x_horiz_center = W/2 - len_arm_horizontal/2 

    # Ramię Prawe (Pionowe w górę)
    geometry.append(mp.Block(mp.Vector3(W, len_arm_vertical, h_gold),
                    center=mp.Vector3(pos_x_vert, pos_y_vert, z_gold), 
                    material=Au))

    # Ramię Lewe (Pionowe w dół)
    geometry.append(mp.Block(mp.Vector3(W, len_arm_vertical, h_gold),
                    center=mp.Vector3(-pos_x_vert, -pos_y_vert, z_gold), 
                    material=Au))

    # Ramię Górne (Poziome w lewo)
    center_x_top = W/2 - len_arm_horizontal/2
    
    geometry.append(mp.Block(mp.Vector3(len_arm_horizontal, W, h_gold),
                    center=mp.Vector3(center_x_top, pos_y_horiz, z_gold), 
                    material=Au))
                    
    # Ramię Dolne (Poziome w prawo)
    geometry.append(mp.Block(mp.Vector3(len_arm_horizontal, W, h_gold),
                    center=mp.Vector3(-center_x_top, -pos_y_horiz, z_gold), 
                    material=Au))
                    
    return geometry

# ==========================================
# FUNKCJA SYMULACYJNA
# ==========================================
def run_simulation(rotation_angle):
    alpha = np.radians(rotation_angle)

    source_z = 0.9
    flux_z = 0.6
    
    sources = [
        mp.Source(mp.GaussianSource(fcen, fwidth=df), component=mp.Ey, center=mp.Vector3(0,0,source_z), size=mp.Vector3(s_cell,s_cell,0), amplitude=np.cos(alpha)),
        mp.Source(mp.GaussianSource(fcen, fwidth=df), component=mp.Ex, center=mp.Vector3(0,0,source_z), size=mp.Vector3(s_cell,s_cell,0), amplitude=np.sin(alpha))
    ]
    
    sim = mp.Simulation(
        cell_size=mp.Vector3(s_cell, s_cell, cell_z),
        boundary_layers=[mp.PML(pml_thick, direction=mp.Z)],
        geometry=build_geometry(),
        sources=sources,
        resolution=resolution,
        k_point=mp.Vector3(0,0,0),
        Courant=0.2, eps_averaging=False
    )
    
    # Mierzymy tylko odbicie (refl) dla szybkości - absorpcja jest z nim skorelowana w tym układzie,
    # ale dla porządku policzmy pełną absorpcję jak wcześniej.
    refl = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(0,0,flux_z), size=mp.Vector3(s_cell,s_cell,0)))
    tran = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(0,0,-flux_z), size=mp.Vector3(s_cell,s_cell,0)))
    
    sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ey, mp.Vector3(0,0,0), 1e-3))
    
    return mp.get_flux_freqs(refl), np.array(mp.get_fluxes(refl)) - np.array(mp.get_fluxes(tran))

# ==========================================
# PĘTLA PO KĄTACH
# ==========================================

# baza (0 stopni)
freqs, abs_0 = run_simulation(0.0)

# Lista kątów do sprawdzenia (w stopniach)
test_angles = [1.0, 0.1, 0.01]
peak_signals = []

results_store = {} # zapisane całe widma

print("\n--- Zmiana katów ---")
for angle in test_angles:
    print(f"Symuluję dla kąta: {angle} stopni...")
    _, abs_sample = run_simulation(angle)
    
    # Sygnał to różnica względem bazy (0 stopni)
    sensitivity_curve = abs_sample - abs_0
    
    results_store[angle] = sensitivity_curve
    
    # Szukamy maksymalnej amplitudy sygnału (peak-to-peak)
    max_sig = np.max(np.abs(sensitivity_curve))
    peak_signals.append(max_sig)
    print(f"Maksymalny sygnał: {max_sig:.2e}")

# ==========================================
# RYSOWANIE WYNIKÓW
# ==========================================
if mp.am_master():
    plt.figure(figsize=(12, 5))
    
    # Wykres 1: Widma dla różnych kątów 
    plt.subplot(1, 2, 1)
    for angle in test_angles:
        plt.plot(freqs, results_store[angle], label=f'{angle}°')
        
    plt.title("Sygnał czujnika dla małych kątów")
    plt.xlabel("Częstotliwość (a/λ)")
    plt.ylabel("Zmiana Absorpcji")
    plt.grid(True)
    plt.legend()
    
    # Wykres 2: Liniowość (Skalowanie)
    plt.subplot(1, 2, 2)
    plt.plot(test_angles, peak_signals, 'bo-', linewidth=2)
    plt.xscale('log')
    plt.yscale('log')
    plt.title("Charakterystyka Przejściowa (Liniowość)")
    plt.xlabel("Kąt skręcenia polaryzacji (stopnie)")
    plt.ylabel("Maksymalny sygnał (j.u.)")
    plt.grid(True, which="both", ls="-")
    
    plt.tight_layout()
    plt.savefig("sensitivity_sweep_small_angles_asymm_fac_2p0_cellz_3_sourcez_0p9_scell_4.png")
    print("\nZapisano wyniki")