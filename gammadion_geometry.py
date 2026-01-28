import meep as mp
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# KONFIGURACJA
# ==========================================
resolution = 60 
s_cell = 4.0       
cell_z = 3.0   
pml_thick = 0.5   


L = 1.4  
W = 0.3 
h_gold = 0.1 
asymmetry_factor = 2.0 
gap = 0.1

# Materiały
Si = mp.Medium(index=3.4)
Au = mp.Medium(index=10.0) # Wysoki indeks do wizualizacji (czarny kolor)

# ==========================================
# DEFINICJA GEOMETRII
# ==========================================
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
# WIZUALIZACJA
# ==========================================


sim = mp.Simulation(
    cell_size=mp.Vector3(s_cell, s_cell, cell_z),
    boundary_layers=[mp.PML(pml_thick, direction=mp.Z)],
    geometry=build_geometry(),
    resolution=resolution
)

if mp.am_master():
    plt.figure(figsize=(12, 6))

    # WIDOK Z GÓRY (XY)
    plt.subplot(1, 2, 1)
    plt.title(f"Widok z góry (XY)\nSlice Z={h_gold/2:.2f}")
    # Tniemy przez środek złota
    sim.plot2D(output_plane=mp.Volume(center=mp.Vector3(0, 0, h_gold/2), 
                                      size=mp.Vector3(s_cell, s_cell, 0)))
    plt.xlabel("X (um)")
    plt.ylabel("Y (um)")

    # WIDOK Z BOKU (XZ)
    plt.subplot(1, 2, 2)
    plt.title(f"Widok z boku (XZ) + PML\nSlice Y=0")
    sim.plot2D(output_plane=mp.Volume(center=mp.Vector3(0, 0, 0), 
                                      size=mp.Vector3(s_cell, 0, cell_z)))
    plt.xlabel("X (um)")
    plt.ylabel("Z (um)")

    plt.tight_layout()
    plt.savefig("geometria_plot2D_z_PML_asymm_fac_2p0.png", dpi=150)
    print("Zapisano plik: geometria_plot2D_z_PML.png")
    plt.show()