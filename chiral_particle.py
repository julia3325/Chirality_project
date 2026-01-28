import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys # Potrzebne do zatrzymania skryptu po wizualizacji
from meep.materials import Au


# True - wyświetlenie geometrii
# False - uruchamia całą symulację
VISUALIZE_ONLY = False

# Tryb polaryzacji kołowej:
#  1 = LCP (Left Circularly Polarized)
# -1 = RCP (Right Circularly Polarized)
pol_sigma = 1

resolution = 30
s_box = 4.0 # wielkosc komórki obliczeniowej

fcen = 1.0
df = 0.5 # szeorkosc pasma
nfreq = 50 # liczba pktow czestotliwosci

# ------- GEOMETRIA ------

# Geometria skręconego dimeru

block_len = 1.0
block_w = 0.3
block_h = 0.2

# Kąt skręcenia
angle = np.radians(45)

geometry_chiral = [
    # blok dolny
    mp.Block(center=mp.Vector3(0, 0, -block_h/2 - 0.02), # mała przerwa 0.02 dla wizualizacji
             size=mp.Vector3(block_len, block_w, block_h),
             material=Au),

    # blok górny (skręcony)
    mp.Block(center=mp.Vector3(0, 0, block_h/2 + 0.02),
             size=mp.Vector3(block_len, block_w, block_h),
             e1=mp.Vector3(np.cos(angle), np.sin(angle), 0),
             e2=mp.Vector3(-np.sin(angle), np.cos(angle), 0),
             material=Au)
]

cell = mp.Vector3(s_box, s_box, s_box)
pml_layers = [mp.PML(0.5)]

# symulacja tylko do narysowania geometrii
sim_viz = mp.Simulation(
    cell_size=cell,
    boundary_layers=pml_layers,
    geometry=geometry_chiral,
    resolution=resolution
)

# ------ WIZUALIZACJA -----

if VISUALIZE_ONLY:
    print("--- Wizualizacja geometrii ---")
 
    if mp.am_master(): # Rysuje tylko główny proces (ważne przy MPI)
        plt.figure(figsize=(12, 5))

        # widok z góry (rzut na płaszczyznę XY)
        # przekrój przez z=0.02, bo w z=0 jest przerwa między klockami
        plt.subplot(1, 2, 1)
        plt.title("Widok z góry (Przekrój XY w z=0.02)")
        z_cut = block_h/2 + 0.02
        sim_viz.plot2D(output_plane=mp.Volume(center=mp.Vector3(0,0,z_cut), size=mp.Vector3(s_box, s_box, 0)))

        # widok z boku (rzut na płaszczyznę XZ)
        # przekrój wzdłuż osi Y (y=0)
        plt.subplot(1, 2, 2)
        plt.title("Widok z boku (Przekrój XZ w y=0)")
        sim_viz.plot2D(output_plane=mp.Volume(center=mp.Vector3(), size=mp.Vector3(s_box, 0, s_box)))

        plt.tight_layout()
        plt.savefig("geometria.png", dpi = 150)
        plt.close()
    
    # zatrzymanie skryptu, bo do wizualizacji więcej nie trzeba
    sys.exit()

# ------- SYMULACJA -------

def run_simulation(sigma_val):

    print("\n--- Symulacja FDTD dla sigma = {sigma_val}---")

    # -------- SOURCE --------

    sources = [
        mp.Source(
            mp.GaussianSource(fcen, fwidth=df),
            component=mp.Ey,
            center=mp.Vector3(-0.5 * s_box + 0.8, 0, 0),
            size=mp.Vector3(0, s_box, s_box)
        ),
        mp.Source(
            mp.GaussianSource(fcen, fwidth=df),
            component=mp.Ez,
            center=mp.Vector3(-0.5 * s_box + 0.8, 0, 0),
            size=mp.Vector3(0, s_box, s_box),
            amplitude=1j * sigma_val
        )
    ]

    sim = mp.Simulation(
        cell_size=cell,
        boundary_layers=pml_layers,
        geometry=[], # wpierw kalibracja
        sources=sources,
        resolution=resolution,
        Courant=0.2,            # Zmniejsza krok czasowy (stabilność)
        eps_averaging=False     # Wyłącza wygładzanie pikseli na brzegach metalu
    )

    # monitorowanie dookoła cząstki (mierzy energię wchodzącą i wychodzącą)
    box_size = 2.0
    flux_regions = [
        mp.FluxRegion(center=mp.Vector3(-box_size/2, 0, 0), size=mp.Vector3(0, box_size, box_size)), # Left
        mp.FluxRegion(center=mp.Vector3(box_size/2, 0, 0), size=mp.Vector3(0, box_size, box_size)),  # Right
        mp.FluxRegion(center=mp.Vector3(0, -box_size/2, 0), size=mp.Vector3(box_size, 0, box_size)), # Bottom
        mp.FluxRegion(center=mp.Vector3(0, box_size/2, 0), size=mp.Vector3(box_size, 0, box_size)),  # Top
        mp.FluxRegion(center=mp.Vector3(0, 0, -box_size/2), size=mp.Vector3(box_size, box_size, 0)), # Back
        mp.FluxRegion(center=mp.Vector3(0, 0, box_size/2), size=mp.Vector3(box_size, box_size, 0))   # Front
    ]

    flux_monitors = [sim.add_flux(fcen, df, nfreq, fr) for fr in flux_regions]

    # ------- SYMULACJA KALIBRACYJNA -------

    print("--- symulacja kalibracyjna bez czastki chiralnej ---")

    sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ey, mp.Vector3(), 1e-3))

    # zapis strumienia energii fali padającej
    initial_fluxes = [sim.get_flux_data(fm) for fm in flux_monitors]

    # ------ SYMULACJA GŁÓWNA ---------

    sim.reset_meep()
    sim.geometry = geometry_chiral # dodatnie geometrii cząstki chiralnej

    flux_monitors = [sim.add_flux(fcen, df, nfreq, fr) for fr in flux_regions]

    # odejmowanie strumieni z symulacji kalibracyjnej
    for fm, init_flux in zip(flux_monitors, initial_fluxes):
        sim.load_minus_flux_data(fm, init_flux)

    print(f"--- Symulacja główna (Polaryzacja sigma={pol_sigma}) ---")

    sim.run(until_after_sources=mp.stop_when_fields_decayed(50, mp.Ey, mp.Vector3(), 1e-3))

    # ------ WYNIKI EKSTYNKCJI -------

    # sumowanie strumienii wychodząccyh ze wszystkich 6 ścian "pudełka" monitorów
    # wynik to energia rozproszona/zaabsorbowana bez tła (bo zostało odjęte)
    total_flux = np.zeros(nfreq)
    for fm in flux_monitors:
        total_flux += np.array(mp.get_fluxes(fm))

    # Ponieważ konwencja znaków we fluxach bywa różna (wchodzi/wychodzi),
    # W Meep całkowity strumień w tym setupie to (-Absorpcja - Rozpraszanie)
    # Ale najbezpieczniej patrzeć na magnitudę.
    extinction = -1 * total_flux # Extinction = Absorption + Scattering

    freqs = mp.get_flux_freqs(flux_monitors[0])


    if mp.am_master():
        print("Częstotliwość | Ekstynkcja (Arbitrary Units)")
        for f, ext in zip(freqs, extinction):
            print(f"{f:.4f}       | {ext:.4e}")

        plt.figure()
        plt.plot(freqs, extinction, 'o-', label=f'Polaryzacja {pol_sigma}')
        plt.xlabel("Częstotliwość (a/λ)")
        plt.ylabel("Przekrój czynny na ekstynkcję")
        plt.title(f"Reakcja na światło chiralne (Sigma={pol_sigma})")
        plt.grid(True)
        plt.legend()
        plt.savefig("Ekstynkcja_dla_{sigma_val},png", dpi = 150)
        plt.close()


    return np.abs(total_flux), mp.get_flux_freqs(flux_monitors[0])


# ------ WYKONANIE SYMULACJI ORAZ WYNIKI DICHRONIZMU ------

ext_lcp, freqs = run_simulation(1)  # LCP
ext_rcp, _ = run_simulation(-1)      # RCP
cd_signal = ext_lcp - ext_rcp        # Dichroizm

if mp.am_master():
    plt.figure(figsize=(10, 8))

    # Wykres 1: Porównanie widm
    plt.subplot(2, 1, 1)
    plt.plot(freqs, ext_lcp, 'b-', label='LCP (Sigma=1)')
    plt.plot(freqs, ext_rcp, 'r--', label='RCP (Sigma=-1)')
    plt.ylabel("Ekstynkcja (j.u.)")
    plt.title("Widmo ekstynkcji dla obu polaryzacji")
    plt.legend()
    plt.grid(True)

    # Wykres 2: Sygnał CD
    plt.subplot(2, 1, 2)
    plt.plot(freqs, cd_signal, 'g-', linewidth=2)
    plt.fill_between(freqs, cd_signal, color='green', alpha=0.1)
    plt.xlabel("Częstotliwość (a/λ)")
    plt.ylabel("CD (LCP - RCP)")
    plt.title("Dichroizm Kołowy (Sygnał Chiralny)")
    plt.grid(True)
    plt.axhline(0, color='black', linewidth=0.5)

    plt.tight_layout()
    
    # ZAPIS DO PLIKU
    plt.savefig("Dichronizm_i_widma.png", dpi=150)
    plt.close()
    print("Zapisano pomyślnie.")