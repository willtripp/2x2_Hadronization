"""
Created on December 7th, 2026 by W.M. Tripp

The goal for script is to examine hadronic energy distributions in truth and reco space to determine the impact on a
possible z measurement along with the biases that we may introduce with having such a small detector

Particles we care about

Pions    - these are what hadronization is all about

Protons  - gotta get these right too

Kaons    - Less important but not having to sacrifice these would be great for efficiency

pi zeros - I bet someone is working on pizero reconstruction

Game Plan:
I don't want to consider hadrons that start outside the detector, so I'll try and use interactions that are truly fiducial
we would never consider other hadrons anyway

I'll start with a distribution of all hadrons, colored by pid

"""

import pandas as pd
import numpy as np

from SPINE_Reader import load_driver
from plot_data_mc import plot_mc_only


driver = load_driver("/Users/williamtripp/Desktop/DUNE/simulation/MiniRun6.5/SPINE/MiniRun6.5_1E19_RHC.spine.*.MLRECO_SPINE.hdf5")

entry_list  = []
int_id_list = []
energy_list = []
ke_list     = []
pid_list    = []

particle_type = []
is_contained_list = []

for entry in range(len(driver)):
    mc = driver.process(entry)
    truth_interactions = mc["truth_interactions"]
    for int in truth_interactions:
        #only count fiducial interactions
        if int.is_fiducial == False:
            continue

        particles = int.particles
        for p in particles:
            #cuts! only want charged hadrons (or tracklike unknowns)
            if (p.pid == 0) or (p.pid == 1) or (p.pid == 2):
                continue
            # I don't think I actually need a cut on shape because there won't be any unknown showers
            # if (p.pid == 6) and (p.shape != )
            entry_list.append(entry)
            int_id_list.append(int.id)
            energy_list.append(p.energy_init)
            ke_list.append(p.ke)
            pid_list.append(p.pid)
            is_contained_list.append(p.is_contained)

            if p.pid == 0:
                particle_type.append("Photon")
            if p.pid == 1:
                particle_type.append("Electron")
            if p.pid == 2:
                particle_type.append("Muon")
            if p.pid == 3:
                particle_type.append("Charged Pion")
            if p.pid == 4:
                particle_type.append("Proton")
            if p.pid == 5:
                particle_type.append("Charged Kaon")
            if p.pid == -1:
                particle_type.append("Unknown")

df = pd.DataFrame({
    "entry": entry_list,
    "int_id": int_id_list,
    "energy": energy_list,
    "ke": ke_list,
    "pid": pid_list,
    "is_contained": is_contained_list,
    "particle_type": particle_type,
})

df.to_csv("csv_files/true_hadronic_energy_spectrum.csv ", index=False)

plot_mc_only(
    df,
    column="energy",
    bins=np.linspace(0, 4000, 30),
    xlabel="True Hadronic Energy [MeV]",
    title="Charged Hadron Energy Spectrum",
    category_col="particle_type",
    outfile="plots/true_hadronic_energy_spectrum.pdf",
)

plot_mc_only(
    df,
    column="ke",
    bins=np.linspace(0, 3000, 25),
    xlabel="True Hadronic Kinetic Energy [MeV]",
    title="Charged Hadron Kinetic Energy Spectrum",
    category_col="particle_type",
    outfile="plots/true_hadronic_kinetic_energy_spectrum.pdf",

)