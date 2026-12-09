from DDSim.DD4hepSimulation import DD4hepSimulation
SIM = DD4hepSimulation()

## The compact XML file, or multiple compact files, if the last one is the closer.
import os
k4geo = os.getenv("K4GEO")
SIM.compactFile = os.path.join(k4geo, "FCCee/ALLEGRO/compact/ALLEGRO_o2_v01/ALLEGRO_o2_v01.xml")
## Lorentz boost for the crossing angle, in radian!
SIM.crossingAngleBoost = 0.015
SIM.enableDetailedShowerMode = True
## Outputfile from the simulation: .slcio, edm4hep.root and .root output files are supported
SIM.outputFile = "allegro_o2_v01_sim.root"
## Keep all STT hits
SIM.filter.mapDetFilter["STT_o1_v01"] = "edep0"
SIM.action.mapActions["STT_o1_v01"] = "Geant4TrackerAction"

SIM.ui.commandsConfigure = [
    "/cuts/setLowEdge 50 eV",                  # lowest energy for production cuts
    "/process/em/lowestElectronEnergy 1 eV",   # track electrons down to 1 eV
    "/process/em/auger true",                  # enable Auger electron emission
    "/process/em/deexcitationIgnoreCut true",  # atomic de-excitation ignores the production cut
]
SIM.physics.list = "FTFP_BERT_EMZ"
SIM.physics.rangecut = 0.05*mm
SIM.filter.tracker = "edep0"
SIM.crossingAngleBoost = 0.015      