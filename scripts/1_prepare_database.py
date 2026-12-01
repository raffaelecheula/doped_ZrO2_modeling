# -------------------------------------------------------------------------------------
# IMPORTS
# -------------------------------------------------------------------------------------

import os
import yaml
import numpy as np
from collections import Counter
from ase import Atoms
from ase.db.core import Database
from ase.db import connect
from ase.gui.gui import GUI

from ase_ml_models.databases import (
    get_atoms_from_db,
    get_atoms_list_from_db,
    write_atoms_list_to_db,
    filter_atoms_list,
)
from ase_ml_models.utilities import get_connectivity_from_edges_list
from ase_ml_models.features import get_features_const, write_features

# -------------------------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------------------------

def main():

    # Source database.
    db_source = connect(name="databases/reference/ZrO2_source_DFT.db")
    # List of surfaces.
    surface_list = yaml.safe_load(open("yaml/surfaces.yaml", "r"))
    # Species dictionary.
    species_names = yaml.safe_load(open("yaml/species_names.yaml", "r"))
    species_dict = {**species_names["adsorbates"], **species_names["reactions"]}
    # Constant features.
    features_const_names = ["Eaff", "Eneg", "Ipot"]
    # PDOS features.
    pdos_features_dict = yaml.safe_load(open("yaml/pdos_features.yaml", "r"))
    # HOMO-LUMO features.
    homolumo_features_dict = yaml.safe_load(open("yaml/homo_lumo.yaml", "r"))
    # Bader charges.
    bader_charges_dict = yaml.safe_load(open("yaml/bader_charges.yaml", "r"))
    # SOAP features.
    soap_dict = yaml.safe_load(open("yaml/soap_features.yaml", "r"))
    # Connectivity.
    connectivity_dict = yaml.safe_load(open("yaml/connectivity.yaml", "r"))

    # Read adsorbate atoms from source database.
    db_kwargs = {"kind": "adsorbates", "relaxed": True}
    atoms_ads_list = get_atoms_list_from_db(db_ase=db_source, **db_kwargs)
    # Read reaction transition states atoms from source database.
    db_kwargs = {"kind": "reactions", "relaxed": True, "image": "TS"}
    atoms_ts_list = get_atoms_list_from_db(db_ase=db_source, **db_kwargs)
    # Filter lists of atoms keeping desired surfaces and species.
    keys_dict = {"surface": surface_list, "species": species_dict}
    atoms_ads_list = filter_atoms_list(atoms_list=atoms_ads_list, keys_dict=keys_dict)
    atoms_ts_list = filter_atoms_list(atoms_list=atoms_ts_list, keys_dict=keys_dict)
    # Prepare dictionary of atoms lists.
    atoms_dict = {"adsorbates": atoms_ads_list, "reactions": atoms_ts_list}

    # Prepare output database with features.
    for species_type in ["adsorbates", "reactions"]:
        # Output database.
        db_out_name = f"databases/reference/ZrO2_{species_type}_DFT.db"
        db_out = connect(name=db_out_name, append=False)
        # Prepare output database.
        prepare_database_with_features(
            atoms_list=atoms_dict[species_type],
            species_type=species_type,
            db_source=db_source,
            db_out=db_out,
            species_dict=species_dict,
            features_const_names=features_const_names,
            pdos_features_dict=pdos_features_dict,
            homolumo_features_dict=homolumo_features_dict,
            bader_charges_dict=bader_charges_dict,
            soap_dict=soap_dict,
            connectivity_dict=connectivity_dict,
        )

# -------------------------------------------------------------------------------------
# PREPARE DATABASE WITH FEATURES
# -------------------------------------------------------------------------------------

def prepare_database_with_features(
    atoms_list: list,
    species_type: str,
    db_source: Database,
    db_out: Database,
    species_dict: dict,
    features_const_names: list,
    pdos_features_dict: dict,
    homolumo_features_dict: dict,
    bader_charges_dict: dict,
    soap_dict: dict,
    connectivity_dict: dict,
    show_atoms: bool = False,
    filename_out: str = None,
    verbose: bool = True,
):

    # SOAP features.
    n_max, l_max = 3, 2

    # Gas corrections.
    energy_correction_dict = yaml.safe_load(open("yaml/gas_corrections.yaml", "r"))
    # Get reference energy of atomic species.
    gas_species_ref = ["H2", "H2O", "CO2"]
    energy_ref_funs = {
        "H" : lambda energy: energy["H2"] / 2,
        "O" : lambda energy: energy["H2O"] - 2 * energy["H"],
        "C" : lambda energy: energy["CO2"] - 2 * energy["O"],
    }
    energy_ref_dict = {}
    for species in gas_species_ref:
        gas_kwargs = {"kind": "molecules", "species": species, "relaxed": True}
        atoms = get_atoms_from_db(db_ase=db_source, **gas_kwargs)
        energy_corr = energy_correction_dict.get(species, 0.0)
        energy_ref_dict[species] = atoms.get_potential_energy() + energy_corr
    for name in energy_ref_funs:
        energy_ref_dict[name] = energy_ref_funs[name](energy=energy_ref_dict)

    # Show atoms.
    if show_atoms:
        gui = GUI(atoms_list)
        gui.run()

    # Calculate number features.
    n_const = len(features_const_names)
    n_soap = int(n_max * (n_max + 1) / 2 * (l_max + 1))
    # Features names.
    features_names = [f"const_{feat}" for feat in features_const_names]
    features_names += [f"soap_{ii + 1:02d}" for ii in range(n_soap)]
    if bader_charges_dict is not None:
        features_names += ["bader_chg"]
    if pdos_features_dict is not None:
        pdos_features_dict = pdos_features_dict.copy()
        features_names += pdos_features_dict.pop("features_names")
    if homolumo_features_dict is not None:
        homolumo_features_dict = homolumo_features_dict.copy()
        features_names += homolumo_features_dict.pop("features_names")
    if species_type == "reactions":
        features_names += ["energy_first", "energy_last", "energy_react"]
    # Read atoms and get features.
    atoms_new_list = []
    for atoms in atoms_list:
        # Get surface and species from the database info.
        surface = atoms.info["surface"]
        species = atoms.info["species"]
        # Get new name of the species.
        species_new = species_dict[species]
        # Get clean surface atoms.
        clean_kwargs = {"species": "00_clean", "surface": surface, "relaxed": True}
        atoms_clean = get_atoms_from_db(db_ase=db_source, **clean_kwargs)
        n_clean = len(atoms_clean)
        # Get indices of adsorbate atoms.
        indices_ads = list(range(n_clean, len(atoms)))
        atoms.info["indices_ads"] = indices_ads
        # Calculate adsorbate composition.
        atoms_ads = atoms[indices_ads]
        composition = dict(Counter(atoms_ads.get_chemical_symbols()))
        # Get connectivity.
        atoms.info["connectivity"] = get_connectivity_from_edges_list(
            atoms=atoms,
            edges_list=connectivity_dict[surface][species],
        )
        # Calculate formation energy.
        if "energy" in atoms.calc.results:
            energy = atoms.get_potential_energy()
            e_ref = atoms_clean.get_potential_energy()
            e_ref += sum(composition[ee] * energy_ref_dict[ee] for ee in composition)
            e_form = energy - e_ref
        else:
            e_ref = None
            e_form = None
        atoms.info["E_form"] = e_form
        # Get energies of initial and final states.
        if species_type == "reactions":
            get_energies_reaction(atoms=atoms, db_ase=db_source, e_ref=e_ref)
        # Get constants features.
        const_kwargs = {"features_names": features_const_names}
        features_const = get_features_const(atoms=atoms, **const_kwargs)
        # Get SOAP features.
        features_soap = np.zeros((len(atoms), n_soap))
        features_soap[:n_clean] = soap_dict[surface]
        features_soap[n_clean:] = soap_dict[species]
        # Assemble features matrix.
        features = np.hstack([features_const, features_soap])
        # Get Bader charges.
        if bader_charges_dict is not None:
            bader_charges = np.array(bader_charges_dict[surface]) - 1.3
            bader_charges[bader_charges < 0] = 0.0
            features_bader = np.zeros(len(atoms))
            features_bader[:n_clean] = bader_charges
            features_bader = features_bader.reshape(-1, 1)
            features = np.hstack([features, features_bader])
        # PDOS features.
        if pdos_features_dict is not None:
            pdos_features_clean = np.array(pdos_features_dict[surface])
            pdos_features = np.zeros((len(atoms), pdos_features_clean.shape[1]))
            pdos_features[:n_clean] = pdos_features_clean
            features = np.hstack([features, pdos_features])
        # HOMO-LUMO features.
        if homolumo_features_dict is not None:
            homolumo_features_species = np.array(homolumo_features_dict[species])
            homolumo_features = np.zeros((len(atoms), 2))
            homolumo_features[n_clean:] = homolumo_features_species
            features = np.hstack([features, homolumo_features])
        # Add energies of initial and final states.
        if species_type == "reactions":
            e_first = np.array([atoms.info["E_first"]] * len(atoms)).reshape(-1, 1)
            e_last = np.array([atoms.info["E_last"]] * len(atoms)).reshape(-1, 1)
            delta_e = np.array([atoms.info["ΔE_react"]] * len(atoms)).reshape(-1, 1)
            features = np.hstack([features, e_first, e_last, delta_e])
        # Store features in info.
        atoms.info["features"] = features
        atoms.info["features_names"] = features_names
        # Global features.
        atoms.info["features_ave"] = np.nanmean(features, axis=0)
        atoms.info["features_ave_names"] = features_names
        # Get name of the structure.
        name = "_".join([surface, species_new]).replace(" ", "_")
        atoms.info["name"] = name
        atoms.info["species"] = species_new
        # Print name and formation energy of the structure.
        if verbose is True:
            if e_form is not None:
                print(f"{name:<100} E_form = {e_form:+7.3f} [eV]")
            else:
                print(f"{name:<100} E_form = {e_form}")
        # Append atoms to the list.
        atoms_new_list.append(atoms)
    
    # Write atoms to database.
    if db_out is not None:
        write_atoms_list_to_db(
            atoms_list=atoms_new_list,
            db_ase=db_out,
            keys_store=["name", "surface", "species"],
            keys_match=None,
        )
    # Write features to file.
    if filename_out is not None:
        write_features(atoms_list=atoms_new_list, filename=filename_out)

    # Return new list of atoms.
    return atoms_new_list

# -------------------------------------------------------------------------------------
# GET ENERGIES REACTION
# -------------------------------------------------------------------------------------

def get_energies_reaction(
    atoms: Atoms,
    db_ase: Database,
    e_ref: float,
):
    """
    Get energy of initial and final images.
    """
    if e_ref is None:
        for key in ("E_first", "E_last", "E_act", "ΔE_react"):
            atoms.info[key] = 0.0
        return
    # Get initial and final state atoms.
    db_kwargs = {key: atoms.info[key] for key in ["surface", "species"]}
    db_kwargs["relaxed"] = True
    atoms_IS = get_atoms_from_db(db_ase=db_ase, image="IS", **db_kwargs, none_ok=True)
    atoms_FS = get_atoms_from_db(db_ase=db_ase, image="FS", **db_kwargs, none_ok=True)
    if atoms_IS is None or atoms_FS is None:
        raise ValueError(f"Missing IS or FS for {db_kwargs}")
    # Calculate energies.
    atoms.info["E_first"] = atoms_IS.get_potential_energy() - e_ref
    atoms.info["E_last"] = atoms_FS.get_potential_energy() - e_ref
    atoms.info["E_act"] = atoms.info["E_form"] - atoms.info["E_first"]
    atoms.info["ΔE_react"] = atoms.info["E_last"] - atoms.info["E_first"]

# -------------------------------------------------------------------------------------
# IF NAME MAIN
# -------------------------------------------------------------------------------------

if __name__ == "__main__":
    import timeit
    start = timeit.default_timer()
    main()
    print(f"Execution time: {timeit.default_timer() - start:.2f} [s]")

# -------------------------------------------------------------------------------------
# END
# -------------------------------------------------------------------------------------