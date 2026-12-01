# -------------------------------------------------------------------------------------
# IMPORTS
# -------------------------------------------------------------------------------------

import os
import yaml
import numpy as np
from importlib import import_module
from ase.db import connect
from ase.calculators.singlepoint import SinglePointCalculator

from ase_ml_models.databases import (
    get_atoms_from_db,
    get_atoms_list_from_db,
    write_atoms_list_to_db,
    filter_atoms_list,
)
from ase_ml_models.utilities import get_connectivity_from_edges_list
from ase_ml_models.features import get_features_soap
from ase_ml_models.workflow import train_model_and_predict, update_ts_atoms
from ase_ml_models.graph import graph_preprocess

# -------------------------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------------------------

def main():

    # Import modules from other files.
    prepare_database = import_module("1_prepare_database")
    crossvalidation = import_module("3_crossvalidation")
    microkinetics_integration = import_module("4_microkinetics_integration")

    # ---------------------------------------------------------------------------------
    # LOAD REFERENCE DFT STRUCTURES AND INPUT FEATURES
    # ---------------------------------------------------------------------------------

    # Retrieve DFT-relaxed adsorbate and transition state structures for the reference
    # surfaces. Load the precomputed atomic features and graph connectivities required
    # to construct the input representations for the WWL-GPR models.
    # These structures constitute the initial labeled dataset for model training.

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
    pdos_features_dict = None
    # HOMO-LUMO features.
    homolumo_features_dict = yaml.safe_load(open("yaml/homo_lumo.yaml", "r"))
    # Bader charges.
    bader_charges_dict = None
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

    # ---------------------------------------------------------------------------------
    # PREPARE STRUCTURES AND REFERENCE DATA FOR THE NEW SURFACE
    # ---------------------------------------------------------------------------------

    # Prepare the input data required to predict the formation energies of adsorbates
    # and transition states on a new doped surface.
    # DFT calculations are required only for the clean surface and a limited set of
    # reference adsorbates. The remaining structures are generated from the binding
    # configurations available for a template surface by substituting the dopant atom.
    # Graph connectivities are assumed to remain unchanged upon dopant substitution,
    # avoiding the need for DFT relaxation of the individual structures.

    # Define the target surface and the template surface used to generate
    # the unrelaxed adsorbate and transition state configurations.
    dopant_new = "Mg"
    surface_new = "ZrO2(101)+Mg2+"
    dopant_template = "Zn"
    surface_template = "ZrO2(101)+Zn2+"

    # Select reference adsorbates with known DFT formation energies
    # to include in the training dataset for the new surface.
    species_ref = ["01_2H", "03_HCOO+H"]

    # Get the structure of the clean new surface.
    clean_kwargs = {"species": "00_clean", "surface": surface_new, "relaxed": True}
    atoms_clean = get_atoms_from_db(db_ase=db_source, **clean_kwargs)
    # Get SOAP features of the clean new surface.
    soap_kwargs = {"n_max": 3, "l_max": 2}
    soap_dict[surface_new] = get_features_soap(atoms=atoms_clean, **soap_kwargs)

    # Reuse the graph connectivities of the template surface, assuming
    # that the bonding environments are preserved upon dopant substitution.
    connectivity_dict[surface_new] = connectivity_dict[surface_template]

    # Get reference species structures on the new surface from database.
    for species in species_ref:
        clean_kwargs = {"species": species, "surface": surface_new, "relaxed": True}
        atoms = get_atoms_from_db(db_ase=db_source, **clean_kwargs)
        atoms_dict["adsorbates"].append(atoms)

    # Generate unlabeled structures by substituting the dopant atom in the
    # template structures, without performing additional DFT relaxations.
    for species_type in ["adsorbates", "reactions"]:
        for atoms in [
            atoms for atoms in atoms_dict[species_type] 
            if atoms.info["surface"] == surface_template
            if atoms.info["species"] not in species_ref
        ]:
            # Copy atoms and substitute dopant with the new one.
            atoms_new = atoms.copy()
            atoms_new.symbols = [
                dopant_new if symbol == dopant_template else symbol
                for symbol in atoms_new.symbols
            ]
            # Discard the DFT calculation results inherited from the template
            # structures and assign the new surface identifier.
            atoms_new.calc = SinglePointCalculator(atoms=atoms_new)
            atoms_new.info["surface"] = surface_new
            # Append atoms to the list.
            atoms_dict[species_type].append(atoms_new)

    # ---------------------------------------------------------------------------------
    # BUILD DATABASES OF ADSORBATES AND TRANSITION STATES WITH INPUT FEATURES
    # ---------------------------------------------------------------------------------

    # Construct separate databases for adsorbates and transition states, containing
    # the atomic features and graph connectivities required by the WWL-GPR models.
    # Each database contains both labeled structures with DFT formation energies
    # and unlabeled structures of the new surface for which energies are to be 
    # predicted.
    
    # Dictionary of databases.
    db_names_dft_dict = {
        "adsorbates": "databases/extrapolation/ZrO2_adsorbates_DFT.db",
        "reactions": "databases/extrapolation/ZrO2_reactions_DFT.db",
    }

    # Prepare database with features.
    os.makedirs("databases/extrapolation", exist_ok=True)
    for species_type in ["adsorbates", "reactions"]:
        # Output database.
        db_out = connect(name=db_names_dft_dict[species_type], append=False)
        # Prepare output database.
        prepare_database.prepare_database_with_features(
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
            verbose=False,
        )

    # ---------------------------------------------------------------------------------
    # TRAIN WWL-GPR MODELS AND PREDICT ENERGIES ON THE NEW SURFACE
    # ---------------------------------------------------------------------------------

    # Train separate WWL-GPR models for adsorbates and transition states using the
    # labeled structures, including the reference adsorbates on the new surface.
    # Adsorbate formation energies are predicted first and subsequently used to
    # calculate the initial state, final state, and reaction energies required as
    # additional input features for transition state energy prediction.
    # Store both DFT and WWL-GPR formation energies in the output databases.

    # Dictionary of databases.
    db_names_pred_dict = {
        "adsorbates": "databases/extrapolation/ZrO2_adsorbates_Graph.db",
        "reactions": "databases/extrapolation/ZrO2_reactions_Graph_from_Graph.db",
    }
    # Reactants and products species to calculate initial and final state energies.
    reactants_products_dict = yaml.safe_load(open("yaml/reactants_products.yaml", "r"))

    # Predict adsorbate and transition state energies on the new surface.
    for species_type in ["adsorbates", "reactions"]:
        # Get list of atoms from database containing input features.
        db_inp = connect(db_names_dft_dict[species_type])
        atoms_list = get_atoms_list_from_db(db_ase=db_inp)
        # Preprocess graph representations by assigning node and edge weights,
        # incorporating neighboring atomic features, and handling missing values.
        graph_preprocess(
            atoms_list=atoms_list,
            node_weight_dict={"A0": 1.00, "S1": 0.90, "S2": 0.10},
            edge_weight_dict={"AA": 1.00, "AS": 1.00, "SS": 1.00},
            stack_features=False,
            weight_neigh=0.10,
            n_iter=1,
            nan=-1,
        )
        # Update the energetic features of the transition states using the
        # DFT or WWL-GPR formation energies of the reactants and products.
        if species_type == "reactions":
            db_ads = connect(db_names_pred_dict["adsorbates"])
            update_ts_atoms(
                atoms_list=atoms_list,
                db_ads=db_ads,
                e_form_dict={"H2": +0.00, "CH2O": -0.40},
                reactants_products_dict=reactants_products_dict,
                features_key_dict={
                    "E_first": "energy_first",
                    "E_last": "energy_last",
                    "ΔE_react": "energy_react",
                },
            )
        # Split the dataset into labeled structures for model training and
        # unlabeled structures for energy prediction.
        atoms_train = [
            atoms for atoms in atoms_list if atoms.info["E_form"] is not None
        ]
        atoms_pred = [
            atoms for atoms in atoms_list if atoms.info["E_form"] is None
        ]
        # Get model parameters.
        model_params = crossvalidation.get_model_parameters(model_name="Graph")
        # Train the WWL-GPR model on the labeled dataset and predict
        # the formation energies of the unlabeled structures.
        results = train_model_and_predict(
            model_name="Graph",
            atoms_train=atoms_train,
            atoms_test=atoms_pred,
            model_params=model_params,
        )
        # Assign the predicted formation energies to the unlabeled structures.
        for ii, atoms in enumerate(atoms_pred):
            atoms.info["E_form"] = results["y_pred"][ii]
        # Store the complete dataset, retaining the DFT formation energies
        # where available and the WWL-GPR predictions otherwise.
        db_out = connect(db_names_pred_dict[species_type], append=False)
        write_atoms_list_to_db(
            atoms_list=atoms_train + atoms_pred,
            db_ase=db_out,
            keys_store=["name", "surface", "species"],
            keys_match=None,
        )

    # ---------------------------------------------------------------------------------
    # PERFORM MICROKINETIC SIMULATIONS AND EVALUATE CATALYTIC ACTIVITY
    # ---------------------------------------------------------------------------------

    # Construct and integrate the microkinetic model for the new doped surface
    # using the formation energies of adsorbates and transition states obtained
    # from DFT calculations and WWL-GPR predictions.
    # Evaluate the catalytic performance under the specified reaction conditions.

    # Reaction parameters.
    temperature_C = 300 # [°C]
    pressure_MPa = 2 # [MPa]
    yaml_file = "yaml/mechanism.yaml"

    # Run microkinetics integration.
    microkinetics_integration.kinetics_integration(
        db_ads_name=db_names_pred_dict["adsorbates"],
        db_ts_name=db_names_pred_dict["reactions"],
        yaml_file=yaml_file,
        surface=surface_new,
        temperature_C=temperature_C,
        pressure_MPa=pressure_MPa,
    )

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