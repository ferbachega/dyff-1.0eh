#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
#  EasyHybrid: Python interface for QC/MM and molecular simulations using pDynamo3
#  Module: DYFF-1.0-EH system preparation toolkit (no EasyHybrid/GUI dependency)
#
#  Copyright 2022-2026 Fernando Bachega
#
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation; either version 3 of the License, or
#  (at your option) any later version.
#
#  Description (2026-11-25):
#      Giving a pDynamo system its final DYFF MM model -- residue-library matching, xTB
#      for the atoms outside it (CM5 charges, Hessian bonds/angles, torsions), the
#      guanidinium-typing correction, charges, the non-bonded model -- used to be
#      duplicated inline across EasyHybrid's own GUI code (session.py::define_MMModel,
#      main_window.py::_run_dyff_library), both reading/writing Vismol-object attributes
#      as the only way to carry state between steps. prepare_system() below is that same
#      sequence, once, built entirely from functions this package already ships
#      (dyff_edits.py, residue_library.py) -- no new algorithm, no GUI, no Vismol object:
#      it operates on a plain pDynamo `system` and returns a report dict.
#
#      This is the dyff-1.0-eh-only layer: it never applies anything but this package's
#      own native (UFF-derived) non-bonded model. EasyHybrid's own
#      src/pdynamo/dyff_eh_toolkit.py wraps this one call to add the optional
#      DYFF-G2LJ-1.0 non-bonded model on top (apply_native_lj=False here, then
#      pdynamo.dyff_g2lj.apply_dyff_g2lj() there) -- deliberately a DIFFERENT file, since
#      both live under the same merged `pdynamo` namespace package and a same-named
#      module in both directories would collide.

import os


def prepare_system ( system, parameter_set = None, library = None,
                     type_overrides = None, high_spin_atoms = None, site_states = None,
                     solvent = "water", method = "gfn2", hessian = True, torsions = True,
                     scan_torsions = False, total_charge = None, multiplicity = None,
                     cm5_scale = 1.0, ligand_charges = "cm5", precomputed_rest = None,
                     apply_native_lj = True, say = None, log_dir = None ):
    """ Gives `system` (already typed/bonded: atoms, connectivity, coordinates3 -- no
        structure building here, see dyff_prep.py for raw PDB/hydrogens/protonation/metal
        sites first) a complete DYFF MM model: residue-library matching for the atoms it
        covers, xTB for the rest, the guanidinium-typing correction, charges set directly
        on system.mmState (no Vismol object involved), and the non-bonded model.

        parameter_set: dyff_edits.EH_DYFF_SET (default, None resolves to it) or any other
        dyff_parameter_set() name. type_overrides / high_spin_atoms: see dyff_model()'s
        own docstring -- typically dyff_prep.sites_from_system()'s output for metal sites.
        site_states / total_charge / multiplicity / method / solvent / scan_torsions /
        ligand_charges: see residue_library.rest_parameters()'s own docstring, same
        meaning. cm5_scale: residue_library.scale_charges(), applied to every charge
        (library + rest) by connected group. precomputed_rest: a result already shaped
        like rest_parameters()'s own return value (e.g. EasyHybrid's
        param_report.rest_result() of a saved parametrization.json) -- used instead of
        calling rest_parameters() again, for the atoms outside the library; ignored if
        there are none. apply_native_lj: this package's own small polar-H LJ type + TIP3P
        water oxygen (dyff_edits.soften_polar_hydrogens / water_lj); False leaves every
        atom on the plain native UFF LJ, for a caller that is about to apply a different
        non-bonded model instead (see this module's own docstring). say: optional
        progress callback (text) -> None, forwarded to rest_parameters(). log_dir:
        forwarded to rest_parameters() (xTB/ORCA logs).

        Returns { "n_guanidinium", "matched", "residues", "templates", "rest_atoms",
        "total_charge", "rest" (residue_library.rest_parameters()'s own return value --
        or precomputed_rest, verbatim -- or None if there were no rest atoms), "charges"
        (the final, post-cm5_scale, per-atom {index: charge} that went onto
        system.mmState -- residue_library.store_on_object()'s own shape, for a caller
        that also needs it on a Vismol object), "edits" (the merged per-term edits
        dyff_model() was built with), "n_polar_h", "n_water" }. Mutates `system` in
        place (DefineMMModel, charges, DefineNBModel if it had none). """
    from pMolecule.NBModel import NBModelCutOff
    from pdynamo import residue_library as RL
    from pdynamo.dyff_edits import ( dyff_model, apply_guanidinium_correction, EH_DYFF_SET,
                                     soften_polar_hydrogens, water_lj )

    parameter_set = parameter_set or EH_DYFF_SET
    n_guanidinium = apply_guanidinium_correction ( system )

    p = RL.plan ( system, library )
    charges = dict ( p["charges"] )
    edits = { k: dict ( v ) for k, v in p["edits"].items ( ) }
    rest = None
    if p["rest_atoms"]:
        rest = precomputed_rest if precomputed_rest is not None else RL.rest_parameters (
            system, p["rest_atoms"], solvent = solvent, method = method,
            hessian = hessian, torsions = torsions, scan_torsions = scan_torsions,
            site_states = site_states, known_charges = p["charges"], known_edits = p["edits"],
            total_charge = total_charge, multiplicity = multiplicity,
            ligand_charges = ligand_charges, log_dir = log_dir, say = say )
        charges.update ( rest["charges"] )
        for key in ( "bond_terms", "angle_terms", "dihedral_bonds" ):
            edits.setdefault ( key, { } ).update ( rest["edits"][key] )

    if abs ( cm5_scale - 1.0 ) > 1e-9:
        symbols, neighbours = RL.system_graph ( system )
        groups = RL.charge_groups ( p["matches"], p["rest_atoms"], neighbours )
        charges = RL.scale_charges ( charges, groups, cm5_scale )

    model = dyff_model ( parameter_set, edits, type_overrides, high_spin_atoms = high_spin_atoms )
    system.DefineMMModel ( model )

    # . charges straight onto the system -- same residual-redistribution as
    #   residue_library.store_on_object(), minus its Vismol-object write (Builder
    #   Undo/persistence, irrelevant to a standalone system)
    n = len ( system.atoms )
    values = [ float ( charges.get ( i, 0.0 ) ) for i in range ( n ) ]
    residual = round ( sum ( values ) ) - sum ( values )
    values = [ v + residual / n for v in values ] if n else values
    for i, v in enumerate ( values ): system.mmState.charges[i] = v

    n_polar_h = n_water = 0
    if apply_native_lj:
        n_polar_h = soften_polar_hydrogens ( system )
        n_water = water_lj ( system )

    if getattr ( system, "nbModel", None ) is None:
        # . matches EasyHybrid's own session.define_NBModel(_type=1) default (cut-off/ABFS,
        #   not NBModelFull -- a system this prepares is typically a whole protein, where a
        #   full, no-cutoff non-bonded model would be a serious, silent performance regression
        system.DefineNBModel ( NBModelCutOff.WithDefaults ( ) )

    return { "n_guanidinium": n_guanidinium, "matched": p["summary"]["matched"], "residues": p["summary"]["residues"],
             "templates": p["summary"]["templates"], "rest_atoms": len ( p["rest_atoms"] ), "total_charge": sum ( values ),
             "rest": rest, "charges": charges, "edits": edits, "n_polar_h": n_polar_h, "n_water": n_water }
