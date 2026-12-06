#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
#  EasyHybrid: Python interface for QC/MM and molecular simulations using pDynamo3
#  Module: preparation of a system for DYFF + residue library (no OPLS typing)
#
#  Copyright 2022-2026 Fernando Bachega
#
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation; either version 3 of the License, or
#  (at your option) any later version.
#
#  Description (2026-10-08):
#      PDB (or any loaded system) -> a system with hydrogens, bond orders, residue
#      names, protonation variants and metal-ligand bonds, ready for "DYFF + residue
#      library". Reuses the analysis and the PDB-component build of the OPLS
#      preparation (pdynamo/opls/prep.py) but types nothing with OPLS, so it accepts
#      what OPLS refuses:
#        metals    single-atom metal residues (Zn, Cu, Fe, Ni, Co, Mn, Cd, Hg, Mg, Ca, ...)
#                  are kept. The donor atoms are found by distance (sum of covalent
#                  radii + 0.5 A). A site is either BONDED (metal-donor bonds in the
#                  connectivity; default for transition metals) or IONIC (no bonds;
#                  default for Mg and Ca). The protonation of the donor residues follows
#                  the site: a bound Cys is a thiolate, a His bound through NE2 is
#                  delta-protonated (and vice versa), Asp/Glu are deprotonated. The
#                  metal and its donor residues are left to the "DYFF + residue
#                  library" step as one group outside the library: CM5 charges and a
#                  Hessian (GFN2-xTB or g-xTB) on a capped subsystem around the site;
#                  these residues are "pending" until refined.
#        truncated residues (missing heavy atoms) can be completed: each missing
#                  atom is placed from its bonded neighbours with a standard bond length
#                  and angle, extended (anti) conformation -- a geometric guess the
#                  user is warned about (minimize / refine afterwards).
#        ligands   organic residues without a PDB component get hydrogens and bond
#                  orders from Open Babel at the given pH (opls/ligand.ligand_chemistry,
#                  chemistry only).
#      Metal-containing cofactors (heme, Fe-S clusters, ...) are reported as not yet
#      supported.
#

import math
import os
import tempfile
from collections import Counter, OrderedDict

import numpy as np

# . metals: element -> ( default formal charge, default multiplicity, covalent radius A, default site model )
METALS = OrderedDict ( [
    ( "Zn", ( 2, 1, 1.22, "bonded" ) ), ( "Cu", ( 2, 2, 1.32, "bonded" ) ), ( "Fe", ( 3, 6, 1.32, "bonded" ) ),
    ( "Ni", ( 2, 3, 1.24, "bonded" ) ), ( "Co", ( 2, 4, 1.26, "bonded" ) ), ( "Mn", ( 2, 6, 1.39, "bonded" ) ),
    ( "Cd", ( 2, 1, 1.44, "bonded" ) ), ( "Hg", ( 2, 1, 1.32, "bonded" ) ), ( "Mo", ( 4, 1, 1.54, "bonded" ) ),
    ( "W",  ( 4, 1, 1.62, "bonded" ) ), ( "V",  ( 3, 3, 1.53, "bonded" ) ), ( "Cr", ( 3, 4, 1.39, "bonded" ) ),
    ( "Pt", ( 2, 1, 1.36, "bonded" ) ), ( "Ag", ( 1, 1, 1.45, "bonded" ) ), ( "Au", ( 1, 1, 1.36, "bonded" ) ),
    ( "Mg", ( 2, 1, 1.41, "ionic" ) ),  ( "Ca", ( 2, 1, 1.76, "ionic" ) ),
    # . 2026-11-17: added after metal_reference_db's 16 isolated complexes exposed them as
    #   "unrecognized_metals" (mrdb0007 Ru(NH3)6Cl3, mrdb0008 K2PdCl4) -- covalent radii from
    #   Cordero et al. 2008 (same source as the rest of this table); charge/multiplicity are
    #   the literature-verified values of those same two individually-verified reference
    #   structures (metal_reference_db/systems.jsonl, confidence A), not a guess: Ru(III),
    #   low-spin d5 S=1/2 (EPR-confirmed); Pd(II), d8 square-planar, diamagnetic (textbook).
    #   Both are common in catalysis/coordination reference complexes but rare in biology, so
    #   "bonded" is the right default model (same reasoning as Pt above) even though neither
    #   has prior biological precedent in this table.
    ( "Ru", ( 3, 2, 1.46, "bonded" ) ), ( "Pd", ( 2, 1, 1.39, "bonded" ) ) ] )
# . 2026-11-17: some PDB HETATM/ligand codes already state a SPECIFIC oxidation state that
#   differs from the generic per-element default above (e.g. "CU1" = Cu(I), vs the bare "CU"
#   code's Cu(II); "FE2" = Fe(II), vs the bare "FE" code's Fe(III)) -- confirmed against the
#   PDB Chemical Component Dictionary's own `pdbx_formal_charge` for each code below. Before
#   this fix, `analyze()` only ever looked at the ATOMIC NUMBER (Zn/Cu/Fe/...), so a PDB file
#   that had already disambiguated the oxidation state via its own component choice was
#   silently overridden by the generic default regardless -- found at scale (n=20, 100%
#   mismatch rate on real deposited structures) during the metal_reference_db bulk crosscheck,
#   see DYFF_validation/protocols/metal_reference_db_bulk_crosscheck.md. Checked here BEFORE
#   falling back to METALS[element] in analyze(); any PDB code not listed here (including the
#   generic "ZN"/"CU"/"FE"/"MN"/"CO"/... codes themselves) is unaffected, same as before.
#   { pdb_code: ( charge, multiplicity, radius_A, model ) } -- radius/model copied from the
#   element's own METALS entry (not charge-state-specific); multiplicity is the standard
#   high-spin (d-block ions, for which that is the common biological/coordination default) or
#   closed-shell (d8 square-planar / d10) assumption for that specific oxidation state, same
#   convention already used for every other generic default in METALS above -- NOT an
#   individually-verified value for any one structure.
METALS_BY_CODE = {
    "CU1": ( 1, 1, METALS["Cu"][2], METALS["Cu"][3] ),  # Cu(I), d10, diamagnetic
    "CU3": ( 3, 1, METALS["Cu"][2], METALS["Cu"][3] ),  # Cu(III), d8, low-spin/square-planar (common assumption)
    "FE2": ( 2, 5, METALS["Fe"][2], METALS["Fe"][3] ),  # Fe(II), d6, high-spin S=2 (same convention as mrdb:0024/IPNS)
    "MN3": ( 3, 5, METALS["Mn"][2], METALS["Mn"][3] ),  # Mn(III), d4, high-spin S=2
    "3CO": ( 3, 1, METALS["Co"][2], METALS["Co"][3] ),  # Co(III), d6, low-spin/diamagnetic (standard for Co(III) coordination compounds)
}
DONORS = { "N": 0.71, "O": 0.66, "S": 1.05, "Se": 1.20, "Cl": 1.02, "Br": 1.20, "C": 0.76 }
COORDINATION_SLACK = 0.5       # A over the sum of covalent radii
COVALENT_CONTACT = 2.0         # A: a non-library residue this close to another residue is covalently bound
# . 2026-11-17: a donor found within COORDINATION_SLACK of the metal is not necessarily a REAL
#   coordination bond -- a weak/adventitious surface contact (crystallization-buffer ion,
#   second metal sharing a donor with its real partner) can still fall inside that generous
#   detection window. Found at scale during the metal_reference_db build+optimize batch: 9PWM
#   (a DHFR crystal with 7 surface Mn2+ ions, none biological) had a Mn with 2 "donors" at
#   2.42/2.51 A -- already 18-20% longer than the sum of covalent radii -- that the generic
#   bonded-model optimizer then compressed by 0.74-0.77 A trying to reach the normal
#   bond-length target.
#   A distance-ratio cutoff ALONE cannot separate this from a genuine, if unusually long,
#   coordination bond: re-validating against the already-individually-verified
#   metal_reference_db set turned up 2KAU (dinickel urease)'s Ni-His272:NE2 at 2.310 A, ratio
#   1.185 -- INSIDE the 9PWM range (1.180-1.195), yet a real, essential, well-characterized
#   catalytic bond, not an artefact. WEAK_CONTACT_FACTOR alone would have broken it (found
#   during this same validation pass, before the fix below -- not a hypothetical). The one
#   cheap, available signal that DOES separate the two real cases on file is how many metal
#   sites of the SAME element the structure has: 9PWM has 7 Mn (overwhelmingly likely
#   crystallization/cryoprotection ions, not 7 independent catalytic sites), 2KAU has 2 Ni
#   (the biological dinickel pair, the normal count for a real cofactor). The SOFT threshold
#   (WEAK_CONTACT_FACTOR) therefore only applies when the element is "redundant"
#   (MANY_SAME_ELEMENT_SITES or more sites of that element in the structure); a HARD threshold
#   (HARD_WEAK_CONTACT_FACTOR) catches an unambiguously long contact regardless of redundancy.
#   Both are small-N choices (calibrated against exactly these two real, opposite cases),
#   flagged here for recalibration as more validated cases accumulate, not tuned constants.
WEAK_CONTACT_FACTOR = 1.15
HARD_WEAK_CONTACT_FACTOR = 1.30
MANY_SAME_ELEMENT_SITES = 4


def _is_weak_contact ( metal_radius, donor_element, distance, n_same_element_sites = 1 ):
    ideal = metal_radius + DONORS.get ( donor_element, 0.0 )
    if ideal <= 0: return False
    ratio = distance / ideal
    if ratio > HARD_WEAK_CONTACT_FACTOR: return True
    return ratio > WEAK_CONTACT_FACTOR and n_same_element_sites >= MANY_SAME_ELEMENT_SITES


def _donor_properties ( j, name, d, metal_radius, residues, n_same_element_sites = 1 ):
    """ ( donor element or None, is_water, is_weak_contact ) for one ( residue index, atom
        name, distance ) entry of a site's "donors" list -- shared by analyze() (coordination
        signature) and build() (bonded-vs-weak decision), so the two never disagree.
        n_same_element_sites: how many metal sites of THIS element the whole structure has --
        see _is_weak_contact / WEAK_CONTACT_FACTOR for why that matters. """
    r = residues[j]
    water = r.kind == "water"
    atom = next ( ( a for a in r.atoms if a[0] == name ), None )
    element = _element ( atom[1] ) if atom is not None else None
    weak = ( not water ) and element is not None and _is_weak_contact ( metal_radius, element, d, n_same_element_sites )
    return element, water, weak


_METAL_COORDINATION_SIGNATURES = None

def _coordination_signature_table ( ):
    """ { "Element:D1,D2,..." : { "charge", "multiplicity", ... } }, generated by
        DYFF_validation/scripts/build_metal_coordination_signatures.py from the
        individually-verified (non bulk-tier) entries of metal_reference_db/systems.jsonl --
        a small, growing LOOKUP TABLE, not a trained/ML model. 2nd priority, after
        METALS_BY_CODE (which needs a specific PDB component code) and before the generic
        per-element METALS default: lets a charge/multiplicity closer to the biological/
        coordination reality be picked from the LOCAL donor pattern alone, which also works
        for isolated structures with no PDB code at all (a bare .xyz). """
    global _METAL_COORDINATION_SIGNATURES
    if _METAL_COORDINATION_SIGNATURES is None:
        import json
        path = os.path.join ( os.path.dirname ( os.path.abspath ( __file__ ) ), "data", "metal_coordination_signatures.json" )
        try:
            _METAL_COORDINATION_SIGNATURES = json.load ( open ( path ) )["entries"]
        except ( OSError, ValueError ):
            _METAL_COORDINATION_SIGNATURES = { }
    return _METAL_COORDINATION_SIGNATURES


def _coordination_signature ( site, residues ):
    """ Sorted tuple of the DISTINCT donor element symbols found for a site -- a SET, not an
        exact per-atom count (a hexaaqua ion's six water oxygens and a single aqua ligand's
        one are the same signature, "O"; see build_metal_coordination_signatures.py for why).
        WATER donors ARE included here (unlike the "bondable"/hard-bond decision in build()):
        for a purely-aquo site the water IS the only signal there is for what charge/
        multiplicity its donor PATTERN implies (e.g. a hexaaqua Fe(II) high-spin vs. the
        generic Fe(III) default) -- excluding it would make the signature empty for exactly
        the homoleptic-aquo cases this table most needs to cover. Weak/adventitious contacts
        are still excluded: they are not a real coordination signal either way. """
    elements = set ( )
    n_same = site.get ( "n_same_element_sites", 1 )
    for ( j, name, d ) in site["donors"]:
        element, water, weak = _donor_properties ( j, name, d, site["radius"], residues, n_same )
        if weak or element is None: continue
        elements.add ( element )
    return tuple ( sorted ( elements ) )


def _arbitrate_shared_donors ( metals ):
    """ 2026-11-17: when two independently-detected metal sites both claim the SAME donor atom
        (e.g. 1XMK's two adjacent Cd2+ both within range of the same Cys304 SG -- almost
        certainly only one is a real, full-strength bond), keep that donor only for the site at
        the shorter distance; drop it from every other claimant's "donors" list. This does not
        decide biology (which Cd, if any, is "the" real site) -- it only stops the optimizer
        from being asked to put TWO strong bonds on one sulfur, which is geometrically
        impossible and was the direct cause of 1XMK's spurious Cd-S bond breaking (2.61 ->
        4.10 A after optimization). Scope: only `metals` (single-atom sites); Fe-S cluster
        irons are not covered (out of scope for this fix). """
    claims = { }
    for site_index, site in enumerate ( metals ):
        for ( j, name, d ) in site["donors"]:
            claims.setdefault ( ( j, name ), [ ] ).append ( ( d, site_index ) )
    for ( j, name ), claimants in claims.items ( ):
        if len ( claimants ) < 2: continue
        claimants.sort ( )                       # nearest first
        for d, site_index in claimants[1:]:
            metals[site_index]["donors"] = [ t for t in metals[site_index]["donors"] if not ( t[0] == j and t[1] == name ) ]
_BOND_RADII = { 1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 15: 1.07, 16: 1.05, 34: 1.20 }
# . d-block (Sc-Zn, Y-Cd, Hf-Hg, Rf-Cn) and f-block (lanthanides, actinides) atomic
#   numbers: single-atom residues of these elements are chemically "non-innocent"
#   metal sites (need donor bonds, a realistic oxidation state and multiplicity) even
#   when METALS above has no entry for them (an engineered/rare metalloprotein, a
#   metal substituted for the native one). Alkali/alkaline-earth ions (Na, K, Li, Rb,
#   Cs, Sr, Ba, ...) are correctly left out: a bare point charge is the normal model.
_TRANSITION_OR_F_BLOCK = ( set ( range ( 21, 31 ) ) | set ( range ( 39, 49 ) ) | set ( range ( 57, 81 ) ) |
                           set ( range ( 89, 113 ) ) )

# . Fe-S cluster cores (2026-11-17): a multi-atom "metal" residue (a cubane, a rhombus, ...),
#   not a single ion -- METALS above has no entry for these. Recognized by COMPOSITION (every
#   heavy atom Fe or S, >=2 Fe), not by a fixed per-PDB-component-name list, so it also matches
#   a renamed copy of the same chemistry. { n_Fe: ( total core charge, total core multiplicity ) }.
#   Charge split per atom: the literature resting-state oxidation (Fe3+ / bridging S 2-), e.g.
#   [2Fe-2S]2+ = 2x Fe3+ + 2x S2- -> core +2 (see build()). Multiplicity: the antiferromagnetically-
#   coupled GROUND state of that resting state -- real GFN-xTB has no broken-symmetry treatment of
#   a mixed-valence cluster, so this is a deliberate approximation for fitting classical bond/angle
#   terms only (fraglib/reports/fraglib_status.md), not a claim that the force field captures the
#   cluster's magnetism.
#     n_Fe = 2 ([2Fe-2S], e.g. plant-type ferredoxin, PDB 6LK1 at 0.90 A): oxidized core +2
#     (2x Fe3+, S=5/2 each) couples to the diamagnetic S=0 ground state -> mult 1. VALIDATED
#     against 6LK1 (fraglib/reports/fraglib_status.md section 18).
#     n_Fe = 4 ([4Fe-4S], e.g. a cubane -- HiPIP PDB 1IUA at 0.80 A, or a low-potential ferredoxin
#     like 1FDN): 2026-11-17, EXPERIMENTAL, requested explicitly to see how the same generic
#     machinery (distance-based bonds, the "force" type override, the cluster Hessian gas-phase
#     fallback) holds up on a THIRD, untuned case, not because the known gaps below are resolved.
#     Charge/mult here are HiPIP's OXIDIZED resting state (3x Fe3+ + 1x Fe2+ - 4x S2- = +3 core,
#     couples to the experimentally known S=1/2 ground state -> mult 2) -- wrong for a reduced
#     low-potential ferredoxin cubane (+2 core, mult 1, like 1FDN), which this dict does not yet
#     distinguish (both are "n_Fe = 4" with no other signal to tell them apart).
#       KNOWN PROBLEM, UNCHANGED -- the "S:Tet:+2:fs" bridging-sulfide type's Bond Angle (76.6
#       deg, atomTypes.yaml) was calibrated on a [2Fe-2S] RHOMBUS; a cubane's bridging Fe-S-Fe is
#       narrower (measured directly on 1IUA: 72.1-73.8 deg, median ~73 deg) -- reusing the same
#       type here is a KNOWN, not yet corrected, mismatch, not a validated choice.
_FE_S_CLUSTER_DEFAULTS = { 2: ( 2, 1 ), 4: ( 3, 2 ) }
FE_S_CLUSTER_BOND = 2.5   # A: Fe-S distance cutoff for a cluster's OWN internal bonds (observed
                          # 2.18-2.33 A in 6LK1, 0.90 A resolution; Fe...Fe across the rhombus is
                          # 2.74 A, safely above this cutoff -- no spurious Fe-Fe bond)


def _donor_search ( center_xyz, radius, residues, exclude_residue ):
    """ [ ( residue index, atom name, distance ) ] of every N/O/S/... donor atom of another
        residue within `radius` + the donor element's own radius + COORDINATION_SLACK of
        `center_xyz`, sorted nearest first. Shared by a mononuclear site (analyze(), one call
        per site) and a cluster's individual Fe atoms (one call per iron). """
    candidates = { }
    donors = [ ]
    for j, r in enumerate ( residues ):
        if j == exclude_residue: continue
        for ( name, z, xyz ) in r.atoms:
            element = _element ( z )
            if element not in DONORS or xyz is None: continue
            d = float ( np.linalg.norm ( np.asarray ( xyz ) - center_xyz ) )
            if d <= radius + DONORS[element] + COORDINATION_SLACK:
                donors.append ( ( j, name, d ) )
                candidates.setdefault ( ( j, name ), ( element, np.asarray ( xyz, float ), d ) )
    # . 2026-10-13: a carbon is not a donor when it is bonded (< 1.6 A) to a closer O/N/S donor of the same
    #   residue -- the carboxylate C of a bidentate Asp/Glu falls within the contact distance and became a
    #   metal-C bond (full-protein test, 2Y3B Co-Glu63:CD). Carbon donors of CO / CN ligands are kept.
    drop = set ( )
    for ( j, name ), ( element, xyz, d ) in candidates.items ( ):
        if element != "C": continue
        for ( j2, name2 ), ( element2, xyz2, d2 ) in candidates.items ( ):
            if j2 == j and element2 in ( "O", "N", "S" ) and d2 < d and np.linalg.norm ( xyz - xyz2 ) < 1.6:
                drop.add ( ( j, name ) ); break
    donors = [ t for t in donors if ( t[0], t[1] ) not in drop ]
    donors.sort ( key = lambda t: t[2] )
    return donors


def _element ( z ):
    from pScientific import PeriodicTable
    return PeriodicTable.Symbol ( z )


#=============================================================================
#  Analysis
#=============================================================================
def analyze ( system ):
    """ { "analysis" (opls.prep.PrepAnalysis), "metals" [ site ], "ligands" [ residue
        indices ], "metal_cofactors" [ residue indices ], "truncated" [ ( index, label,
        missing ) ], "unrecognized_metals" [ ( residue index, label, element ) ] }.
        site = { "residue", "label", "element", "charge", "multiplicity", "model",
        "donors": [ ( residue index, atom name, distance ) ] }.
        unrecognized_metals: single-atom transition/lanthanide/actinide ions METALS has
        no default for -- NOT given a bonded model or a realistic charge/multiplicity,
        kept as a plain point ion like any other monatomic residue. Report this to the
        user (cmd_metals, the Prepare DYFF dialog): silently doing nothing to, say, a
        bound Ru or a lanthanide tag would look identical to a correctly-handled site. """
    from pdynamo import structure_prep as prep
    analysis = prep.analyze_system ( system )
    residues = analysis.residues
    metals, ligands, metal_cofactors, unrecognized_metals, metal_clusters = [ ], [ ], [ ], [ ], [ ]
    for i, r in enumerate ( residues ):
        elements = [ _element ( z ) for ( name, z, xyz ) in r.atoms ]
        heavy = [ a for a in r.atoms if a[1] != 1 ]
        if len ( heavy ) == 1 and elements and _element ( heavy[0][1] ) in METALS:
            element = _element ( heavy[0][1] )
            # . a specific PDB code (e.g. "CU1", "FE2") that already states a non-default
            #   oxidation state wins over the generic per-element default -- see METALS_BY_CODE
            charge, mult, radius, model = METALS_BY_CODE.get ( r.name, METALS[element] )
            metals.append ( { "residue": i, "label": r.label, "element": element, "charge": charge, "multiplicity": mult,
                              "model": model, "radius": radius, "xyz": np.asarray ( heavy[0][2], float ), "donors": [ ],
                              "charge_source": "pdb_code" if r.name in METALS_BY_CODE else "element_default" } )
        elif len ( heavy ) == 1 and elements and heavy[0][1] in _TRANSITION_OR_F_BLOCK:
            unrecognized_metals.append ( ( i, r.label, _element ( heavy[0][1] ) ) )
        elif ( r.kind == "unsupported" and len ( heavy ) >= 2 and elements and all ( e in ( "Fe", "S" ) for e in elements )
               and elements.count ( "Fe" ) in _FE_S_CLUSTER_DEFAULTS ):
            charge, mult = _FE_S_CLUSTER_DEFAULTS[elements.count ( "Fe" )]
            metal_clusters.append ( { "residue": i, "label": r.label, "charge": charge, "multiplicity": mult, "model": "cluster",
                                      "irons": [ { "name": a[0], "xyz": np.asarray ( a[2], float ), "donors": [ ] }
                                                 for a in heavy if _element ( a[1] ) == "Fe" ],
                                      "bridges": [ a[0] for a in heavy if _element ( a[1] ) == "S" ] } )
        elif r.kind == "unsupported":
            ( metal_cofactors if any ( e in METALS for e in elements ) else ligands ).append ( i )
    # . donors: N, O, S, ... of other residues within the sum of covalent radii + slack
    for site in metals:
        site["donors"] = _donor_search ( site["xyz"], site["radius"], residues, site["residue"] )
    # . 2026-11-17: two sites independently claiming the same donor atom (1XMK) -- keep it only
    #   for the nearer one, BEFORE anything below reads site["donors"]
    _arbitrate_shared_donors ( metals )
    # . how many sites of the SAME element this structure has -- see _is_weak_contact /
    #   WEAK_CONTACT_FACTOR for why (9PWM's 7 redundant Mn vs. 2KAU's 2 genuine Ni)
    _element_counts = Counter ( site["element"] for site in metals )
    for site in metals:
        site["n_same_element_sites"] = _element_counts[site["element"]]
    # . 2026-11-17: 2nd priority charge/multiplicity override, by LOCAL coordination signature
    #   (element + its non-water non-weak donor elements) -- only for sites a PDB-specific code
    #   did not already resolve (METALS_BY_CODE), and only when the signature table has exactly
    #   one entry for this element+signature (see _coordination_signature_table()).
    signatures = _coordination_signature_table ( )
    for site in metals:
        r = residues[site["residue"]]
        if r.name in METALS_BY_CODE: continue                 # . METALS_BY_CODE already wins
        sig = _coordination_signature ( site, residues )
        if not sig: continue
        entry = signatures.get ( site["element"] + ":" + ",".join ( sig ) )
        if entry is not None:
            site["charge"], site["multiplicity"] = entry["charge"], entry["multiplicity"]
            site["charge_source"] = "coordination_signature"
    for cluster in metal_clusters:
        for iron in cluster["irons"]:
            iron["donors"] = _donor_search ( iron["xyz"], METALS["Fe"][2], residues, cluster["residue"] )
    truncated = [ ( i, r.label, list ( r.missing_heavy ) ) for i, r in enumerate ( residues ) if r.missing_heavy ]
    # . residues without a library component bonded to another residue (terminal caps ACE/NME/NH2 of
    #   peptides, covalent ligands): the preparation cannot link them -- they must be removed
    covalent = [ ]
    for i in ligands + metal_cofactors:
        mine = [ np.asarray ( xyz ) for ( n, z, xyz ) in residues[i].atoms if z != 1 and xyz is not None ]
        if not mine: continue
        for j, r in enumerate ( residues ):
            if j == i or r.kind == "water": continue
            if any ( z != 1 and xyz is not None and min ( np.linalg.norm ( np.asarray ( xyz ) - m ) for m in mine ) < COVALENT_CONTACT
                     for ( n, z, xyz ) in r.atoms ):
                covalent.append ( i ); break
    return { "analysis": analysis, "metals": metals, "ligands": ligands, "metal_cofactors": metal_cofactors, "truncated": truncated,
             "covalent": covalent, "removed": [ ], "unrecognized_metals": unrecognized_metals, "metal_clusters": metal_clusters }


def remove_residues ( info, indices ):
    """ Drops residues from the build (e.g. the covalently bound ones): they are not
        written to the structure that is built. """
    indices = set ( indices )
    info["removed"] = sorted ( set ( info.get ( "removed", [ ] ) ) | indices )
    info["ligands"] = [ i for i in info["ligands"] if i not in indices ]
    info["metal_cofactors"] = [ i for i in info["metal_cofactors"] if i not in indices ]
    info["unrecognized_metals"] = [ t for t in info.get ( "unrecognized_metals", [ ] ) if t[0] not in indices ]
    info["covalent"] = [ i for i in info["covalent"] if i not in indices ]
    info["truncated"] = [ t for t in info["truncated"] if t[0] not in indices ]
    info["metal_clusters"] = [ c for c in info.get ( "metal_clusters", [ ] ) if c["residue"] not in indices ]
    for site in info["metals"]:
        site["donors"] = [ d for d in site["donors"] if d[0] not in indices ]
    for cluster in info.get ( "metal_clusters", [ ] ):
        for iron in cluster["irons"]:
            iron["donors"] = [ d for d in iron["donors"] if d[0] not in indices ]


def _donor_protonation_variant ( r, name ):
    if   r.library_name == "CYS" and name == "SG":  return "Deprotonated"
    elif r.library_name == "HIS" and name == "NE2": return "Delta Protonated"
    elif r.library_name == "HIS" and name == "ND1": return "Epsilon Protonated"
    elif r.library_name in ( "ASP", "GLU" ):         return "Deprotonated"
    return None


def apply_site_protonation ( info ):
    """ Protonation of the donor residues of BONDED sites and Fe-S clusters (see the module
        docstring). Returns [ ( residue label, variant ) ] changed. """
    residues = info["analysis"].residues
    changed = [ ]
    for site in info["metals"]:
        if site["model"] != "bonded": continue
        n_same = site.get ( "n_same_element_sites", 1 )
        for ( j, name, d ) in site["donors"]:
            _, water, weak = _donor_properties ( j, name, d, site["radius"], residues, n_same )
            if weak: continue    # . 2026-11-17: a weak/adventitious contact is not deprotonated as if bound
            r = residues[j]
            variant = _donor_protonation_variant ( r, name )
            if variant is not None and r.variant != variant:
                r.variant, r.variant_source = variant, "bound to {}".format ( site["label"] )
                changed.append ( ( r.label, variant ) )
    for cluster in info.get ( "metal_clusters", [ ] ):
        for iron in cluster["irons"]:
            for ( j, name, d ) in iron["donors"]:
                r = residues[j]
                variant = _donor_protonation_variant ( r, name )
                if variant is not None and r.variant != variant:
                    r.variant, r.variant_source = variant, "bound to {}".format ( cluster["label"] )
                    changed.append ( ( r.label, variant ) )
    return changed


#=============================================================================
#  Completion of missing heavy atoms (geometric guess)
#=============================================================================
def complete_heavy_atoms ( system ):
    """ Coordinates for undefined heavy atoms from their defined bonded neighbours:
        bond length = sum of covalent radii, angle 111 degrees (sp3) or 120 (atoms with a
        multiple bond), dihedral 180 (extended). Returns the indices completed. """
    from pScientific import PeriodicTable
    c3 = system.coordinates3
    undefined = set ( c3.undefined or [ ] )
    heavy = [ a.index for a in system.atoms if a.atomicNumber != 1 and a.index in undefined ]
    if not heavy: return [ ]
    nb = { a.index: [ ] for a in system.atoms }
    multiple = set ( )
    for b in system.connectivity.bonds:
        i, j = b.node1.index, b.node2.index
        nb[i].append ( j ); nb[j].append ( i )
        if getattr ( b.type, "name", "Single" ) != "Single" or getattr ( b, "isAromatic", False ): multiple.update ( ( i, j ) )
    x = lambda i: np.array ( [ c3[i, 0], c3[i, 1], c3[i, 2] ] )
    def radius ( i ): return _BOND_RADII.get ( system.atoms[i].atomicNumber, 0.77 )
    done = [ ]
    pending = list ( heavy )
    while pending:
        progress = False
        for a in list ( pending ):
            defined = [ n for n in nb[a] if n not in undefined ]
            if not defined: continue
            j = defined[0]
            others = [ n for n in nb[j] if n != a and n not in undefined ]
            length = radius ( a ) + radius ( j )
            if len ( others ) == 2 and j not in multiple:
                # . sp3 centre with two bonds: tetrahedral position, out of their plane
                u1, u2 = [ ( x ( o ) - x ( j ) ) / np.linalg.norm ( x ( o ) - x ( j ) ) for o in others ]
                m, n = u1 + u2, np.cross ( u1, u2 )
                m = m / np.linalg.norm ( m ) if np.linalg.norm ( m ) > 1e-6 else np.array ( [ 1.0, 0.0, 0.0 ] )
                n = n / np.linalg.norm ( n ) if np.linalg.norm ( n ) > 1e-6 else np.cross ( m, [ 0.0, 0.0, 1.0 ] )
                alpha = math.radians ( 54.74 )
                p = x ( j ) + length * ( -math.cos ( alpha ) * m + math.sin ( alpha ) * n )
            elif len ( others ) >= 2:
                u = sum ( ( x ( o ) - x ( j ) ) / np.linalg.norm ( x ( o ) - x ( j ) ) for o in others )
                direction = -u / np.linalg.norm ( u ) if np.linalg.norm ( u ) > 1e-6 else np.array ( [ 1.0, 0.0, 0.0 ] )
                p = x ( j ) + length * direction
            elif len ( others ) == 1:
                k = others[0]
                angle = math.radians ( 120.0 if j in multiple else 111.0 )
                ls = [ n for n in nb[k] if n != j and n not in undefined ]
                kj = ( x ( j ) - x ( k ) ) / np.linalg.norm ( x ( j ) - x ( k ) )
                ref = ( x ( ls[0] ) - x ( k ) ) if ls else np.array ( [ 0.0, 0.0, 1.0 ] )
                perp = ref - np.dot ( ref, kj ) * kj
                if np.linalg.norm ( perp ) < 1e-6: perp = np.cross ( kj, [ 1.0, 0.0, 0.0 ] )
                perp /= np.linalg.norm ( perp )
                # . angle k-j-a = angle, dihedral l-k-j-a = 180 (a leaves opposite to l)
                p = x ( j ) + length * ( -math.cos ( angle ) * kj - math.sin ( angle ) * perp )
            else:
                p = x ( j ) + length * np.array ( [ 1.0, 0.0, 0.0 ] )
            for k3 in range ( 3 ): c3[a, k3] = float ( p[k3] )
            c3.FlagCoordinateAsDefined ( a )
            undefined.discard ( a ); pending.remove ( a ); done.append ( a ); progress = True
        if not progress: break
    return done


def place_completed_side_chains ( system, completed, clash = 3.0 ):
    """ 2026-10-15: rotamer choice for the heavy atoms placed by complete_heavy_atoms
        (extended conformation, blind to the surroundings: in 4oas the completed Gln18
        side chain landed 1.6 A from the Arg97 guanidinium and the minimization then
        distorted the Arg). For every group of completed atoms, the dihedrals about the
        bonds that move them (chi1, chi2, ...) are scanned -- 60/180/300 deg for sp3
        bonds, every 30 deg for a bond to a trigonal atom -- and the combination whose
        smallest distance from the moved atoms to every heavy atom further than three
        bonds away is the largest is kept. Returns [ ( residue path, closest contact
        before, after ) ]. """
    import itertools
    completed = set ( completed )
    if not completed: return [ ]
    c3 = system.coordinates3
    n_atoms = len ( system.atoms )
    x = np.array ( [ [ c3[i, 0], c3[i, 1], c3[i, 2] ] for i in range ( n_atoms ) ] )
    z = np.array ( [ a.atomicNumber for a in system.atoms ] )
    nb = { i: set ( ) for i in range ( n_atoms ) }
    for i, j in system.connectivity.bondIndices: nb[i].add ( j ); nb[j].add ( i )
    heavy = np.flatnonzero ( z != 1 )
    report = [ ]
    # . groups: connected completed atoms
    seen = set ( )
    for start in sorted ( completed ):
        if start in seen: continue
        group, stack = set ( ), [ start ]
        while stack:
            a = stack.pop ( )
            if a in group: continue
            group.add ( a ); stack.extend ( n for n in nb[a] if n in completed and n not in group )
        seen |= group
        # . root: the completed atom bonded to a defined one
        roots = [ ( a, d ) for a in group for d in nb[a] if d not in completed and z[d] != 1 ]
        if len ( roots ) != 1: continue                       # . a ring closure or several anchors: left as built
        root, anchor = roots[0]
        before_anchor = [ d for d in nb[anchor] if d not in completed and d != root and z[d] != 1 ]
        if not before_anchor: continue
        # . tree of the group from the root; pivots ( u, v ): rotation about u-v moves the subtree of v
        parent, order, stack = { root: anchor }, [ ], [ root ]
        while stack:
            a = stack.pop ( ); order.append ( a )
            for n in nb[a]:
                if n in group and n not in parent: parent[n] = a; stack.append ( n )
        subtree = { a: { a } for a in order }
        for a in reversed ( order ):
            if parent[a] in subtree and parent[a] != anchor: subtree[parent[a]] |= subtree[a]
        pivots = [ ( before_anchor[0], anchor, root, subtree[root] ) ]
        for a in order:
            kids = [ k for k in order if parent.get ( k ) == a ]
            if kids and len ( subtree[a] ) > 1:
                moved = set ( ).union ( *( subtree[k] for k in kids ) )
                pivots.append ( ( parent[a], a, kids[0], moved ) )
        def steps ( v ):
            # . hydrogens are not built yet: three heavy neighbours = a trigonal atom (amide
            #   C, Arg CZ) or a branch point -- a finer grid; otherwise the sp3 rotamers
            return [ math.radians ( d ) for d in ( range ( 0, 360, 30 ) if len ( nb[v] ) == 3 else ( 60, 180, 300 ) ) ]
        # . atoms to test against: heavy atoms more than three bonds from the group
        near = set ( group )
        for _ in range ( 3 ):
            near |= set ( ).union ( *( nb[a] for a in near ) )
        others = np.array ( [ h for h in heavy if h not in near ] )
        moving = np.array ( sorted ( a for a in group if z[a] != 1 ) )
        def score ( coords ):
            if len ( others ) == 0: return 99.0
            d = np.linalg.norm ( coords[moving][:, None, :] - coords[others][None, :, :], axis = 2 )
            return float ( d.min ( ) )
        def dihedral ( p0, p1, p2, p3 ):
            b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
            b1 = b1 / np.linalg.norm ( b1 )
            v = b0 - np.dot ( b0, b1 ) * b1; w = b2 - np.dot ( b2, b1 ) * b1
            return math.atan2 ( np.dot ( np.cross ( b1, v ), w ), np.dot ( v, w ) )
        def rotate ( coords, u, v, atoms, angle ):
            axis = coords[v] - coords[u]; axis /= np.linalg.norm ( axis )
            K = np.array ( [ [ 0, -axis[2], axis[1] ], [ axis[2], 0, -axis[0] ], [ -axis[1], axis[0], 0 ] ] )
            R = np.eye ( 3 ) + math.sin ( angle ) * K + ( 1.0 - math.cos ( angle ) ) * K @ K
            idx = sorted ( atoms )
            coords[idx] = ( coords[idx] - coords[v] ) @ R.T + coords[v]
        before = score ( x )
        best, best_score = x[sorted ( group )].copy ( ), before
        grids = [ steps ( v ) for ( u, v, w, moved ) in pivots ]
        for combo in itertools.product ( *grids ):
            y = x.copy ( )
            for ( u, v, w, moved ), target in zip ( pivots, combo ):
                ref = [ n for n in nb[u] if n != v ]
                if not ref: continue
                now = dihedral ( y[ref[0]], y[u], y[v], y[w] )
                rotate ( y, u, v, moved, target - now )
            sc = score ( y )
            if sc > best_score + 1.0e-6:
                best, best_score = y[sorted ( group )].copy ( ), sc
        for a, p in zip ( sorted ( group ), best ):
            for k in range ( 3 ): c3[a, k] = float ( p[k] )
            x[a] = p
        report.append ( ( system.atoms[root].parent.path if system.atoms[root].parent is not None else str ( root ),
                          round ( before, 2 ), round ( best_score, 2 ) ) )
    return report


_XH = { 6: 1.09, 7: 1.01, 8: 0.96, 16: 1.34 }

def repair_hydrogens ( system, close_parent = 0.9, close_any = 1.0 ):
    """ Rebuilds the hydrogens of every heavy atom that has one too close to it (< close_parent)
        or to any other atom (< close_any) -- pDynamo's builder puts a hydrogen almost on top of
        its parent when the parent's heavy neighbours are nearly coplanar (distorted crystal
        geometry, completed residues). Ideal directions from the heavy neighbours; a nearly
        planar centre uses the plane normal. Returns the number of hydrogens moved. """
    c3 = system.coordinates3
    n_atoms = len ( system.atoms )
    x = np.array ( [ [ c3[i, 0], c3[i, 1], c3[i, 2] ] for i in range ( n_atoms ) ] )
    z = [ a.atomicNumber for a in system.atoms ]
    nb = { i: [ ] for i in range ( n_atoms ) }
    for i, j in system.connectivity.bondIndices: nb[i].append ( j ); nb[j].append ( i )
    moved = 0
    for p in range ( n_atoms ):
        if z[p] == 1: continue
        hs = [ h for h in nb[p] if z[h] == 1 ]
        if not hs: continue
        def bad ( h ):
            if np.linalg.norm ( x[h] - x[p] ) < close_parent: return True
            d = np.linalg.norm ( x - x[h], axis = 1 ); d[h] = 9.0; d[p] = 9.0
            return d.min ( ) < close_any
        if not any ( bad ( h ) for h in hs ): continue
        heavy = [ ( x[q] - x[p] ) / np.linalg.norm ( x[q] - x[p] ) for q in nb[p] if z[q] != 1 ]
        length = _XH.get ( z[p], 1.0 )
        dirs = [ ]
        if len ( heavy ) >= 3 and len ( hs ) == 1:
            u = -sum ( heavy )
            if np.linalg.norm ( u ) < 0.3:
                n = np.cross ( heavy[1] - heavy[0], heavy[2] - heavy[0] ); u = n if np.dot ( n, u ) >= 0 else -n
            dirs = [ u ]
        elif len ( heavy ) == 2:
            m = heavy[0] + heavy[1]; n = np.cross ( heavy[0], heavy[1] )
            m = m / np.linalg.norm ( m ) if np.linalg.norm ( m ) > 1e-6 else np.cross ( heavy[0], [ 0.0, 0.0, 1.0 ] )
            n = n / np.linalg.norm ( n ) if np.linalg.norm ( n ) > 1e-6 else np.cross ( m, [ 0.0, 0.0, 1.0 ] )
            if len ( hs ) == 1: dirs = [ -m ]
            else:
                a = math.radians ( 54.74 ); dirs = [ -math.cos ( a ) * m + math.sin ( a ) * n, -math.cos ( a ) * m - math.sin ( a ) * n ]
        elif len ( heavy ) == 1:
            u = heavy[0]; ref = np.cross ( u, [ 1.0, 0.0, 0.0 ] )
            if np.linalg.norm ( ref ) < 1e-3: ref = np.cross ( u, [ 0.0, 1.0, 0.0 ] )
            ref /= np.linalg.norm ( ref ); other = np.cross ( u, ref )
            t = math.radians ( 109.47 if len ( hs ) != 2 else 120.0 )
            for k in range ( len ( hs ) ):
                phi = 2.0 * math.pi * k / max ( len ( hs ), 1 )
                dirs.append ( math.cos ( t ) * u + math.sin ( t ) * ( math.cos ( phi ) * ref + math.sin ( phi ) * other ) )
        elif not heavy and len ( hs ) == 2:
            # . a water (no heavy neighbour): the ideal orientation farthest from the other atoms
            rng = np.random.default_rng ( p )
            others = np.delete ( np.arange ( n_atoms ), [ p ] + hs )
            near = others[ np.linalg.norm ( x[others] - x[p], axis = 1 ) < 4.0 ]
            best, best_score = None, -1.0
            for _ in range ( 48 ):
                q, _r = np.linalg.qr ( rng.normal ( size = ( 3, 3 ) ) )
                half = math.radians ( 104.5 / 2.0 )
                cand = [ q @ np.array ( [ math.sin ( half ), math.cos ( half ), 0.0 ] ), q @ np.array ( [ -math.sin ( half ), math.cos ( half ), 0.0 ] ) ]
                pts = [ x[p] + length * c for c in cand ]
                score = min ( np.linalg.norm ( x[near] - pt, axis = 1 ).min ( ) if len ( near ) else 9.0 for pt in pts )
                if score > best_score: best, best_score = cand, score
            dirs = best
        for h, d in zip ( hs, dirs ):
            d = d / np.linalg.norm ( d )
            pos = x[p] + length * d
            for k in range ( 3 ): c3[h, k] = float ( pos[k] )
            x[h] = pos; moved += 1
    return moved


def planarize_conjugated_nh2 ( system, length = 1.01, built = None ):
    """ 2026-10-15: places the two hydrogens of every NH2 bonded to a trigonal carbon
        (amides of Asn/Gln, Arg NH1/NH2, amidines, anilines) in the plane of that
        carbon's substituents, at 120 deg. pDynamo's builder treats such N as a
        generic centre and turns the NH2 about the C-N bond arbitrarily (57 deg out of
        the amide plane on average in 4oas), which the minimization then only partly
        undoes. Each hydrogen goes to the planar position nearest to it (names kept).
        Only hydrogens in `built` (indices placed by the builder) are moved when it
        is given -- hydrogens read from the input file are kept as they are.
        Returns the number of NH2 groups placed. """
    c3 = system.coordinates3
    n_atoms = len ( system.atoms )
    x = np.array ( [ [ c3[i, 0], c3[i, 1], c3[i, 2] ] for i in range ( n_atoms ) ] )
    z = [ a.atomicNumber for a in system.atoms ]
    nb = { i: [ ] for i in range ( n_atoms ) }
    for i, j in system.connectivity.bondIndices: nb[i].append ( j ); nb[j].append ( i )
    placed = 0
    for n in range ( n_atoms ):
        if z[n] != 7 or len ( nb[n] ) != 3: continue
        hs = [ h for h in nb[n] if z[h] == 1 ]
        heavy = [ q for q in nb[n] if z[q] != 1 ]
        if len ( hs ) != 2 or len ( heavy ) != 1: continue
        if built is not None and not all ( h in built for h in hs ): continue
        c = heavy[0]
        others = [ q for q in nb[c] if q != n ]
        if z[c] != 6 or len ( nb[c] ) != 3 or len ( others ) != 2: continue
        normal = np.cross ( x[others[0]] - x[c], x[others[1]] - x[c] )
        if np.linalg.norm ( normal ) < 1.0e-6: continue
        normal /= np.linalg.norm ( normal )
        u = x[n] - x[c]; u -= np.dot ( u, normal ) * normal; u /= np.linalg.norm ( u )
        w = np.cross ( normal, u )
        sites = [ x[n] + length * ( 0.5 * u + math.sqrt ( 3.0 ) / 2.0 * w ), x[n] + length * ( 0.5 * u - math.sqrt ( 3.0 ) / 2.0 * w ) ]
        d = lambda h, p: float ( np.linalg.norm ( x[h] - p ) )
        if d ( hs[0], sites[0] ) + d ( hs[1], sites[1] ) > d ( hs[0], sites[1] ) + d ( hs[1], sites[0] ):
            sites = sites[::-1]
        for h, pos in zip ( hs, sites ):
            for k in range ( 3 ): c3[h, k] = float ( pos[k] )
            x[h] = pos
        placed += 1
    return placed


#=============================================================================
#  Build
#=============================================================================
def build ( info, label = None, complete_truncated = True, ph = 7.4, random_seed = 1 ):
    """ The prepared system and a report. info: from analyze(), with the sites'
        "model" / "charge" / "multiplicity" possibly edited (and apply_site_protonation()
        already called). Raises ValueError for metal-containing cofactors and, when
        complete_truncated is False, for truncated residues. """
    from pBabel import PDBFileReader, PDBModelLink, PDBModelVariant
    from pMolecule import BondType, System
    from pScientific.RandomNumbers import RandomNumberGenerator
    from pSimulation import BuildHydrogenCoordinates3FromConnectivity
    from pdynamo import structure_prep as prep
    from pdynamo import ligand_chemistry as L
    analysis = info["analysis"]
    residues = analysis.residues
    if info["covalent"]:
        raise ValueError ( "Covalently bound residues without a library component (terminal caps, covalent ligands): {}. "
                           "Remove them (remove_residues).".format ( ", ".join ( residues[i].label for i in info["covalent"] ) ) )
    if info["metal_cofactors"]:
        names = sorted ( { residues[i].name for i in info["metal_cofactors"] } )
        raise ValueError ( "Metal-containing cofactors are not supported yet: {}.".format ( ", ".join ( names ) ) )
    if info["truncated"] and not complete_truncated:
        raise ValueError ( "Residues with missing heavy atoms: {}.".format ( ", ".join ( l for _, l, _ in info["truncated"] ) ) )
    work = tempfile.mkdtemp ( prefix = "dyff_prep_" )
    library_root = os.path.join ( work, "pdb_components" )
    report = { "completed": [ ], "ligands": [ ], "metal_sites": [ ], "metal_clusters": [ ], "warnings": [ ] }
    # . metals: one-atom PDB components with the site's formal charge
    for site in info["metals"]:
        r = residues[site["residue"]]
        name = r.name.upper ( )[:3]
        lig = L.LigandParameters ( name )
        lig.atoms = [ ( a[0], a[1], np.asarray ( a[2], float ) ) for a in r.atoms if a[1] != 1 ]
        lig.formal_charges = [ int ( site["charge"] ) ]
        lig.write_pdb_component ( library_root )
        r.library_name, r.kind, r.missing_heavy = name, "metal", [ ]
    # . Fe-S clusters: one multi-atom PDB component per cluster, with its OWN internal Fe-S
    #   bonds (by distance, FE_S_CLUSTER_BOND -- not a fixed per-component bond table, so this
    #   also matches a differently-named copy of the same [2Fe-2S] chemistry). Per-atom formal
    #   charges are the literature oxidized-state split (Fe3+ / bridging S2-, see
    #   _FE_S_CLUSTER_DEFAULTS), summing to the cluster's total core charge -- NOT the DYFF
    #   type's own "+2" charge tag (metal_type_label/type_overrides below), which is only a
    #   type-family label, same approximation the single-Fe rubredoxin site already makes.
    for cluster in info.get ( "metal_clusters", [ ] ):
        r = residues[cluster["residue"]]
        name = r.name.upper ( )[:3]
        lig = L.LigandParameters ( name )
        lig.atoms = [ ( a[0], a[1], np.asarray ( a[2], float ) ) for a in r.atoms if a[1] != 1 ]
        local = { a[0]: k for k, a in enumerate ( lig.atoms ) }
        iron_names = { iron["name"] for iron in cluster["irons"] }
        for k1, ( n1, z1, xyz1 ) in enumerate ( lig.atoms ):
            if n1 not in iron_names: continue
            for n2, z2, xyz2 in lig.atoms:
                if n2 in iron_names or n2 == n1: continue
                if np.linalg.norm ( np.asarray ( xyz1 ) - np.asarray ( xyz2 ) ) <= FE_S_CLUSTER_BOND:
                    lig.bonds.append ( ( k1, local[n2], 1 ) )
        # . per-atom formal charges: bridging S always -2 (sulfide); the Fe charges are a MIX
        #   of +2/+3 (not all +3) whenever the target core charge needs it -- e.g. HiPIP's
        #   oxidized [4Fe-4S]3+ core is 3x Fe3+ + 1x Fe2+ + 4x S2-, NOT 4x Fe3+ (that would sum
        #   to +4, not +3). Found as a real bug testing the [4Fe-4S] extension (2026-11-17,
        #   1IUA): the old "every Fe is +3" version silently gave the WRONG total charge for
        #   any core that is not achievable with uniform Fe3+, which fed a wrong charge into
        #   the Hessian xTB step downstream (observed: intended -1, actual 0 on the capped
        #   fragment) -- plausibly part of why that calculation failed to converge.
        n_fe, n_s = len ( iron_names ), len ( lig.atoms ) - len ( iron_names )
        target_fe_sum = cluster["charge"] + 2 * n_s                  # . s_charge fixed at -2 each
        n_fe3 = max ( 0, min ( n_fe, target_fe_sum - 2 * n_fe ) )     # . how many Fe are +3 (rest +2)
        fe_names_in_order = [ a[0] for a in lig.atoms if a[0] in iron_names ]
        fe_charges = { name: ( 3 if k < n_fe3 else 2 ) for k, name in enumerate ( fe_names_in_order ) }
        lig.formal_charges = [ fe_charges[a[0]] if a[0] in iron_names else ( -2 if n_s else 0 ) for a in lig.atoms ]
        lig.write_pdb_component ( library_root )
        r.library_name, r.kind, r.missing_heavy = name, "cluster", [ ]
    # . organic ligands: hydrogens and bond orders (chemistry only)
    done_names = { }
    for i in info["ligands"]:
        r = residues[i]
        if r.name not in done_names:
            lig = L.ligand_chemistry ( r.name, r.atoms, ph = ph, bonds = r.bonds, formal_charges = r.formal_charges )
            lig.write_pdb_component ( library_root )
            done_names[r.name] = lig
            report["ligands"].append ( { "name": r.name, "atoms": len ( lig.atoms ), "charge": lig.total_charge } )
        else:
            lig = L.ligand_chemistry ( r.name, r.atoms, ph = ph, bonds = r.bonds, formal_charges = r.formal_charges )
        r.atoms = [ ( a[0], a[1], np.asarray ( a[2], float ) ) for a in lig.atoms ]
        r.library_name, r.kind, r.missing_heavy = r.name.upper ( )[:3], "ligand", [ ]
    analysis.unsupported = [ ]
    for i, label_, missing in info["truncated"]:
        residues[i].missing_heavy = [ ]
    if library_root not in analysis.extra_library_paths:
        analysis.extra_library_paths.insert ( 0, library_root )
    # . build from the PDB components (as prep.build_prepared_system), plus the metal bonds
    kept = [ i for i in range ( len ( residues ) ) if i not in set ( info.get ( "removed", [ ] ) ) ]
    path = prep.write_clean_pdb ( analysis, os.path.join ( work, "prepared.pdb" ), residue_indices = kept )
    if info.get ( "removed" ):
        report["warnings"].append ( "Removed: {}.".format ( ", ".join ( residues[i].label for i in info["removed"] ) ) )
    raw   = PDBFileReader.PathToPDBModel ( path, log = None, useSegmentEntityLabels = True )
    model = PDBFileReader.PathToPDBModel ( path, log = None, useSegmentEntityLabels = True )
    def component_of ( i ):
        segment, component_label = analysis.pdb_labels[i]
        entity = model.childIndex.get ( segment )
        return entity, ( entity.childIndex.get ( component_label ) if entity is not None else None )
    variants = { }
    for i, r in enumerate ( residues ):
        if r.variant is None or i not in analysis.pdb_labels: continue
        entity, component = component_of ( i )
        if component is None: continue
        entity.AddVariant ( PDBModelVariant.WithOptions ( component = component, label = r.variant ) )
        variants[r.label] = r.variant
    for ( i, j, d ) in analysis.disulfides:
        if i not in analysis.pdb_labels or j not in analysis.pdb_labels: continue
        _, left = component_of ( i ); _, right = component_of ( j )
        if left is not None and right is not None:
            model.AddLink ( PDBModelLink.WithOptions ( label = "Disulfide_Bridge", leftComponent = left, rightComponent = right ) )
    model.MakeAtomicModelFromComponentLibrary ( libraryPaths = list ( analysis.extra_library_paths ) + prep.library_paths ( ), log = None )
    model.ExtractAtomData ( raw, log = None )
    ( sequence, atom_mapping ) = model.MakeSequence ( )
    bonds = model.MakeBonds ( atom_mapping ) or [ ]
    atoms = sequence.GatherAtoms ( )
    position = { id ( a ): k for k, a in enumerate ( atoms ) }
    by_key = { ( a.parent.parent.label, a.parent.label, a.label ): k for k, a in enumerate ( atoms ) }
    tuples = [ ( position[id ( b.node1 )], position[id ( b.node2 )], b.type ) for b in bonds ]
    for site in info["metals"]:
        n_same = site.get ( "n_same_element_sites", 1 )
        donor_props = { ( j, name ): _donor_properties ( j, name, d, site["radius"], residues, n_same ) for ( j, name, d ) in site["donors"] }
        n_bondable = sum ( 1 for ( j, name, d ) in site["donors"] if not donor_props[( j, name )][1] and not donor_props[( j, name )][2] )
        if site["model"] == "bonded" and n_bondable < 2:
            site["model"] = "ionic"
            report["warnings"].append ( "{}: only {} protein donor(s) in the file (a site completed by crystal symmetry?): treated as "
                                        "ionic; build the biological assembly for a bonded site.".format ( site["label"], n_bondable ) )
        seg, comp = analysis.pdb_labels[site["residue"]]
        metal_name = residues[site["residue"]].atoms[0][0] if residues[site["residue"]].atoms else None
        m = by_key.get ( ( seg, comp, metal_name ) )
        entry = { "metal": site["label"], "element": site["element"], "model": site["model"], "charge": site["charge"],
                  "multiplicity": site["multiplicity"], "charge_source": site.get ( "charge_source" ), "donors": [ ], "metal_index": m }
        for ( j, name, d ) in site["donors"]:
            dseg, dcomp = analysis.pdb_labels[j]
            k = by_key.get ( ( dseg, dcomp, name ) )
            element, water, weak = donor_props[( j, name )]
            bonded = site["model"] == "bonded" and not water and not weak
            entry["donors"].append ( { "residue": residues[j].label, "atom": name, "distance": round ( d, 3 ), "index": k,
                                       "bonded": bonded, "weak": weak } )
            # . a water bound to a metal is not bonded to it: DYFF has no type for a three-coordinate
            #   water oxygen (a hydroxide would be: the user can change the water to OH- in the Builder)
            if water and site["model"] == "bonded":
                report["warnings"].append ( "{}: the coordinated water {} is kept without a metal-oxygen bond (DYFF has no "
                                            "three-coordinate water type); its interaction is electrostatic.".format ( site["label"], residues[j].label ) )
            # . 2026-11-17: a weak/adventitious contact (distance already beyond WEAK_CONTACT_FACTOR
            #   times the sum of covalent radii -- a crystallization-buffer ion, a surface contact,
            #   the losing side of _arbitrate_shared_donors) is kept in the report (so the user can
            #   see it) but, like water, never gets a hard bond or the generic bond-length target --
            #   see the 9PWM/1XMK findings in metal_reference_db_build_optimize_priority.md.
            if weak and site["model"] == "bonded":
                report["warnings"].append ( "{}: the donor {} at {:.2f} A is a weak/adventitious contact (beyond {}x the sum of "
                                            "covalent radii): kept without a metal-donor bond (electrostatic only).".format (
                                            site["label"], residues[j].label, d, WEAK_CONTACT_FACTOR ) )
            if bonded and m is not None and k is not None:
                tuples.append ( ( m, k, BondType.Single ) )
        report["metal_sites"].append ( entry )
    for cluster in info.get ( "metal_clusters", [ ] ):
        seg, comp = analysis.pdb_labels[cluster["residue"]]
        entry = { "cluster": cluster["label"], "model": "cluster", "charge": cluster["charge"],
                  "multiplicity": cluster["multiplicity"], "irons": [ ] }
        for iron in cluster["irons"]:
            m = by_key.get ( ( seg, comp, iron["name"] ) )
            iron_entry = { "name": iron["name"], "metal_index": m, "donors": [ ] }
            for ( j, name, d ) in iron["donors"]:
                dseg, dcomp = analysis.pdb_labels[j]
                k = by_key.get ( ( dseg, dcomp, name ) )
                iron_entry["donors"].append ( { "residue": residues[j].label, "atom": name, "distance": round ( d, 3 ), "index": k } )
                if m is not None and k is not None:
                    tuples.append ( ( m, k, BondType.Single ) )
            entry["irons"].append ( iron_entry )
        report["metal_clusters"].append ( entry )
    system = System.FromSequence ( sequence, bonds = tuples or None )
    system.coordinates3 = model.MakeCoordinates3 ( None )
    system.label = label or analysis.label or "system"
    if info["truncated"]:
        completed = complete_heavy_atoms ( system )
        report["completed"] = [ system.atoms[i].path for i in completed ]
        report["completed_rotamers"] = place_completed_side_chains ( system, completed )
        if completed:
            report["warnings"].append ( "{} heavy atoms of {} truncated residue(s) were placed geometrically (side-chain "
                                        "rotamer chosen away from the other atoms): minimize and check them.".format ( len ( completed ), len ( info["truncated"] ) ) )
    rng = RandomNumberGenerator.WithSeed ( random_seed ) if random_seed is not None else RandomNumberGenerator.WithRandomSeed ( )
    built = set ( system.coordinates3.undefined or [ ] )            # . hydrogens the builder will place
    BuildHydrogenCoordinates3FromConnectivity ( system, log = None, randomNumberGenerator = rng )
    report["repaired_hydrogens"] = repair_hydrogens ( system )
    report["planar_nh2"] = planarize_conjugated_nh2 ( system, built = built )
    undefined = sorted ( system.coordinates3.undefined or [ ] )
    report["type_overrides"] = type_overrides ( system, report )
    report["hapto_sites"] = hapto_sites ( system )
    for h in report["hapto_sites"]:
        report["warnings"].append ( "{}: {} atom(s) ({}) are eta/hapto-coordinated (e.g. a cyclopentadienyl or arene ring bound "
                                    "as a GROUP, not {} independent sigma donors). DYFF applies a calibrated bond-length offset "
                                    "for this automatically (dyff_edits.HAPTO_BOND_OFFSETS, fit on tmQM eta complexes in "
                                    "general) -- it is not left as plain sigma bonds -- but that generic offset may not be "
                                    "accurate for this specific ligand/metal pair; check the optimized metal-donor distance "
                                    "against a literature reference before trusting it.".format (
                                    h["metal"], h["n"], ", ".join ( h["atoms"] ), h["n"] ) )
    report.update ( atoms = len ( system.atoms ), variants = variants, disulfides = len ( analysis.disulfides ),
                    chain_breaks = len ( analysis.chain_breaks ), undefined = [ system.atoms[i].path for i in undefined ],
                    formal_charge = int ( sum ( getattr ( a, "formalCharge", 0 ) or 0 for a in system.atoms ) ) )
    if undefined:
        report["warnings"].append ( "{} atoms still without coordinates.".format ( len ( undefined ) ) )
    return system, report


_DYFF_LABELS = None

def _dyff_metal_labels ( ):
    """ { element: [ DYFF atom type labels ] } from the dyff-1.0 parameter set. """
    global _DYFF_LABELS
    if _DYFF_LABELS is None:
        import re
        from pdynamo.dyff_edits import dyff_parameter_dir   # EasyHybrid extended set (dyff-1.0-eh)
        path = os.path.join ( dyff_parameter_dir ( "dyff-1.0" ), "atomTypes.yaml" )
        labels = { }
        try:                                                   # rows: - [ "Cu:SPl:+2" , 29 , ... ] (a multi-document YAML)
            for line in open ( path ):
                m = re.match ( r'\s*-\s*\[\s*"([A-Za-z]+:[^"]+)"', line )
                if m: labels.setdefault ( m.group ( 1 ).split ( ":" )[0], [ ] ).append ( m.group ( 1 ) )
        except OSError:
            pass
        _DYFF_LABELS = labels
    return _DYFF_LABELS


_GEOMETRY = { 0: [ "Oct", "Tet", "SPl" ], 1: [ "Oct", "Tet" ], 2: [ "Lin", "Tet" ], 3: [ "Tri", "Tet" ], 4: [ "Tet", "SPl" ],
              5: [ "Oct", "Tet" ], 6: [ "Oct" ] }

def metal_type_label ( element, charge, n_bonds ):
    """ The DYFF type of a metal with this charge and number of bonds (geometry from the
        count; a free ion as an octahedral hydrated ion), or None. """
    labels = _dyff_metal_labels ( ).get ( element, [ ] )
    for geometry in _GEOMETRY.get ( n_bonds, [ "Oct" ] ):
        for want_charge in ( charge, ):
            for label in labels:
                parts = label.split ( ":" )
                if len ( parts ) >= 3 and parts[1] == geometry and parts[2] == "{:+d}".format ( int ( want_charge ) ): return label
    for label in labels:                                   # any type of that charge
        parts = label.split ( ":" )
        if len ( parts ) >= 3 and parts[2] == "{:+d}".format ( int ( charge ) ): return label
    return labels[0] if labels else None


def type_overrides ( system, report ):
    """ { metal atom index: DYFF label } for every metal site (the DYFF pattern typer has no
        free-ion type for most metals and none for a metal with a single bond): see
        session._apply_manual_atom_type_overrides. """
    nb = { }
    for i, j in system.connectivity.bondIndices: nb.setdefault ( i, [ ] ).append ( j ); nb.setdefault ( j, [ ] ).append ( i )
    out = { }
    for site in report.get ( "metal_sites", [ ] ):
        m = site.get ( "metal_index" )
        if m is None: continue
        # . geometry from the coordination number (donors in the file, a coordinated water
        #   included even though it is not bonded), not from the bonds of the model
        coordination = len ( site.get ( "donors", [ ] ) ) if site.get ( "model" ) == "bonded" else 0
        label = metal_type_label ( site["element"], site["charge"], max ( coordination, len ( nb.get ( m, [ ] ) ) ) )
        if label: out[m] = label
        # . donors left untyped by the extra metal bond (a carboxylate O- of Asp/Glu bonded to
        #   the metal, a hydroxide): fallback types, used only for untyped atoms (2026-10-08:
        #   every bonded site with an Asp/Glu donor failed DYFF typing)
        for k in nb.get ( m, [ ] ):
            fallback = _DONOR_FALLBACK.get ( _element ( system.atoms[k].atomicNumber ) )
            if fallback and k not in out:
                out[k] = fallback ( len ( nb.get ( k, [ ] ) ) ) if callable ( fallback ) else fallback
    # . Fe-S clusters: each Fe reuses the mononuclear "Fe:Tet:+2" type (the real, mixed/
    #   delocalized formal charge of a cluster Fe has no DYFF label of its own; the atom's
    #   actual formal charge, set in build(), carries the real +3/-2 bookkeeping independently
    #   of this type's "+2" tag -- see build()'s own comment). The bridging sulfide(s) get the
    #   dedicated "S:Tet:+2:fs" type (atomTypes.yaml), NOT the Cys-thiolate fallback above,
    #   which assumes a C-S bond this atom does not have; distinguished from a terminal Cys
    #   donor by having ONLY cluster-Fe neighbours (a thiolate also has a C neighbour).
    #   ( "force", label ): the pattern typer successfully (but WRONGLY) matches a bridging
    #   sulfide against its generic divalent-S pattern on its own (2 bonds, same as a
    #   thiolate -- it has no notion of "but both neighbours are metals"), so it is never
    #   left untyped for the plain-string override above to catch; MMModelDYFFEdited.
    #   BuildModel's type_atoms() gives this sentinel a separate, ALWAYS-wins pass.
    for cluster in report.get ( "metal_clusters", [ ] ):
        iron_indices = { iron["metal_index"] for iron in cluster["irons"] if iron.get ( "metal_index" ) is not None }
        for iron in cluster["irons"]:
            m = iron.get ( "metal_index" )
            if m is None: continue
            out[m] = "Fe:Tet:+2"
            for k in nb.get ( m, [ ] ):
                if k in iron_indices or k in out: continue
                if system.atoms[k].atomicNumber == 16 and all ( n in iron_indices for n in nb.get ( k, [ ] ) ):
                    out[k] = ( "force", "S:Tet:+2:fs" )
                else:
                    fallback = _DONOR_FALLBACK.get ( _element ( system.atoms[k].atomicNumber ) )
                    if fallback: out[k] = fallback ( len ( nb.get ( k, [ ] ) ) ) if callable ( fallback ) else fallback
    return out


def hapto_sites ( system ):
    """ [ { "metal", "element", "atoms", "n", "groups" } ] for every metal site that
        pdynamo.metal_geometry.perceive_system already classifies as eta/hapto-coordinated (a
        cyclopentadienyl, arene or similar ring/cluster ligand bonded to the metal as a GROUP,
        not as N independent sigma donors) in an ALREADY BUILT system.
        2026-11-18: dyff_edits.py's MMModelDYFFEdited._preset_metal_geometry() already runs this
        SAME classification and applies a per-element empirical bond-length offset
        (dyff_edits.HAPTO_BOND_OFFSETS, calibrated on tmQM eta complexes) during DefineMMModel --
        but silently: dyff_prep itself never told the caller a site was eta-coordinated (no
        warning, no report field), so a hapto site looked, in the preparation report, identical
        to a correctly-modelled classical one (found investigating the ferrocene finding of
        metal_reference_db's build_optimize_metal_complexes.py: the 10 Fe-C bonds elongate by
        +0.18 A after optimisation even though _hapto_bonds IS populated and the offset IS
        applied -- the generic per-element offset is simply not accurate enough for this specific
        ligand, see docs/dyff_pipeline_methodology.md section 5). This function re-runs the SAME
        classification purely to SURFACE it (build()'s report["warnings"]/["hapto_sites"]) -- it
        changes no physics, only visibility, so a user/script can decide whether the generic
        offset is trustworthy for their specific case instead of discovering the gap by hand. """
    from pdynamo.metal_geometry import perceive_system
    out = [ ]
    try:
        info = perceive_system ( system )
    except Exception:
        return out
    for m, site in info.items ( ):
        if not site.get ( "hapto" ): continue
        atom = system.atoms[m]
        element = atom.symbol if hasattr ( atom, "symbol" ) else _element ( atom.atomicNumber )
        hapto_atoms = site.get ( "hapto_atoms", [ ] )
        out.append ( { "metal": atom.path, "element": element, "atoms": [ system.atoms[c].path for c in hapto_atoms ],
                       "n": len ( hapto_atoms ), "groups": [ len ( g ) for g in site["sites"] if len ( g ) > 1 ] } )
    return out


def site_groups ( system, report ):
    """ { metal atom index: { "charge", "multiplicity", "model" } } of the bonded sites and
        the Fe atoms of a Fe-S cluster (one entry PER Fe) -- for residue_library.
        rest_parameters (charge/spin of the site's group). A cluster's Fe atoms share one
        connected capped subsystem (their own Fe-S bonds connect them), so rest_parameters'
        multiplicity_of() already sums the per-Fe entries below correctly without any change
        there: giving every Fe multiplicity=1 (no unpaired electrons of its OWN) makes the
        WHOLE cluster's xTB calculation run at the antiferromagnetically-coupled diamagnetic
        ground state (mult=1) -- see _FE_S_CLUSTER_DEFAULTS for why that is an approximation. """
    out = { }
    for s in report.get ( "metal_sites", [ ] ):
        if s.get ( "metal_index" ) is not None:
            out[s["metal_index"]] = { "charge": s["charge"], "multiplicity": s["multiplicity"], "model": s["model"] }
    for cluster in report.get ( "metal_clusters", [ ] ):
        for iron in cluster["irons"]:
            if iron.get ( "metal_index" ) is not None:
                out[iron["metal_index"]] = { "charge": 3, "multiplicity": 1, "model": "cluster" }
    return out


# . DYFF type of a metal donor left untyped, by element (bent/pyramidal O and S, N by its
#   number of bonds including the metal one)
_DONOR_FALLBACK = { "O": "O:Tet", "S": "S:Tet:+2", "Se": "Se:Tet:+2",
                    "N": lambda n: "N:Tet" if n >= 4 else "N:Res" }


def sites_from_system ( system, multiplicities = None ):
    """ ( type_overrides, site_states ) of the metal atoms of an already built system,
        read from the structure itself rather than from a preparation report -- so a
        system edited afterwards (Builder: a coordinated water made a bonded hydroxide,
        a donor added or removed) can get DYFF + residue library again.
          charge       : the atom's formal charge (the METALS default when it has none);
          multiplicity : multiplicities[atom path] (e.g. kept from the preparation), else
                         the METALS default;
          model        : "bonded" when the metal has bonds, else "ionic";
          DYFF type    : from the charge and the coordination number = bonded neighbours
                         + unbonded water oxygens in contact (as in type_overrides). """
    multiplicities = multiplicities or { }
    nb = { }
    for i, j in system.connectivity.bondIndices: nb.setdefault ( i, [ ] ).append ( j ); nb.setdefault ( j, [ ] ).append ( i )
    xyz = None
    overrides, states = { }, { }
    for atom in system.atoms:
        element = _element ( atom.atomicNumber )
        if element not in METALS: continue
        bonded = nb.get ( atom.index, [ ] )
        # . Fe-S cluster member (2026-11-17): a bridging-sulfide neighbour (itself bonded to
        #   MORE THAN ONE Fe) means this Fe is part of a cluster core, not a mononuclear site
        #   -- the generic single-ion charge/geometry lookup below does not apply. Re-derives
        #   the same typing decision build()/type_overrides() made when the system was first
        #   prepared (Fe:Tet:+2 / S:Tet:+2:fs / charge +3, mult=1 per Fe -- see
        #   _FE_S_CLUSTER_DEFAULTS for why that is an approximation), from connectivity alone,
        #   since this function re-types an ALREADY BUILT system (no fresh analyze() report).
        if element == "Fe" and any ( system.atoms[k].atomicNumber == 16 and
                                     sum ( 1 for n in nb.get ( k, [ ] ) if system.atoms[n].atomicNumber == 26 ) > 1
                                     for k in bonded ):
            overrides[atom.index] = "Fe:Tet:+2"
            for k in bonded:
                if system.atoms[k].atomicNumber == 16 and all ( system.atoms[n].atomicNumber == 26 for n in nb.get ( k, [ ] ) ):
                    overrides[k] = ( "force", "S:Tet:+2:fs" )   # . see type_overrides()'s identical comment
            states[atom.index] = { "charge": 3, "multiplicity": 1, "model": "cluster" }
            continue
        # . 2026-11-17: the specific PDB code (e.g. "CU1", "FE2") a build() from analyze() would
        #   have consulted via METALS_BY_CODE is no longer directly available here (this
        #   re-derives from an ALREADY BUILT system, not a fresh PDB import) -- recovered from
        #   atom.path ("entity:resName.number:atomName", see test_specific_pdb_code_overrides_...)
        #   so a system built, saved and reloaded (or edited in the Builder) keeps the same
        #   non-generic default instead of silently reverting to METALS[element] on re-typing.
        res_code = atom.path.split ( ":" )[1].split ( "." )[0] if ":" in atom.path else None
        charge, mult, radius, _ = METALS_BY_CODE.get ( res_code, METALS[element] )
        charge = int ( getattr ( atom, "formalCharge", 0 ) or 0 ) or charge
        mult   = int ( multiplicities.get ( atom.path, mult ) )
        if xyz is None:
            xyz = np.array ( [ [ system.coordinates3[k, c] for c in range ( 3 ) ] for k in range ( len ( system.atoms ) ) ] )
        waters = 0
        for other in system.atoms:
            if other.atomicNumber != 8 or other.index in bonded: continue
            heavy = [ k for k in nb.get ( other.index, [ ] ) if system.atoms[k].atomicNumber != 1 ]
            if heavy or len ( nb.get ( other.index, [ ] ) ) != 2: continue                  # only a water oxygen
            if np.linalg.norm ( xyz[other.index] - xyz[atom.index] ) <= radius + DONORS["O"] + COORDINATION_SLACK: waters += 1
        label = metal_type_label ( element, charge, len ( bonded ) + waters )
        if label: overrides[atom.index] = label
        # . donors the pattern typer cannot type with the extra metal bond (e.g. a
        #   hydroxide O- bonded to the metal and to its H): overrides are used only for
        #   atoms left untyped, so the typer's own type wins whenever it has one
        for k in bonded:
            donor = system.atoms[k]
            n_bonds = len ( nb.get ( k, [ ] ) )
            fallback = _DONOR_FALLBACK.get ( _element ( donor.atomicNumber ) )
            if fallback and k not in overrides:
                overrides[k] = fallback ( n_bonds ) if callable ( fallback ) else fallback
        states[atom.index] = { "charge": charge, "multiplicity": mult, "model": "bonded" if bonded else "ionic" }
    return overrides, states
