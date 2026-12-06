"""
Preparo direto para DYFF + biblioteca de residuos, sem OPLS (src/pdynamo/dyff_prep.py),
com a base de metaloproteinas (tests/data/metalloproteins).

  1) 1ZNF (Zn Cys2His2): sitio detectado com os 4 doadores; as capas ACE/NH2,
     ligadas covalentemente, sao detectadas e podem ser removidas; o sistema tem as
     ligacoes Zn-doador, as Cys sao tiolato (sem HG), as His sem H no N ligado;
  2) residuo truncado (ubiquitina com a cadeia lateral de uma Lys cortada): os
     atomos faltantes sao recolocados com comprimentos de ligacao razoaveis;
  3) controle sem metal (1UBQ): nenhum sitio.
"""
import contextlib
import io
import os
import sys

import numpy as np
import pytest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_TESTS_DIR)
for p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "src", "graphics_engine", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
DATA = os.path.join(_TESTS_DIR, "data", "metalloproteins")
pytest.importorskip("pBabel")


def _import(path):
    import pBabel  # noqa: F401
    from pBabel import ImportSystem
    with contextlib.redirect_stdout(io.StringIO()):
        return ImportSystem(path, log=None)


def _neighbours(system):
    nb = {}
    for i, j in system.connectivity.bondIndices:
        nb.setdefault(i, []).append(j)
        nb.setdefault(j, []).append(i)
    return nb


def test_zinc_finger_site():
    from pdynamo import dyff_prep as DP
    info = DP.analyze(_import(os.path.join(DATA, "1ZNF.pdb")))
    residues = info["analysis"].residues
    assert len(info["metals"]) == 1
    site = info["metals"][0]
    assert site["element"] == "Zn" and site["model"] == "bonded"
    donors = sorted((residues[j].library_name, n) for j, n, d in site["donors"])
    assert donors == [("CYS", "SG"), ("CYS", "SG"), ("HIS", "NE2"), ("HIS", "NE2")]
    assert sorted(residues[i].name for i in info["covalent"]) == ["ACE", "NH2"]
    with pytest.raises(ValueError):
        DP.build(info)                                         # caps not removed
    DP.remove_residues(info, info["covalent"])
    DP.apply_site_protonation(info)
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    assert not report["undefined"]
    s = report["metal_sites"][0]
    nb = _neighbours(system)
    zn = s["metal_index"]
    assert sorted(system.atoms[k].label for k in nb[zn]) == ["NE2", "NE2", "SG", "SG"]
    for k in nb[zn]:
        hydrogens = [h for h in nb[k] if system.atoms[h].atomicNumber == 1]
        assert not hydrogens                                   # thiolate S, unprotonated N
    assert DP.site_groups(system, report)[zn]["multiplicity"] == 1


def test_2fe2s_cluster_site():
    """ 6LK1 (ferredoxin I, 0.90 A, two [2Fe-2S] clusters): the Fe-S cluster core (2026-11-17
        support, fraglib/reports/fraglib_status.md) is recognized and built as a UNIT, not
        flagged as an unsupported metal cofactor -- its internal Fe-S bonds (by distance,
        not a fixed per-component table) and its 4 terminal Cys-SG donors (2 per Fe) are
        found, the Cys are deprotonated, and the whole thing builds into a real system with
        no untyped atom (the bridging sulfide needs a FORCED type override, since the DYFF
        pattern typer matches a bridging S against its generic divalent-S pattern on its own,
        same as a thiolate -- see dyff_edits.MMModelDYFFEdited.BuildModel). """
    from pdynamo import dyff_prep as DP
    info = DP.analyze(_import(os.path.join(DATA, "6LK1.pdb")))
    assert not info["metal_cofactors"]                             # NOT the old "not supported" bucket
    assert len(info["metal_clusters"]) == 2                        # chains A and B
    cluster = info["metal_clusters"][0]
    assert cluster["charge"] == 2 and cluster["multiplicity"] == 1
    assert len(cluster["irons"]) == 2
    residues = info["analysis"].residues
    for iron in cluster["irons"]:
        donors = sorted(residues[j].library_name for j, n, d in iron["donors"])
        assert donors == ["CYS", "CYS"]                            # 2 Cys-SG per Fe
    DP.apply_site_protonation(info)
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    assert not report["undefined"]
    nb = _neighbours(system)
    cluster_report = report["metal_clusters"][0]
    fe_indices = [iron["metal_index"] for iron in cluster_report["irons"]]
    bridges = set()
    for fe in fe_indices:
        bridges |= {k for k in nb[fe] if system.atoms[k].atomicNumber == 16
                    and all(n in fe_indices for n in nb[k])}
    assert len(bridges) == 2                                       # the cluster's own 2 bridging S
    assert fe_indices[1] in nb[bridges.pop()]                       # both bridges reach the OTHER Fe too
    overrides = DP.type_overrides(system, report)
    assert all(overrides[fe] == "Fe:Tet:+2" for fe in fe_indices)
    bridge_overrides = {k: v for k, v in overrides.items() if system.atoms[k].atomicNumber == 16
                         and all(n in fe_indices for n in nb[k])}
    assert all(v == ("force", "S:Tet:+2:fs") for v in bridge_overrides.values())
    site_states = DP.site_groups(system, report)
    # . multiplicity_of() in residue_library.rest_parameters sums (multiplicity - 1) of every
    #   metal in a group: BOTH Fe at mult=1 (no unpaired electrons of their own) -> the whole
    #   cluster's xTB subsystem runs at mult=1 (the approximate diamagnetic ground state).
    assert all(site_states[fe]["multiplicity"] == 1 for fe in fe_indices)


def test_4fe4s_cubane_site():
    """ 1IUA (HiPIP, 0.80 A, oxidized [4Fe-4S] cubane): EXPERIMENTAL extension (2026-11-17) of
        the same cluster support to a bigger core (4 Fe, bridging S bonded to 3 Fe each instead
        of 2) -- added to see whether the generic, composition/distance-based machinery holds up
        on a THIRD, untuned case, not because the known calibration gaps (atomTypes.yaml's
        S:Tet:+2:fs Bond Angle; see _FE_S_CLUSTER_DEFAULTS) are resolved.

        Also covers a real bug this extension caught: build()'s old per-atom charge split
        assumed every cluster Fe is formally +3, which only happens to give the right TOTAL
        charge for a core achievable with uniform Fe3+ (true for [2Fe-2S]2+, NOT true for
        HiPIP's oxidized [4Fe-4S]3+, which is 3x Fe3+ + 1x Fe2+ -- 4x Fe3+ would sum to +4, not
        +3). Confirmed by running the real "Prepare DYFF System" pipeline: the old formula gave
        the Hessian step the WRONG fragment charge (0 instead of -1), and xtb's SCF failed to
        converge; fixed, it ran to completion in gas phase (see residue_library's cluster
        solvent fallback) with no error. """
    from pdynamo import dyff_prep as DP
    info = DP.analyze(_import(os.path.join(DATA, "1IUA.pdb")))
    assert not info["metal_cofactors"]
    assert len(info["metal_clusters"]) == 1
    cluster = info["metal_clusters"][0]
    assert cluster["charge"] == 3 and cluster["multiplicity"] == 2
    assert len(cluster["irons"]) == 4
    residues = info["analysis"].residues
    for iron in cluster["irons"]:
        donors = sorted(residues[j].library_name for j, n, d in iron["donors"])
        assert donors == ["CYS"]                                      # 1 Cys-SG per Fe (not 2, unlike 6LK1)
    DP.apply_site_protonation(info)
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    assert not report["undefined"]
    nb = _neighbours(system)
    cluster_report = report["metal_clusters"][0]
    fe_indices = [iron["metal_index"] for iron in cluster_report["irons"]]
    # . per-atom formal charges: 3 Fe at +3, 1 at +2 (the mixed-valence split the bug fix added),
    #   every bridging S at -2, summing to the cluster's own core charge (+3)
    fe_charges = sorted(int(getattr(system.atoms[fe], "formalCharge", 0) or 0) for fe in fe_indices)
    assert fe_charges == [2, 3, 3, 3]
    bridges = set()
    for fe in fe_indices:
        bridges |= {k for k in nb[fe] if system.atoms[k].atomicNumber == 16
                    and all(n in fe_indices for n in nb[k])}
    assert len(bridges) == 4                                          # the cubane's own 4 bridging S (each bonds 3 of the 4 Fe)
    assert all(int(getattr(system.atoms[s], "formalCharge", 0) or 0) == -2 for s in bridges)
    assert sum(fe_charges) + sum(-2 for _ in bridges) == cluster["charge"]
    overrides = DP.type_overrides(system, report)
    assert all(overrides[fe] == "Fe:Tet:+2" for fe in fe_indices)      # same approximate type for every Fe
    assert all(overrides[s] == ("force", "S:Tet:+2:fs") for s in bridges)


def test_truncated_residue_is_completed(tmp_path):
    from pdynamo import dyff_prep as DP
    lines = open(os.path.join(DATA, "1UBQ.pdb")).read().splitlines()
    # . Lys 6: keep N CA C O CB, drop CG CD CE NZ; drop the waters
    cut = [l for l in lines if l.startswith(("ATOM", "HETATM")) and not (l[17:20] == "LYS" and l[22:26].strip() == "6" and l[12:16].strip() in ("CG", "CD", "CE", "NZ"))
           and l[17:20] != "HOH"]
    path = tmp_path / "ubq_cut.pdb"
    path.write_text("\n".join(cut) + "\nEND\n")
    info = DP.analyze(_import(str(path)))
    assert [m for _, l, m in info["truncated"] if l.endswith("LYS.6")] == [["CG", "CD", "CE", "NZ"]]
    assert not info["metals"]
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    assert len(report["completed"]) == 4 and not report["undefined"]
    x = np.array([[system.coordinates3[a, k] for k in range(3)] for a in range(len(system.atoms))])
    idx = {a.label: a.index for a in system.atoms if a.path.split(":")[1] == "LYS.6"}
    for a, b in (("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ")):
        assert 1.3 < np.linalg.norm(x[idx[a]] - x[idx[b]]) < 1.7
    # . nothing placed on top of another atom
    others = [i for i in range(len(x)) if i not in idx.values()]
    for name in ("CG", "CD", "CE", "NZ"):
        assert np.min(np.linalg.norm(x[others] - x[idx[name]], axis=1)) > 0.9


def test_unrecognized_metal_is_flagged_not_silently_dropped(tmp_path):
    """ A transition-metal ion METALS has no entry for (e.g. an engineered/rare
        metalloprotein, Rh here) must not disappear into "metals": [] with no trace --
        it is reported separately so cmd_metals / the Prepare DYFF dialog can warn the
        user instead of silently treating it as an inert point ion. Rh (not Ru): Ru was
        added to METALS on 2026-11-17 (metal_reference_db's mrdb0007 exposed it as
        unrecognized, now fixed) and is no longer a valid example of an unsupported metal. """
    from pdynamo import dyff_prep as DP
    lines = open(os.path.join(DATA, "1UBQ.pdb")).read().splitlines()
    cut = [l for l in lines if l.startswith(("ATOM", "HETATM")) and l[17:20] != "HOH"]
    # . column-exact HETATM line: a real single-atom metal line (1ZNF's zinc) with only
    #   same-width substitutions (element ZN -> RH, chain A -> X so resSeq 27 cannot
    #   collide with a real 1UBQ residue), not hand-counted columns.
    zn_line = "HETATM  425 ZN    ZN A  27      -2.880  -3.408  -1.345  1.00  0.00          ZN"
    cut.append(zn_line.replace("ZN", "RH").replace(" A  27", " X  27"))
    path = tmp_path / "ubq_rh.pdb"
    path.write_text("\n".join(cut) + "\nEND\n")
    info = DP.analyze(_import(str(path)))
    assert not info["metals"]                                    # not mistaken for a known site
    assert [e for _, _, e in info["unrecognized_metals"]] == ["Rh"]
    # . an alkali/alkaline-earth ion the preparation already treats as an ordinary,
    #   correctly-unflagged point charge must NOT be caught by the same check
    assert not DP._TRANSITION_OR_F_BLOCK & { 11, 19, 12, 20 }     # Na, K, Mg, Ca


def _hetatm_line(serial, name, resname, chain, resseq, x, y, z, element, occ=1.00, temp=0.00):
    """ A column-exact synthetic PDB HETATM line (same field widths as every other
        synthetic-PDB test in this file), built from scratch rather than by string-slicing
        an existing line -- needed here because the tests below place atoms at specific,
        controlled distances, not just substitute an element/resName in place. """
    return "HETATM{:5d} {:<4s} {:>3s} {:1s}{:4d}    {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}          {:>2s}".format(
        serial, name, resname, chain, resseq, x, y, z, occ, temp, element)


def test_ru_and_pd_now_recognized(tmp_path):
    """ Ru and Pd were added to METALS on 2026-11-17 (metal_reference_db's mrdb0007
        Ru(NH3)6Cl3 and mrdb0008 K2PdCl4 exposed them as "unrecognized_metals" during the
        16-isolated-complex comparison) -- charge/multiplicity are the literature-verified
        values of those exact two reference structures (Ru(III) low-spin d5 S=1/2; Pd(II)
        d8 square-planar diamagnetic), not a guess. """
    from pdynamo import dyff_prep as DP
    lines = [
        _hetatm_line(1, "RU  ", "RU ", "X", 1, 0.0, 0.0, 0.0, "RU"),
        _hetatm_line(2, "PD  ", "PD ", "Y", 1, 20.0, 0.0, 0.0, "PD"),
    ]
    path = tmp_path / "ru_pd.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    info = DP.analyze(_import(str(path)))
    by_element = {s["element"]: s for s in info["metals"]}
    assert set(by_element) == {"Ru", "Pd"}
    assert (by_element["Ru"]["charge"], by_element["Ru"]["multiplicity"]) == (3, 2)
    assert (by_element["Pd"]["charge"], by_element["Pd"]["multiplicity"]) == (2, 1)
    assert not info["unrecognized_metals"]


def test_weak_contact_heuristic():
    """ A donor well beyond the sum of covalent radii is flagged "weak" regardless of
        context (HARD_WEAK_CONTACT_FACTOR) -- excluded from the >=2 "bondable" donors a site
        needs to stay "bonded", and never gets a hard bond in build(). A normal bond, or a
        borderline-long one on a structure with few sites of that element, is not. """
    from pdynamo import dyff_prep as DP
    mn_radius = DP.METALS["Mn"][2]
    ideal_o = mn_radius + DP.DONORS["O"]
    assert not DP._is_weak_contact(mn_radius, "O", ideal_o * 1.05)   # a normal bond: NOT weak
    assert not DP._is_weak_contact(mn_radius, "O", ideal_o * 1.05, n_same_element_sites=7)
    # . a Zn-S bond at a typical crystallographic distance must NOT be caught
    zn_radius = DP.METALS["Zn"][2]
    assert not DP._is_weak_contact(zn_radius, "S", 2.30)
    # . unambiguously long (beyond HARD_WEAK_CONTACT_FACTOR): weak regardless of redundancy
    assert DP._is_weak_contact(mn_radius, "O", ideal_o * 1.35, n_same_element_sites=1)


def test_weak_contact_soft_threshold_needs_redundant_element():
    """ The real, opposite cases found in this same re-validation pass: 9PWM has a Mn-O/Mn-N
        "donor" at 2.42/2.51 A (ratio 1.18-1.20) that IS adventitious -- but that structure
        also has 7 Mn2+ ions total (overwhelmingly likely crystallization/cryoprotection
        ions, not 7 independent catalytic sites). 2KAU (dinickel urease) has a Ni-His272:NE2
        at 2.310 A (ratio 1.185, INSIDE the 9PWM range) that is a real, essential catalytic
        bond -- but that structure only has 2 Ni (the normal count for this genuine cofactor).
        A ratio-only cutoff cannot tell these apart (found testing exactly this); gating the
        soft threshold on element redundancy (MANY_SAME_ELEMENT_SITES or more sites of that
        element) does: same ratio, different verdict, depending on n_same_element_sites. """
    from pdynamo import dyff_prep as DP
    mn_radius = DP.METALS["Mn"][2]
    ni_radius = DP.METALS["Ni"][2]
    # . 9PWM: ratio ~1.18-1.20, 7 Mn sites -> weak
    assert DP._is_weak_contact(mn_radius, "O", 2.42, n_same_element_sites=7)
    assert DP._is_weak_contact(mn_radius, "N", 2.51, n_same_element_sites=7)
    # . 2KAU: ratio ~1.185 (same range), only 2 Ni sites -> NOT weak (the real bond)
    assert not DP._is_weak_contact(ni_radius, "N", 2.310, n_same_element_sites=2)
    # . the SAME 2KAU distance, hypothetically on a structure with many redundant Ni, WOULD
    #   be flagged -- confirms the gate is really about redundancy, not the element itself
    assert DP._is_weak_contact(ni_radius, "N", 2.310, n_same_element_sites=DP.MANY_SAME_ELEMENT_SITES)


def test_weak_contact_site_downgraded_in_build():
    """ End-to-end on the real 1ZNF zinc-finger fixture: with 3 of its 4 real donors' distances
        overridden to an UNAMBIGUOUSLY long distance (beyond HARD_WEAK_CONTACT_FACTOR, so it
        does not depend on element redundancy -- 1ZNF has exactly 1 Zn site), only 1 donor
        remains "bondable" (<2) and build() downgrades the site from "bonded" to "ionic" --
        the same mechanism that fixed 9PWM's spurious Mn over-compression. Distances are
        overridden on the already-detected donors (same residues/atoms as
        test_zinc_finger_site), not new synthetic chemistry, since _donor_properties() only
        ever reads the "d" already stored in site["donors"]. """
    from pdynamo import dyff_prep as DP
    info = DP.analyze(_import(os.path.join(DATA, "1ZNF.pdb")))
    DP.remove_residues(info, info["covalent"])
    site = info["metals"][0]
    assert len(site["donors"]) == 4
    assert site["n_same_element_sites"] == 1                          # 1ZNF has a single Zn site
    j0, n0, d0 = site["donors"][0]
    # . 3.0 A is beyond HARD_WEAK_CONTACT_FACTOR x the ideal sum of covalent radii for BOTH
    #   donor elements here (S: ideal 2.27, hard threshold 2.95; N: ideal 1.93, hard threshold
    #   2.51) -- unambiguous regardless of n_same_element_sites, unlike the softer
    #   WEAK_CONTACT_FACTOR range tested in test_weak_contact_soft_threshold_needs_redundant_element.
    weak_distance = 3.0
    site["donors"] = [(j0, n0, d0)] + [(j, n, weak_distance) for (j, n, _) in site["donors"][1:]]
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    out = report["metal_sites"][0]
    assert out["model"] == "ionic"                                   # downgraded: only 1 real bondable donor left
    assert sum(1 for d in out["donors"] if d["weak"]) == 3
    assert all(not d["bonded"] for d in out["donors"])                 # ionic site: no hard bonds at all


def test_multi_metal_donor_arbitration():
    """ Two independently-detected metal sites claiming the SAME donor atom (1XMK: two
        adjacent Cd2+ sharing one Cys304 SG) keep the hard bond only for the NEARER metal --
        the root cause of 1XMK's spurious Cd-S bond breaking (2.61 -> 4.10 A) during
        optimisation, where the farther Cd's strong bond target pulled against the nearer
        Cd's, and one of the two lost. """
    from pdynamo import dyff_prep as DP
    metals = [
        {"donors": [(5, "SG", 2.55), (6, "SG", 2.40)]},    # site 0 shares (5, "SG") with site 1
        {"donors": [(5, "SG", 2.40), (7, "SG", 2.50)]},    # site 1 is nearer to (5, "SG")
    ]
    DP._arbitrate_shared_donors(metals)
    assert metals[0]["donors"] == [(6, "SG", 2.40)]                   # lost the shared, farther claim
    assert metals[1]["donors"] == [(5, "SG", 2.40), (7, "SG", 2.50)]   # kept: it was nearer


def test_coordination_signature_table_and_lookup(tmp_path):
    """ The coordination-signature table (built from metal_reference_db's individually-
        verified entries by DYFF_validation/scripts/build_metal_coordination_signatures.py)
        has real entries for Ru/Pd consistent with the METALS defaults added for them, AND
        can override a case where the signature-implied charge/multiplicity genuinely
        differs from the generic per-element default: a hexaaquo Fe(II) (6 water O donors,
        high-spin S=2) vs. METALS["Fe"]'s own generic default of Fe(III) high-spin S=5/2. """
    from pdynamo import dyff_prep as DP
    table = DP._coordination_signature_table()
    assert table["Ru:N"]["charge"] == 3 and table["Ru:N"]["multiplicity"] == 2
    assert table["Pd:Cl"]["charge"] == 2 and table["Pd:Cl"]["multiplicity"] == 1
    assert table["Fe:O"]["charge"] == 2 and table["Fe:O"]["multiplicity"] == 5    # mrdb0001, FeSO4.7H2O
    # . end-to-end: a bare "FE" (no PDB code override) with 6 water-O donors picks up the
    #   signature's Fe(II)/mult5, NOT METALS["Fe"]'s own generic Fe(III)/mult6
    assert DP.METALS["Fe"][:2] == (3, 6)
    offsets = [(2.05, 0, 0), (-2.05, 0, 0), (0, 2.05, 0), (0, -2.05, 0), (0, 0, 2.05), (0, 0, -2.05)]
    lines = [_hetatm_line(1, "FE  ", "FE ", "X", 1, 0.0, 0.0, 0.0, "FE")]
    for n, (x, y, z) in enumerate(offsets, start=2):
        lines.append(_hetatm_line(n, "O   ", "HOH", "X", n, x, y, z, "O"))
    path = tmp_path / "fe_hexaaquo.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    info = DP.analyze(_import(str(path)))
    assert len(info["metals"]) == 1
    site = info["metals"][0]
    assert (site["charge"], site["multiplicity"]) == (2, 5)
    assert site.get("charge_source") == "coordination_signature"


def test_specific_pdb_code_overrides_generic_element_default(tmp_path):
    """ A PDB HETATM code that already states a specific oxidation state (CU1 = Cu(I), FE2 =
        Fe(II)) must win over the generic per-element METALS default (Cu(II), Fe(III)) --
        before this fix (2026-11-17) analyze() only ever looked at the atomic number, so a
        structure that had already disambiguated the oxidation state via its own component
        choice was silently overridden regardless. Found at scale (n=20, 100% mismatch) in the
        metal_reference_db bulk crosscheck (DYFF_validation/protocols/
        metal_reference_db_bulk_crosscheck.md) before this was fixed. """
    from pdynamo import dyff_prep as DP
    lines = open(os.path.join(DATA, "1UBQ.pdb")).read().splitlines()
    cut = [l for l in lines if l.startswith(("ATOM", "HETATM")) and l[17:20] != "HOH"]
    zn_line = "HETATM  425 ZN    ZN A  27      -2.880  -3.408  -1.345  1.00  0.00          ZN"
    # . column-exact substitutions only (atom name cols 13-16, resName cols 18-20, element cols
    #   77-78) -- CU1/FE2 fit the resName field exactly as "ZN" does, no column shift
    cu1_line = zn_line[:12] + "CU  " + zn_line[16] + "CU1" + zn_line[20:76] + "CU"
    fe2_line = zn_line[:12] + "FE  " + zn_line[16] + "FE2" + zn_line[20:76] + "FE"
    assert len(cu1_line) == len(zn_line) == len(fe2_line)
    for line, element, charge, mult in ((cu1_line, "Cu", 1, 1), (fe2_line, "Fe", 2, 5)):
        path = tmp_path / f"ubq_{element.lower()}.pdb"
        path.write_text("\n".join(cut + [line.replace(" A  27", " X  27")]) + "\nEND\n")
        info = DP.analyze(_import(str(path)))
        assert len(info["metals"]) == 1
        site = info["metals"][0]
        assert (site["element"], site["charge"], site["multiplicity"]) == (element, charge, mult)
        # . survives a full build() -> re-derivation from the built system (sites_from_system,
        #   used when an already-built/saved system is re-typed, e.g. after a Builder edit),
        #   not just the fresh-from-PDB analyze() path
        with contextlib.redirect_stdout(io.StringIO()):
            system, report = DP.build(info)
        _, states = DP.sites_from_system(system)
        rederived = [s for a, s in states.items() if DP._element(system.atoms[a].atomicNumber) == element]
        assert rederived and all((s["charge"], s["multiplicity"]) == (charge, mult) for s in rederived)
    # . the GENERIC codes (bare "ZN"/"CU"/"FE") are unaffected -- same default as always
    assert DP.METALS_BY_CODE.get("ZN") is None
    assert DP.METALS["Cu"][:2] == (2, 2) and DP.METALS["Fe"][:2] == (3, 6)


def test_untyped_metal_gets_a_type():
    """ Free Ca2+ (calmodulin, ionic sites) has no DYFF pattern: the preparation's type
        overrides make MMModelDYFFEdited type it ("Ca:Oct:+2"); without them typing fails. """
    from pdynamo import dyff_prep as DP
    from pdynamo.dyff_edits import dyff_model
    from pMolecule.MMModel.MMModelError import MMModelError
    info = DP.analyze(_import(os.path.join(DATA, "1CLL.pdb")))
    assert {s["element"] for s in info["metals"]} == {"Ca"} and all(s["model"] == "ionic" for s in info["metals"])
    DP.remove_residues(info, info["covalent"])
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    assert set(report["type_overrides"].values()) == {"Ca:Oct:+2"} and len(report["type_overrides"]) == 4
    assert report["repaired_hydrogens"] > 0                     # distorted crystal geometry repaired
    import copy
    plain = copy.deepcopy(system)
    with pytest.raises(MMModelError), contextlib.redirect_stdout(io.StringIO()):
        plain.DefineMMModel(dyff_model("dyff-1.0", None), log=None)
    with contextlib.redirect_stdout(io.StringIO()):
        system.DefineMMModel(dyff_model("dyff-1.0", None, report["type_overrides"]), log=None)


def test_altloc_pdb_through_the_import_path(tmp_path):
    """ 3KS3 (carbonic anhydrase II: HIS 4, waters 353/649 with ALTLOC A/B) imported the
        way File > Open does it (dedupe_pdb_atom_names first): the build gives every atom
        coordinates. Before the altLoc fix all 479 waters came out at the undefined
        sentinel (1e4 A), and the view centred on empty space. """
    import shutil
    from pdynamo import dyff_prep as DP
    from util.pdb_tools import dedupe_pdb_atom_names
    path = tmp_path / "3KS3.pdb"
    shutil.copy(os.path.join(DATA, "3KS3.pdb"), path)
    dedupe_pdb_atom_names(str(path))
    raw = _import(str(path))
    assert [a.label for a in raw.atoms if a.parent.label == "HOH.353"] == ["O"]
    info = DP.analyze(raw)
    DP.remove_residues(info, info["covalent"])
    DP.apply_site_protonation(info)
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    assert not report["undefined"]
    x = np.array([[system.coordinates3[a, k] for k in range(3)] for a in range(len(system.atoms))])
    assert np.abs(x).max() < 100.0


@pytest.mark.parametrize("pdb", ["1ZNF", "3KS3", "1CLL"])
def test_sites_from_structure_match_the_preparation(pdb):
    """ dyff_prep.sites_from_system (used when DYFF + residue library is applied again to a
        system edited in the Builder) reads the metal types and site states from the
        structure alone: on a freshly prepared system they equal the preparation's own. """
    from pdynamo import dyff_prep as DP
    info = DP.analyze(_import(os.path.join(DATA, pdb + ".pdb")))
    DP.remove_residues(info, info["covalent"])
    DP.apply_site_protonation(info)
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    overrides, states = DP.sites_from_system(system)
    assert {k: overrides[k] for k in report["type_overrides"]} == report["type_overrides"]
    assert states == DP.site_groups(system, report)
    # . the donor fallbacks are used only for untyped atoms: same types as the preparation
    import copy
    from pdynamo.dyff_edits import dyff_model
    types = []
    for o in (report["type_overrides"], overrides):
        s = copy.deepcopy(system)
        with contextlib.redirect_stdout(io.StringIO()):
            s.DefineMMModel(dyff_model("dyff-1.0", None, o), log=None)
        types.append(list(s.mmState.atomTypeIndices))
    assert types[0] == types[1]
    path = system.atoms[next(iter(states))].path
    assert DP.sites_from_system(system, {path: 3})[1][next(iter(states))]["multiplicity"] == 3


def test_carboxylate_donor_is_typed():
    """ Thermolysin (8TLN): Zn bonded to Glu166 OE2. The carboxylate O- bonded to the metal has
        no DYFF pattern; dyff_prep.type_overrides gives it a fallback type (used only for
        untyped atoms). Before the fix DYFF typing failed for every such site. """
    from pdynamo import dyff_prep as DP
    from pdynamo.dyff_edits import dyff_model
    info = DP.analyze(_import(os.path.join(DATA, "8TLN.pdb")))
    DP.remove_residues(info, info["covalent"])
    DP.apply_site_protonation(info)
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    zn = [s for s in report["metal_sites"] if s["element"] == "Zn" and s["model"] == "bonded"]
    assert zn
    donors = [system.atoms[d["index"]] for d in zn[0]["donors"] if d["index"] is not None]
    assert any(a.label.startswith("OE") for a in donors)
    with contextlib.redirect_stdout(io.StringIO()):
        system.DefineMMModel(dyff_model("dyff-1.0", None, report["type_overrides"]), log=None)


def test_hapto_site_is_flagged(tmp_path):
    """ 2026-11-18: a cyclopentadienyl ring coordinating a metal (eta5, e.g. ferrocene) is
        reported as "metal-C" donors by dyff_prep's plain distance search -- but
        pdynamo.metal_geometry (already used internally by dyff_edits.MMModelDYFFEdited to
        apply a calibrated bond-length offset, dyff_edits.HAPTO_BOND_OFFSETS) correctly
        recognises the whole ring as ONE eta group, not 5 independent sigma donors. Before
        this fix, dyff_prep never surfaced that classification: a hapto site looked, in the
        preparation report, identical to a correctly-modelled classical one. Coordinates:
        one Cp ring of metal_reference_db's mrdb0035 (ferrocene) synthetic input. """
    from pdynamo import dyff_prep as DP
    ring = [
        ("FE  ", "FE ", "X", 1, 0.000, 0.000, 0.000, "FE"),
        ("C1  ", "CPR", "Y", 2, 0.000, 1.208, 1.661, "C"),
        ("C2  ", "CPR", "Y", 2, -1.149, 0.373, 1.661, "C"),
        ("C3  ", "CPR", "Y", 2, -0.710, -0.977, 1.661, "C"),
        ("C4  ", "CPR", "Y", 2, 0.710, -0.977, 1.661, "C"),
        ("C5  ", "CPR", "Y", 2, 1.149, 0.373, 1.661, "C"),
        ("H1  ", "CPR", "Y", 2, 0.000, 2.288, 1.661, "H"),
        ("H2  ", "CPR", "Y", 2, -2.176, 0.707, 1.661, "H"),
        ("H3  ", "CPR", "Y", 2, -1.345, -1.851, 1.661, "H"),
        ("H4  ", "CPR", "Y", 2, 1.345, -1.851, 1.661, "H"),
        ("H5  ", "CPR", "Y", 2, 2.176, 0.707, 1.661, "H"),
    ]
    lines = [_hetatm_line(k + 1, name, resname, chain, resseq, x, y, z, element)
             for k, (name, resname, chain, resseq, x, y, z, element) in enumerate(ring)]
    path = tmp_path / "ferrocene_ring.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    info = DP.analyze(_import(str(path)))
    DP.remove_residues(info, info["covalent"])
    DP.apply_site_protonation(info)
    with contextlib.redirect_stdout(io.StringIO()):
        system, report = DP.build(info)
    assert len(report["hapto_sites"]) == 1
    site = report["hapto_sites"][0]
    assert site["element"] == "Fe"
    assert site["n"] == 5
    assert site["groups"] == [5]
    assert any("eta/hapto-coordinated" in w for w in report["warnings"])
    # . a normal, classical (non-ring) site must NOT be flagged -- 1ZNF's Zn(Cys)2(His)2 is
    #   the cheapest available real negative control (already used elsewhere in this file)
    info2 = DP.analyze(_import(os.path.join(DATA, "1ZNF.pdb")))
    DP.remove_residues(info2, info2["covalent"])
    DP.apply_site_protonation(info2)
    with contextlib.redirect_stdout(io.StringIO()):
        _, report2 = DP.build(info2)
    assert report2["hapto_sites"] == []
