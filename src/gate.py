"""perm-1-gate: protonation / applicability-domain gate.

dimorphite_dl 2.1.0 (pinned), pH 7.4, precision 0 (single most probable state), largest fragment by heavy atoms.
Returns the charge class of the dominant state: base | acid | zwitterion | none. Permanent cations/anions without a counter-charge on a
neighbouring atom count as charge. Acids and zwitterions are outside the validated v1 domain.

One correction to dimorphite_dl: its generic "Phenol" rule has pKa 7.07 +- 3.28 (fitted from nitrophenols to plain phenol), so at pH 7.4 it deprotonates
every phenol that is not a plain alkylphenol, although e.g. paracetamol (9.5), morphine (9.9) and salbutamol (10.0) are neutral there. A phenolate
on a benzene ring that carries nothing but electron-donating or neutral substituents (see plain_phenol) is therefore turned back into the neutral
phenol. Every other phenol keeps the dimorphite decision.
"""
import importlib.metadata as MD
import dimorphite_dl as DD
from rdkit import Chem

REQUIRED_DIMORPHITE = "2.1.0"
if MD.version("dimorphite_dl") != REQUIRED_DIMORPHITE:
    raise ImportError(f"perm-1-gate is pinned to dimorphite_dl=={REQUIRED_DIMORPHITE} (found {MD.version('dimorphite_dl')}); "
                      "other versions can change the decision for borderline molecules")

PH = 7.4
OUT_OF_SCOPE = {"acid": "out_of_scope_acid", "zwitterion": "out_of_scope_zwitterion"}
_PHENOLATE = Chem.MolFromSmarts("[OX1-]-c")
_HALOGENS = {9, 17, 35, 53}
_SINGLE = Chem.BondType.SINGLE


def _donor_or_neutral(atom, ring):
    """True for a substituent that does not make a phenol more acidic: H is implicit, so this sees alkyl, OH/OR, NR2 / amide N, SR, vinyl-type C=C, aryl and fused rings."""
    z = atom.GetAtomicNum(); sing = all(b.GetBondType() == _SINGLE for b in atom.GetBonds())
    if atom.GetFormalCharge() != 0:
        return z == 8 and atom.GetDegree() == 1 and sing   # another phenolate on the same ring (catechol, resorcinol)
    if z == 8:
        return not atom.GetIsAromatic() and sing                       # hydroxy, ether, ester oxygen
    if z == 7:
        return not atom.GetIsAromatic() and sing                       # amine, amide or sulfonamide N; not nitro (charged), azo, imine, nitroso
    if z == 16:
        return not atom.GetIsAromatic() and sing and atom.GetDegree() == 2   # thioether; not thiol, sulfoxide, sulfonyl
    if z == 6 and not atom.GetIsAromatic():
        nbrs = atom.GetNeighbors()
        if atom.GetHybridization() == Chem.HybridizationType.SP3:
            return not any(n.GetAtomicNum() in _HALOGENS for n in nbrs)      # alkyl; not CF3 / CCl3
        if atom.GetHybridization() == Chem.HybridizationType.SP2:        # C=C only: not carbonyl, imine, nitrile, nor conjugated heteroatoms
            return all(n.GetAtomicNum() == 6 for n in nbrs) and all(b.GetOtherAtom(atom).GetAtomicNum() == 6 for b in atom.GetBonds())
        return False
    return False


def _other_ring_ok(m, atom, ring):
    """Aromatic atom next to the phenol ring (aryl substituent or ring fusion): acceptable when its own aromatic ring is made of carbons and pyrrole/furan/thiophene-type
    heteroatoms, without pyridine-type N or a carbonyl in the ring."""
    rings = [r for r in m.GetRingInfo().AtomRings() if atom.GetIdx() in r and set(r) != set(ring)]
    if not rings:
        return False
    for r in rings:
        for i in r:
            a = m.GetAtomWithIdx(i)
            if not a.GetIsAromatic():
                continue   # a saturated ring fused to the benzene ring (tetralin, steroid) is fine
            z = a.GetAtomicNum()
            if z == 7 and a.GetDegree() + a.GetTotalNumHs() != 3:
                return False                                              # pyridine-type nitrogen
            if z == 6 and any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtomIdx(i) not in r for b in a.GetBonds()):
                return False                                              # C=O / C=N outside an aromatic ring (coumarin, quinolone, ...)
            if z not in (6, 7, 8, 16):
                return False
    return True


def plain_phenol(m, c0):
    """The hydroxyl-bearing aromatic carbon c0 sits in a benzene ring whose other substituents are only alkyl, OH/OR, amino / amide N, SR, C=C, aryl or fused
    carbocyclic / pyrrole / furan / thiophene rings. Halogen, nitro, cyano, carbonyl, sulfonyl, haloalkyl or pyridine-type nitrogen make it 'activated': not plain."""
    ring = next((r for r in m.GetRingInfo().AtomRings() if c0 in r and len(r) == 6 and all(m.GetAtomWithIdx(i).GetIsAromatic() and m.GetAtomWithIdx(i).GetAtomicNum() == 6 for i in r)), None)
    if ring is None:
        return False
    for i in ring:
        for n in m.GetAtomWithIdx(i).GetNeighbors():
            if n.GetIdx() in ring or (i == c0 and n.GetFormalCharge() == -1 and n.GetAtomicNum() == 8 and n.GetDegree() == 1):
                continue
            if n.GetIsAromatic():   # aryl substituent or a fused ring: judged by the composition of that ring
                if not _other_ring_ok(m, n, ring):
                    return False
            elif not _donor_or_neutral(n, ring):
                return False
    return True


def kind(smi, ph=PH):
    m = max(Chem.GetMolFrags(Chem.MolFromSmiles(smi), asMols=True), key=lambda x: x.GetNumHeavyAtoms())
    m = Chem.MolFromSmiles(DD.protonate_smiles(Chem.MolToSmiles(m), ph_min=ph, ph_max=ph, precision=0.0)[0])
    for o, c in m.GetSubstructMatches(_PHENOLATE):   # dimorphite's generic phenol rule deprotonates phenols that are not acidic at 7.4 (see the module docstring)
        if plain_phenol(m, c):
            m.GetAtomWithIdx(o).SetFormalCharge(0)
    ch = lambda a: any(n.GetFormalCharge() * a.GetFormalCharge() < 0 for n in a.GetNeighbors())
    pos = any(a.GetFormalCharge() > 0 and not ch(a) for a in m.GetAtoms()); neg = any(a.GetFormalCharge() < 0 and not ch(a) for a in m.GetAtoms())
    return "zwitterion" if pos and neg else "base" if pos else "acid" if neg else "none"


def status(ion_kind):
    return OUT_OF_SCOPE.get(ion_kind, "ok")
