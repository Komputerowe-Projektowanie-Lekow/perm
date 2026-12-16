"""SMILES standardisation and input status (contract v1).

The input is canonicalised with RDKit (whole SMILES, so the result does not depend on the SMILES spelling); isotope labels are removed (a deuterated or
13C-labelled compound is predicted as its natural-abundance form). The largest fragment (by SMILES string length, exactly as in the reference
implementation) is the main molecule: the gate, the atom graph and the atom encodings see only that fragment. Every other fragment must be the same
molecule again or a common counter-ion or solvent (COUNTER_IONS). Such a fragment does not change the status, but it is not removed from the input: the
RDKit descriptors, the Morgan fingerprint and the CheMeleon and Uni-Mol molecule embeddings are computed on the whole canonical SMILES, as in the
reference implementation, so a salt gets different numbers than its free form (neutral log10 P of paracetamol -2.00, of its hydrochloride -1.58).
Status:
  invalid_smiles  RDKit cannot parse the input, or the string contains a character other than printable ASCII without spaces (RDKit would silently
                  cut it there: a pasted "−", a non-breaking space or a trailing name such as "CCO ethanol" would predict a different molecule),
                  or it contains no atoms (e.g. an empty string), or its main fragment has no heavy atom (e.g. "[H][H]") or contains a dummy atom ("*").
                  An error in the featurisation of a molecule with status ok is not turned into this status: it is raised (see PermPredictor)
  out_of_scope_element
                  an element other than C, N, O, F, P, S, Cl, Br, I in the main fragment, or no carbon atom there (water, ammonia, SF6), or a fragment
                  other than the main one that is neither a known counter-ion nor the main molecule and contains another element (a metal complex: the
                  metal is not silently dropped as a "counter-ion"). The atom-graph encoder knows exactly these nine elements and reads every other atom
                  as phosphorus
  out_of_scope_radical
                  the main fragment has an unpaired electron (e.g. "[CH3]"): valid SMILES, but not a closed-shell molecule, and usually a typo
  out_of_scope_mixture
                  another fragment is neither the main molecule again nor a known counter-ion or solvent (two different organic molecules, an unusual
                  counter-ion), or the largest fragment by heavy atoms is not the one the model would see
  too_large       the main fragment has more than 64 heavy atoms (model limit)
  ok              passed to the applicability gate
"""
import re
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
MAX_HEAVY_ATOMS = 64
# The elements the atom-graph encoder distinguishes (molecular_graph.EL); it reads every other atom, including an explicit hydrogen isotope, as phosphorus.
# B, Si and Se are therefore out of scope although they occur in ChEMBL (6.1 %, 1.2 %, 0.9 % of the compounds that pass the reference gate).
SUPPORTED_ELEMENTS = frozenset({6, 7, 8, 9, 15, 16, 17, 35, 53})
_TEXT = re.compile(r"[!-~]+")   # printable ASCII without spaces: a SMILES string has nothing else
OUT_OF_SCOPE_ELEMENT, OUT_OF_SCOPE_RADICAL, OUT_OF_SCOPE_MIXTURE = "out_of_scope_element", "out_of_scope_radical", "out_of_scope_mixture"
# Fragments next to the molecule that are accepted without changing the status (they still enter the whole-input features, see the module docstring).
# Compared after neutralisation and without stereochemistry: chloride = HCl, acetate = acetic acid,
# NH4+ = ammonia. Single-atom cations of these metals are accepted whatever their charge. Anything else is a mixture (or, with an unsupported element, an
# out-of-scope element). The list comes from the counter-ions and solvents that occur in ChEMBL-derived data and from common pharmaceutical salt formers.
COUNTER_IONS = ("Cl", "Br", "I", "F", "O", "N", "CO", "CCO", "CC(C)O", "CC(C)=O", "CC#N", "CS(C)=O", "CC(=O)O", "O=CO", "OC(=O)C(F)(F)F", "CS(=O)(=O)O",
                "Cc1ccc(S(=O)(=O)O)cc1", "OS(=O)(=O)c1ccccc1", "OS(=O)(=O)O", "OP(=O)(O)O", "O=[N+]([O-])O", "OC(=O)C=CC(=O)O", "OC(=O)CC(O)(CC(=O)O)C(=O)O",
                "OC(=O)C(O)C(O)C(=O)O", "OC(=O)CCC(=O)O", "OC(=O)C(=O)O", "CC(O)C(=O)O", "OC(=O)C(O)CC(=O)O")
COUNTER_METALS = frozenset({3, 11, 12, 19, 20})   # Li Na Mg K Ca
_UNCHARGER = rdMolStandardize.Uncharger()


def _plain(mol):
    return Chem.MolToSmiles(mol, isomericSmiles=False)


_COUNTER_SET = frozenset(_plain(Chem.MolFromSmiles(s)) for s in COUNTER_IONS)


def canonical(smiles):
    """Canonical SMILES of the whole input (isotopes removed), or None when it cannot be parsed."""
    if not isinstance(smiles, str):
        return None
    smiles = smiles.strip()   # also removes a non-breaking space pasted after the string
    if not _TEXT.fullmatch(smiles):   # RDKit silently cuts a SMILES at a non-ASCII character or at a space ("CCÖ" -> "CC", "CCO ethanol" -> "CCO"): another molecule
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumAtoms() == 0:   # empty string parses to an empty molecule: treat as invalid (the research code crashed on it)
        return None
    if any(a.GetIsotope() for a in m.GetAtoms()):   # [2H] would stay an explicit atom and be read as phosphorus; isotopes do not change the structure
        for a in m.GetAtoms():
            a.SetIsotope(0)
        m = Chem.RemoveHs(m)
    return Chem.MolToSmiles(m)


def main_fragment(smiles):
    return max(smiles.split("."), key=len)


def is_counter_ion(mol):
    """A known counter-ion or solvent (chloride, sodium, acetate, tosylate, water, ...)."""
    if mol.GetNumAtoms() == 1 and mol.GetAtomWithIdx(0).GetAtomicNum() in COUNTER_METALS:
        return True
    return _plain(_UNCHARGER.uncharge(mol)) in _COUNTER_SET


def _unsupported(mol):
    return any(a.GetAtomicNum() not in SUPPORTED_ELEMENTS for a in mol.GetAtoms()) or not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms())


def status_of(smiles):
    """-> (canonical_smiles | None, status)"""
    c = canonical(smiles)
    if c is None:
        return None, "invalid_smiles"
    parts = c.split("."); main_s = main_fragment(c); main = Chem.MolFromSmiles(main_s)
    if main is None or main.GetNumHeavyAtoms() == 0 or any(a.GetAtomicNum() == 0 for a in main.GetAtoms()):   # the featurisers divide by zero on these
        return None, "invalid_smiles"
    if _unsupported(main):
        return c, OUT_OF_SCOPE_ELEMENT
    k = parts.index(main_s)
    rest = [f for f in (Chem.MolFromSmiles(p) for i, p in enumerate(parts) if i != k) if f is not None and not (is_counter_ion(f) or _plain(f) == _plain(main))]
    if rest:   # neither the molecule again nor a counter-ion
        return c, OUT_OF_SCOPE_ELEMENT if any(_unsupported(f) for f in rest) else OUT_OF_SCOPE_MIXTURE
    if max(Chem.MolFromSmiles(p).GetNumHeavyAtoms() for p in parts) > main.GetNumHeavyAtoms():   # the gate protonates the fragment with most heavy atoms
        return c, OUT_OF_SCOPE_MIXTURE
    if any(a.GetNumRadicalElectrons() for a in main.GetAtoms()):   # open-shell species: not a molecule the model was built for (often a typo)
        return c, OUT_OF_SCOPE_RADICAL
    return c, ("ok" if main.GetNumHeavyAtoms() <= MAX_HEAVY_ATOMS else "too_large")
