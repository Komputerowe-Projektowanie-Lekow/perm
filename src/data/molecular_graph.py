"""Heavy-atom graph of the main fragment: 38 atom features, graph distances, bond types and a 3D conformer-ensemble distance
summary (6 ETKDGv3 conformers, seed 7, MMFF94, Boltzmann weights at kT = 2.577 kJ/mol). Copied from the reference implementation."""
import re
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

AM = 64   # max heavy atoms
NF = 38   # atom features
EL = {6: 0, 7: 1, 8: 2, 16: 3, 9: 4, 17: 5, 35: 6, 53: 7, 15: 8}
HYB = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1, Chem.HybridizationType.SP3: 2}
BT = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
ATOM_RE = re.compile(r"^(\[[^\]]+\]|Br|Cl|[BCNOSPFI]|[bcnosp])$")
_DONOR = Chem.MolFromSmarts("[N,O;!H0]")
_ACCEPTOR = Chem.MolFromSmarts("[N,O;H0,H1,H2;!$([N;H0](C)(C)C=O);!$(N-C=O)]")


def build_graph_one(smi):
    m0 = Chem.MolFromSmiles(max(smi.split("."), key=len)); m = Chem.AddHs(m0); AllChem.ComputeGasteigerCharges(m)
    na = min(m0.GetNumHeavyAtoms(), AM); cr = rdMolDescriptors._CalcCrippenContribs(m); tp = rdMolDescriptors._CalcTPSAContribs(m); la = rdMolDescriptors._CalcLabuteASAContribs(m)[0]
    X = np.zeros((AM, NF), np.float32); ring = m0.GetRingInfo()
    don = {i for i, in m0.GetSubstructMatches(_DONOR)}
    acc = {i for i, in m0.GetSubstructMatches(_ACCEPTOR)}
    for atom in m0.GetAtoms():
        i = atom.GetIdx()
        if i >= AM:
            break
        f = np.zeros(NF, np.float32); f[EL.get(atom.GetAtomicNum(), 8)] = 1; f[9] = atom.GetIsAromatic(); f[10 + min(atom.GetDegree(), 5)] = 1
        f[16] = atom.GetFormalCharge(); f[17 + min(atom.GetTotalNumHs(), 5)] = 1; f[23 + HYB.get(atom.GetHybridization(), 3) if atom.GetHybridization() in HYB else 26] = 1
        gc = float(m.GetAtomWithIdx(i).GetProp("_GasteigerCharge"))
        f[27] = ring.NumAtomRings(i) > 0; f[28] = gc if np.isfinite(gc) else 0.0; f[29] = cr[i][0]; f[30] = cr[i][1] / 5; f[31] = tp[i] / 20; f[32] = la[i] / 10; f[33] = i in don; f[34] = i in acc; X[i] = f
    D = Chem.GetDistanceMatrix(m0).astype(np.int16)[:AM, :AM]; GD = np.zeros((AM, AM), np.uint8); GD[:na, :na] = np.clip(D[:na, :na], 0, 9); B = np.zeros((AM, AM), np.uint8)
    for b in m0.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i < AM and j < AM:
            B[i, j] = B[j, i] = BT.get(b.GetBondType(), 1)
    D3 = np.zeros((2, AM, AM), np.float32); mh = Chem.AddHs(m0); ps = AllChem.ETKDGv3(); ps.randomSeed = 7; cids = list(AllChem.EmbedMultipleConfs(mh, 6, ps))
    if cids:
        res = AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000); en = np.array([e for _, e in res]); w = np.exp(-(en - en.min()) / 2.577); w /= w.sum()
        P = np.stack([mh.GetConformer(c).GetPositions()[:na] for c in cids]); d = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1)
        mu = (w[:, None, None] * d).sum(0); sd = np.sqrt((w[:, None, None] * (d - mu) ** 2).sum(0)); D3[0, :na, :na] = mu; D3[1, :na, :na] = sd
    return X, GD, B, D3
