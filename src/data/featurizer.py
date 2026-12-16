"""RDKit descriptors (206, standardised) and Morgan count fingerprint (2048, log1p) of the whole canonical SMILES."""
import numpy as np
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit import Chem

_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


class DescriptorFeaturizer:
    def __init__(self, norm):
        d = norm["descriptors"]; self.keep = np.asarray(d["keep"], int)
        self.mu, self.sd, self.med = (np.asarray(d[k], np.float64) for k in ("mu", "sd", "med")); self.clip = float(d["clip"])
        all_names = [n for n, _ in Descriptors._descList]
        got = [all_names[i] for i in self.keep] if self.keep.max() < len(all_names) else None
        if got != list(d["names"]):
            raise RuntimeError("The RDKit descriptor list differs from the one used to train perm-1-mono "
                               f"(exported with RDKit {d.get('rdkit_version_exported')}). Install the RDKit version pinned in environment.yml.")

    def __call__(self, smiles_list):
        N = len(smiles_list); desc = np.zeros((N, len(self.keep)), np.float32); mor = np.zeros((N, 2048), np.float32)
        for k, s in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(s)
            d = np.array([f(mol) for _, f in Descriptors._descList], float)[self.keep]; d = np.where(np.isfinite(d), d, np.nan); d = np.sign(d) * np.log1p(np.abs(d))
            desc[k] = np.clip((np.where(np.isnan(d), self.med, d) - self.mu) / self.sd, -self.clip, self.clip)
            mor[k] = np.log1p(_FPGEN.GetCountFingerprintAsNumPy(mol).astype(float))
        return desc, mor
