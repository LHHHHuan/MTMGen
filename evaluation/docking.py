import os
import subprocess
import random
import string
from easydict import EasyDict
from rdkit import Chem
from rdkit.Chem.rdForceFieldHelpers import UFFOptimizeMolecule
from rdkit.Chem.rdMolAlign import CalcRMS
from utils.reconstruct import reconstruct_from_generated_with_edges
import numpy as np


# ===== 外部程序路径 =====
ADT_PYTHON = os.environ.get(
    'ADT_PYTHON',
    '/mnt/inspurfs/home/lh2411041009/miniconda3/envs/adt/bin/python'
)
PREPARE_RECEPTOR = os.environ.get(
    'PREPARE_RECEPTOR',
    '/mnt/inspurfs/home/lh2411041009/miniconda3/envs/adt/bin/prepare_receptor4.py'
)
OBABEL = os.environ.get(
    'OBABEL',
    '/mnt/inspurfs/home/lh2411041009/miniconda3/envs/adt/bin/obabel'
)
QVINA = os.environ.get(
    'QVINA',
    '/mnt/inspurfs/home/lh2411041009/miniconda3/envs/adt/bin/qvina2'
)


def get_random_id(length=30):
    letters = string.ascii_lowercase
    return ''.join(random.choice(letters) for _ in range(length))


def load_pdb(path):
    with open(path, 'r') as f:
        return f.read()


def parse_qvina_outputs(docked_sdf_path, ref_mol):
    suppl = Chem.SDMolSupplier(docked_sdf_path)
    results = []
    for i, mol in enumerate(suppl):
        if mol is None:
            continue
        try:
            line = mol.GetProp('REMARK').splitlines()[0].split()[2:]
            affinity = float(line[0])
            rmsd_lb = float(line[1])
            rmsd_ub = float(line[2])
        except Exception:
            continue

        try:
            rmsd = CalcRMS(ref_mol, mol)
        except Exception:
            rmsd = np.nan

        results.append(EasyDict({
            'rdmol': mol,
            'mode_id': i,
            'affinity': affinity,
            'rmsd_lb': rmsd_lb,
            'rmsd_ub': rmsd_ub,
            'rmsd_ref': rmsd
        }))
    return results


def _run_cmd(cmd, cwd=None):
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    return proc.returncode, proc.stdout, proc.stderr


class BaseDockingTask(object):

    def __init__(self, pdb_block, ligand_rdmol):
        super().__init__()
        self.pdb_block = pdb_block
        self.ligand_rdmol = ligand_rdmol

    def run(self):
        raise NotImplementedError()

    def get_results(self):
        raise NotImplementedError()


class QVinaDockingTask(BaseDockingTask):

    @classmethod
    def from_specific_data(cls, mol, pdb_block, **kwargs):
        return cls(pdb_block, mol, **kwargs)

    @classmethod
    def from_generated_data(cls, data, protein_root='./data/crossdocked', **kwargs):
        protein_fn = os.path.join(
            os.path.dirname(data.ligand_filename),
            os.path.basename(data.ligand_filename)[:10] + '.pdb'
        )
        protein_path = os.path.join(protein_root, protein_fn)
        with open(protein_path, 'r') as f:
            pdb_block = f.read()
        ligand_rdmol = reconstruct_from_generated_with_edges(data)
        return cls(pdb_block, ligand_rdmol, **kwargs)

    @classmethod
    def from_original_data(cls, data, ligand_root='./data/crossdocked_pocket10', protein_root='./data/crossdocked', **kwargs):
        protein_fn = os.path.join(
            os.path.dirname(data.ligand_filename),
            os.path.basename(data.ligand_filename)[:10] + '.pdb'
        )
        protein_path = os.path.join(protein_root, protein_fn)
        with open(protein_path, 'r') as f:
            pdb_block = f.read()

        ligand_path = os.path.join(ligand_root, data.ligand_filename)
        ligand_rdmol = next(iter(Chem.SDMolSupplier(ligand_path)))
        return cls(pdb_block, ligand_rdmol, **kwargs)

    def __init__(self, pdb_block, ligand_rdmol, conda_env='adt', tmp_dir='./tmp', use_uff=True, center=None):
        super().__init__(pdb_block, ligand_rdmol)
        self.conda_env = conda_env
        self.tmp_dir = os.path.realpath(tmp_dir)
        os.makedirs(self.tmp_dir, exist_ok=True)

        self.task_id = get_random_id()
        self.receptor_id = self.task_id + '_receptor'
        self.ligand_id = self.task_id + '_ligand'

        self.receptor_path = os.path.join(self.tmp_dir, self.receptor_id + '.pdb')
        self.receptor_pdbqt_path = os.path.join(self.tmp_dir, self.receptor_id + '.pdbqt')
        self.ligand_path = os.path.join(self.tmp_dir, self.ligand_id + '.sdf')
        self.ligand_pdbqt_path = os.path.join(self.tmp_dir, self.ligand_id + '.pdbqt')
        self.ligand_out_pdbqt_path = os.path.join(self.tmp_dir, self.ligand_id + '_out.pdbqt')
        self.docked_sdf_path = os.path.join(self.tmp_dir, self.ligand_id + '_out.sdf')

        with open(self.receptor_path, 'w') as f:
            f.write(pdb_block)

        ligand_rdmol = Chem.AddHs(ligand_rdmol, addCoords=True)
        if use_uff:
            try:
                not_converge = 10
                while not_converge > 0:
                    flag = UFFOptimizeMolecule(ligand_rdmol)
                    not_converge = min(not_converge - 1, flag * 10)
            except RuntimeError:
                pass

        sdf_writer = Chem.SDWriter(self.ligand_path)
        sdf_writer.write(ligand_rdmol)
        sdf_writer.close()

        self.ligand_rdmol = ligand_rdmol
        self.noH_rdmol = Chem.RemoveHs(ligand_rdmol)

        pos = ligand_rdmol.GetConformer(0).GetPositions()
        if center is None:
            self.center = (pos.max(0) + pos.min(0)) / 2
        else:
            self.center = center

        self.results = None
        self.output_logs = []

    def _log_step(self, name, rc, out, err):
        self.output_logs.append({
            'step': name,
            'returncode': rc,
            'stdout': out,
            'stderr': err,
        })

    def _print_logs(self):
        for item in self.output_logs:
            print(f"[{item['step']}] returncode={item['returncode']}")
            if item['stdout']:
                print('[stdout]')
                print(item['stdout'])
            if item['stderr']:
                print('[stderr]')
                print(item['stderr'])

    def run(self, exhaustiveness=16):
        self.output_logs = []

        # step1: receptor -> pdbqt
        cmd_prepare = [
            ADT_PYTHON, PREPARE_RECEPTOR,
            '-r', self.receptor_path,
            '-o', self.receptor_pdbqt_path
        ]
        rc, out, err = _run_cmd(cmd_prepare, cwd=self.tmp_dir)
        self._log_step('prepare_receptor4', rc, out, err)
        if rc != 0 or (not os.path.exists(self.receptor_pdbqt_path)):
            print(f'[Error] prepare_receptor4 failed: {self.receptor_pdbqt_path}')
            self._print_logs()
            self.results = []
            return

        # step2: ligand sdf -> pdbqt
        cmd_lig = [
            OBABEL,
            self.ligand_path,
            '-O', self.ligand_pdbqt_path
        ]
        rc, out, err = _run_cmd(cmd_lig, cwd=self.tmp_dir)
        self._log_step('obabel_ligand', rc, out, err)
        if rc != 0 or (not os.path.exists(self.ligand_pdbqt_path)):
            print(f'[Error] ligand pdbqt conversion failed: {self.ligand_pdbqt_path}')
            self._print_logs()
            self.results = []
            return

        # step3: qvina
        cmd_qvina = [
            QVINA,
            '--receptor', self.receptor_pdbqt_path,
            '--ligand', self.ligand_pdbqt_path,
            '--center_x', f'{self.center[0]:.4f}',
            '--center_y', f'{self.center[1]:.4f}',
            '--center_z', f'{self.center[2]:.4f}',
            '--size_x', '20',
            '--size_y', '20',
            '--size_z', '20',
            '--exhaustiveness', str(exhaustiveness),
            '--out', self.ligand_out_pdbqt_path
        ]
        rc, out, err = _run_cmd(cmd_qvina, cwd=self.tmp_dir)
        self._log_step('qvina2', rc, out, err)
        if rc != 0 or (not os.path.exists(self.ligand_out_pdbqt_path)):
            print(f'[Error] qvina output error: {self.ligand_out_pdbqt_path}')
            self._print_logs()
            self.results = []
            return

        # step4: out pdbqt -> sdf
        cmd_out = [
            OBABEL,
            self.ligand_out_pdbqt_path,
            '-O', self.docked_sdf_path,
            '-h'
        ]
        rc, out, err = _run_cmd(cmd_out, cwd=self.tmp_dir)
        self._log_step('obabel_out', rc, out, err)
        if rc != 0 or (not os.path.exists(self.docked_sdf_path)):
            print(f'[Error] Vina output error: {self.docked_sdf_path}')
            self._print_logs()
            self.results = []
            return

        try:
            self.results = parse_qvina_outputs(self.docked_sdf_path, self.noH_rdmol)
        except Exception as e:
            print(f'[Error] Failed to parse docking result: {self.docked_sdf_path}')
            print(e)
            self._print_logs()
            self.results = []

    def run_sync(self):
        self.run()
        results = self.get_results()
        if results is None or len(results) == 0:
            raise RuntimeError(f'Docking failed: {self.ligand_id}')
        print('Best affinity:', results[0]['affinity'])
        return results

    def get_results(self):
        if self.results is None:
            return None
        return self.results