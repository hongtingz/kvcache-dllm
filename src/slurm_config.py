"""
Central configuration for fixed compute settings on Duke DCC as specified in program.md:
"Compute settings (fixed): Every Slurm job uses: --account=henaolab, -p gpu-common, --gres=gpu:5000_ada:1."
"""

FIXED_SLURM_ACCOUNT = "henaolab"
FIXED_SLURM_PARTITION = "gpu-common"
FIXED_SLURM_GRES = "gpu:5000_ada:1"

FIXED_SLURM_DIRECTIVES = {
    "account": FIXED_SLURM_ACCOUNT,
    "partition": FIXED_SLURM_PARTITION,
    "gres": FIXED_SLURM_GRES,
}
