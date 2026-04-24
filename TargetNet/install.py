"""
TargetNet — Staged Dependency Installer
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Installs all dependencies in the correct order to avoid build failures.

The key challenge on Windows:
  - torch-scatter / torch-sparse require PyTorch to already be installed
    (they inspect torch.__version__ and torch.version.cuda during build)
  - They MUST be installed from the pre-built PyG wheel index, not PyPI
  - torch-geometric itself is pure Python and installs fine from PyPI

Usage:
    python install.py              # auto-detect torch version
    python install.py --cpu-only   # force CPU-only PyTorch
    python install.py --skip-torch # skip torch (already installed)
    python install.py --test       # run import tests after install
"""

import sys
import subprocess
import argparse
import platform

# ─── Helpers ──────────────────────────────────────────────────────────────────
def pip(*args, show=True):
    """Run pip install with given arguments."""
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade"] + list(args)
    if show:
        print(f"\n{'─'*60}")
        print(f"  pip install {' '.join(args)}")
        print(f"{'─'*60}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n⚠  pip returned exit code {result.returncode} for: {' '.join(args)}")
    return result.returncode == 0


def get_torch_version() -> tuple:
    """Return (torch_version_str, cuda_tag) for PyG wheel URL."""
    try:
        import torch
        ver = torch.__version__.split("+")[0]           # e.g. '2.1.0'
        # Clean version to X.Y.Z
        parts = ver.split(".")[:2]                      # ['2', '1']
        short = ".".join(parts)                         # '2.1'

        cuda = torch.version.cuda                       # e.g. '11.8' or None
        if cuda:
            cuda_tag = "cu" + cuda.replace(".", "")     # 'cu118'
        else:
            cuda_tag = "cpu"

        return f"torch-{ver}", cuda_tag

    except ImportError:
        return "torch-2.1.0", "cpu"


def test_imports():
    """Test that all key packages import correctly."""
    tests = [
        ("yaml",       "PyYAML"),
        ("numpy",      "NumPy"),
        ("pandas",     "Pandas"),
        ("torch",      "PyTorch"),
        ("rdkit",      "RDKit"),
        ("Bio",        "BioPython"),
        ("streamlit",  "Streamlit"),
        ("plotly",     "Plotly"),
        ("networkx",   "NetworkX"),
        ("loguru",     "loguru"),
        ("requests",   "requests"),
        ("sklearn",    "scikit-learn"),
    ]

    # Optional imports
    optional = [
        ("torch_geometric", "PyTorch Geometric"),
        ("esm",             "ESMFold (fair-esm)"),
        ("vina",            "AutoDock Vina"),
        ("meeko",           "Meeko"),
    ]

    print(f"\n{'═'*50}")
    print("  Import Test Results")
    print(f"{'═'*50}")

    all_pass = True
    for module, label in tests:
        try:
            __import__(module)
            print(f"  ✅  {label}")
        except ImportError as e:
            print(f"  ❌  {label}: {e}")
            all_pass = False

    print(f"\n  Optional packages:")
    for module, label in optional:
        try:
            __import__(module)
            print(f"  ✅  {label}")
        except ImportError:
            print(f"  ⚠   {label} not installed (optional)")

    print(f"{'═'*50}")
    if all_pass:
        print("  All required packages installed successfully!")
    else:
        print("  Some required packages failed. Check errors above.")
    return all_pass


# ─── Installation Stages ──────────────────────────────────────────────────────
def install_core():
    print("\n🔷 Stage 1: Core scientific stack")
    pip("numpy", "scipy", "pandas", "matplotlib", "seaborn", "scikit-learn")


def install_utils():
    print("\n🔷 Stage 2: Utilities & APIs")
    pip(
        "PyYAML", "loguru", "click", "pydantic", "joblib",
        "requests", "aiohttp", "httpx", "tqdm",
        "lxml", "xmltodict", "networkx"
    )


def install_chem():
    print("\n🔷 Stage 3: Cheminformatics (RDKit + BioPython)")
    pip("rdkit")
    pip("biopython")


def install_torch(cpu_only: bool = False):
    print("\n🔷 Stage 4: PyTorch (must install BEFORE torch-geometric extensions)")
    if cpu_only or platform.system() == "Windows":
        # Use CPU build for simplicity; user can switch to CUDA manually
        print("  Installing PyTorch CPU build...")
        pip("torch", "torchvision", "torchaudio",
            "--index-url", "https://download.pytorch.org/whl/cpu")
    else:
        pip("torch", "torchvision", "torchaudio")


def install_pyg():
    """
    Install PyTorch Geometric + extension libraries (torch-scatter, torch-sparse).

    These REQUIRE torch to be pre-installed.
    They are installed from the official PyG wheel index which provides
    pre-compiled binaries matching the exact torch+cuda combination.

    Wheel URL pattern:
        https://data.pyg.org/whl/torch-{version}+{cuda_tag}.html
    """
    print("\n🔷 Stage 5: PyTorch Geometric + extensions")

    # First install torch-geometric (pure Python, no C++ build)
    print("  Installing torch-geometric...")
    pip("torch-geometric")

    # Get torch version for wheel URL
    torch_ver, cuda_tag = get_torch_version()
    pyg_url = f"https://data.pyg.org/whl/{torch_ver}+{cuda_tag}.html"
    print(f"  Using PyG wheel index: {pyg_url}")

    # Install scatter and sparse from pre-built wheels
    print("  Installing torch-scatter (pre-built wheel)...")
    result = subprocess.run([
        sys.executable, "-m", "pip", "install",
        "torch-scatter",
        "-f", pyg_url,
        "--no-build-isolation"
    ])
    if result.returncode != 0:
        print("  ⚠  torch-scatter failed — GNN rescoring will use numpy fallback")

    print("  Installing torch-sparse (pre-built wheel)...")
    result = subprocess.run([
        sys.executable, "-m", "pip", "install",
        "torch-sparse",
        "-f", pyg_url,
        "--no-build-isolation"
    ])
    if result.returncode != 0:
        print("  ⚠  torch-sparse failed — some GNN operations may be limited")


def install_dashboard():
    print("\n🔷 Stage 6: Dashboard & Visualization")
    pip("streamlit", "plotly", "py3dmol")
    # stmol is optional (may have C deps)
    # pip("stmol")


def install_optional():
    print("\n🔷 Stage 7: Optional packages (safe to skip failures)")
    optional_pkgs = [
        ("meeko",    "AutoDock ligand prep"),
        ("captum",   "XAI / gradient attribution"),
    ]
    for pkg, desc in optional_pkgs:
        print(f"  Installing {pkg} ({desc})...")
        pip(pkg, show=False)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="TargetNet Staged Installer")
    parser.add_argument("--cpu-only",   action="store_true",
                        help="Install CPU-only PyTorch (no CUDA)")
    parser.add_argument("--skip-torch", action="store_true",
                        help="Skip torch installation (already installed)")
    parser.add_argument("--skip-pyg",  action="store_true",
                        help="Skip PyTorch Geometric installation")
    parser.add_argument("--test",      action="store_true",
                        help="Run import tests after installation")
    parser.add_argument("--test-only", action="store_true",
                        help="Run import tests only, skip installation")
    args = parser.parse_args()

    print("═" * 60)
    print("  TargetNet — Staged Dependency Installer")
    print(f"  Python: {sys.version}")
    print(f"  Platform: {platform.system()} {platform.machine()}")
    print("═" * 60)

    if args.test_only:
        test_imports()
        return

    # Upgrade pip first
    print("\n⚙  Upgrading pip...")
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])

    install_core()
    install_utils()
    install_chem()

    if not args.skip_torch:
        install_torch(cpu_only=args.cpu_only)
    else:
        print("\n⏭  Skipping torch installation (--skip-torch)")

    if not args.skip_pyg:
        install_pyg()
    else:
        print("\n⏭  Skipping PyG installation (--skip-pyg)")

    install_dashboard()
    install_optional()

    print("\n✅ Installation complete!")

    if args.test:
        test_imports()

    print("\n" + "═" * 60)
    print("  Next steps:")
    print("    python main.py --disease 'lung cancer' --top_k 10")
    print("    streamlit run dashboard/app.py")
    print("═" * 60)


if __name__ == "__main__":
    main()
