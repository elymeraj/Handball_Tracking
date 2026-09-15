"""Execute maintained notebooks with the current project Python interpreter."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handball_tracking.config import ROOT, configure_runtime
configure_runtime()
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec


class ProjectKernelManager(KernelManager):
    """Use this exact virtual environment without installing a global kernel."""

    @property
    def kernel_spec(self):
        """Return a Python kernel specification bound to sys.executable."""
        return KernelSpec(argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                          display_name="Handball project", language="python")


def main() -> None:
    """Run notebooks in order and keep executed copies out of version control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", help="Run only one maintained notebook")
    args = parser.parse_args()
    notebooks = [Path(args.notebook)] if args.notebook else sorted((ROOT / "notebooks").glob("*.ipynb"))
    output = ROOT / "reports/executed_notebooks"
    output.mkdir(parents=True, exist_ok=True)
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(notebook, timeout=600, kernel_manager_class=ProjectKernelManager,
                                resources={"metadata": {"path": str(ROOT)}})
        client.execute()
        nbformat.write(notebook, output / path.name)
        print(f"Executed {path.name}", flush=True)


if __name__ == "__main__":
    main()
