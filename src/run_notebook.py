"""Execute every notebook code cell in a fresh in-process Jupyter kernel.

Usage from the project folder: python src/run_notebook.py
Equivalent interactive action: Restart Kernel, then Run All.
The in-process kernel avoids requiring a local TCP port in restricted environments.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime, timezone

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("PYDEVD_DISABLE_FILE_VALIDATION", "1")

import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager
from IPython.utils.capture import capture_output


def main():
    project = Path(__file__).resolve().parents[1]
    source = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else project / "Notebook0_Enhanced_Recovered.ipynb"
    os.chdir(project)
    os.environ.setdefault("F1_DATA_DIR", str(project / "F1 Data"))
    os.environ.setdefault("F1_OUTPUT_DIR", str(project / "reports"))
    nb = nbformat.read(source, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    code_digest = hashlib.sha256("\n\n".join(c.source for c in nb.cells if c.cell_type == "code").encode()).hexdigest()
    manager = InProcessKernelManager()
    manager.start_kernel()
    shell = manager.kernel.shell
    shell.run_line_magic("matplotlib", "inline")
    started = time.monotonic()
    passed, warning_cells = 0, []
    verification = {
        "executor": "Fresh in-process IPython/Jupyter kernel in a new Python process",
        "python": sys.version.split()[0],
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_code_sha256": code_digest,
        "all_cells_passed": False,
    }
    try:
        for index, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            print(f"Cell {index + 1}/{len(nb.cells)}: {cell.source.splitlines()[0][:95]}", flush=True)
            with capture_output(stdout=True, stderr=True, display=True) as captured:
                result = shell.run_cell(cell.source, store_history=True)
            cell.execution_count = shell.execution_count - 1
            cell.outputs = []
            for name, content in (("stdout", captured.stdout), ("stderr", captured.stderr)):
                if content:
                    cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=content))
                    if "Warning" in content:
                        warning_cells.append({"cell": index + 1, "text": content[:2000]})
            for rich in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output("display_data", data=rich.data, metadata=rich.metadata or {}))
            if result.result is not None:
                data, metadata = shell.display_formatter.format(result.result)
                cell.outputs.append(nbformat.v4.new_output("execute_result", execution_count=cell.execution_count,
                                                           data=data, metadata=metadata))
            error = result.error_before_exec or result.error_in_exec
            if error:
                cell.outputs.append(nbformat.v4.new_output("error", ename=type(error).__name__, evalue=str(error),
                    traceback=traceback.format_exception(type(error), error, error.__traceback__)))
                print(captured.stdout, captured.stderr, flush=True)
                raise RuntimeError(f"Notebook cell {index + 1} failed: {error}") from error
            passed += 1
        verification["all_cells_passed"] = True
        print(f"PASS: {passed} code cells; {time.monotonic() - started:.2f} seconds", flush=True)
    finally:
        verification.update(code_cells_passed=passed, elapsed_seconds=round(time.monotonic() - started, 2),
                            warning_cells=warning_cells, finished_utc=datetime.now(timezone.utc).isoformat())
        nb.metadata["verification"] = verification
        nb.metadata["language_info"] = {"name": "python", "version": sys.version.split()[0], "file_extension": ".py",
                                         "mimetype": "text/x-python", "pygments_lexer": "ipython3"}
        nbformat.write(nb, source)
        reports = Path(os.environ["F1_OUTPUT_DIR"])
        reports.mkdir(parents=True, exist_ok=True)
        (reports / "execution_verification.json").write_text(json.dumps(verification, indent=2))
        manager.shutdown_kernel()


if __name__ == "__main__":
    main()
