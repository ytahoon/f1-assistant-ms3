"""Verify notebook execution, source integrity, inference reload and PDF figure coverage."""
from collections import Counter
import base64
import hashlib
import io
import json
from pathlib import Path
import re

import fitz
import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from inference import predict_podium
import ast
import zipfile


def image_fingerprint(data):
    with Image.open(io.BytesIO(data)) as im:
        image = im.convert("RGB")
        return (image.size[0], image.size[1], hashlib.sha256(image.tobytes()).hexdigest())


def main():
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    notebook_path = root / "Notebook0_Enhanced_Recovered.ipynb"
    pdf_path = reports / "ACL_MS1_Enhanced_Report.pdf"
    nb = nbformat.read(notebook_path, as_version=4)
    code = [cell for cell in nb.cells if cell.cell_type == "code"]
    assert len(code) == 182
    assert [cell.execution_count for cell in code] == list(range(1, 183))
    errors = [o for cell in code for o in cell.outputs if o.output_type == "error"]
    assert not errors
    assert nb.metadata.verification.all_cells_passed
    assert nb.metadata.verification.code_cells_passed == 182
    assert not nb.metadata.verification.warning_cells
    code_sha = hashlib.sha256("\n\n".join(cell.source for cell in code).encode()).hexdigest()
    origin = json.loads((reports / "analysis_source_comparison.json").read_text())
    # Compare against the historical ZIP after reversing only the documented folder rename.
    source = [cell.source for cell in code]
    loader = 'data_folder = Path(os.environ.get("F1_DATA_DIR", "Data"))'
    assert source[2].count(loader) == 1
    source[2] = source[2].replace(loader, loader.replace('"Data"', '"F1 Data"'))
    # Manual validation is an additive entry point. Preserve the historical model-code comparison.
    marker = "\n\n# Complete manual rows use the observed 2003–2024 ranges.\n"
    source = [cell.split(marker)[0] for cell in source]
    zip_sha = hashlib.sha256("\n\n".join(source).encode()).hexdigest()
    assert zip_sha == origin["original_analysis_code_sha256"] == origin["executed_analysis_code_sha256"]
    assert nb.metadata.verification.analysis_code_sha256 in {code_sha, zip_sha}
    assert len(nb.cells) == 267
    assert origin["all_analysis_model_code_unchanged"]
    assert origin["changed_markdown_cells_1based"] == [2, 173, 244, 266]
    assert not list(root.rglob("*2025*")), "An external evaluation artifact entered the dataset-only package"
    for cell in code:
        tree = ast.parse(cell.source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(m.split('.')[0] in {"requests", "httpx", "urllib", "aiohttp", "socket"} for m in modules)

    raw_hashes = json.loads((root / "Data" / "SHA256.json").read_text())
    assert len(raw_hashes) == 14
    summary = json.loads((reports / "analysis_summary.json").read_text())
    for name, digest in raw_hashes.items():
        actual = hashlib.sha256((root / "Data" / name).read_bytes()).hexdigest()
        assert actual == digest == summary["raw_hashes"][Path(name).stem]
    assert summary["raw_csvs_unchanged"]
    assert summary["selection"]["test_previously_evaluated_in_earlier_notebook"] is True
    assert summary["selection"]["test_used_for_selection"] is False
    years = pd.read_csv(root / "Data" / "races.csv").year
    assert years.min() == 1950 and years.max() == 2024

    scores = pd.read_csv(reports / "complete_modeling_report.csv")
    assert len(scores) == 9
    assert set(scores.Model) == {"Neural network", "Random forest", "Logistic regression"}
    assert set(scores.Dataset) == {"Training", "Validation", "Test"}
    assert scores[["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]].notna().all().all()
    assert len(pd.read_csv(reports / "feature_confirmation.csv")) == 40
    assert len(pd.read_csv(reports / "preprocessing_results.csv")) == 2
    assert len(pd.read_csv(reports / "model_attempts_validation.csv")) == 8
    modeling = pd.read_csv(reports / "modeling_table.csv")
    assert not modeling.duplicated(["raceId", "driverId"]).any()
    assert modeling.groupby("raceId").split.nunique().eq(1).all()
    expected_years = {"Training": (2003, 2018), "Validation": (2019, 2021), "Test": (2022, 2024)}
    for split_name, (start, end) in expected_years.items():
        subset = modeling.loc[modeling.split.eq(split_name)]
        assert subset.year.between(start, end).all()
        assert subset.year.min() == start and subset.year.max() == end
    assert len(pd.read_csv(reports / "baseline_group_ablation.csv")) >= 6
    assert len(pd.read_csv(reports / "final_group_ablation.csv")) == 6

    selection = summary["selection"]
    numeric = selection["numeric_features"]
    record = modeling.loc[modeling.split.eq("Validation"), numeric].dropna().iloc[0].to_dict()
    examples = pd.read_csv(reports / "inference_examples.csv", index_col=0)
    np.testing.assert_allclose(predict_podium(record)["podium_probability"],
                               examples.loc["Complete record", "podium_probability"], atol=1e-12)
    partial = dict(record)
    partial.pop("qualifying_position")
    partial.pop("recent_avg_finish")
    np.testing.assert_allclose(predict_podium(partial)["podium_probability"],
                               examples.loc["Partially missing record", "podium_probability"], atol=1e-12)
    assert predict_podium({**record, "grid_for_analysis": 0}) == predict_podium({**record, "grid_for_analysis": None})
    try:
        predict_podium({**record, "positionOrder": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("Inference accepted a post-race input")

    figures = []
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            if "image/png" in output.get("data", {}):
                figures.append(base64.b64decode(output.data["image/png"]))
    manifest = json.loads((reports / "report_figure_manifest.json").read_text())
    assert len(figures) == len(manifest) == summary["figure_count"] == 43
    for png, item in zip(figures, manifest):
        assert hashlib.sha256(png).hexdigest() == item["png_sha256"]
        assert (root / item["path"]).read_bytes() == png

    pdf = fitz.open(pdf_path)
    image_refs = [item[0] for page in pdf for item in page.get_images(full=True)]
    assert len(image_refs) == 43
    expected_images = Counter(image_fingerprint(png) for png in figures)
    actual_images = Counter(image_fingerprint(pdf.extract_image(xref)["image"]) for xref in image_refs)
    assert expected_images == actual_images, "PDF figures differ from notebook image pixel arrays"
    text = "\n".join(page.get_text() for page in pdf)
    figure_numbers = [int(v) for v in re.findall(r"Figure (\d+)\.", text)]
    assert figure_numbers == list(range(1, 44)), figure_numbers
    for page_index, page in enumerate(pdf, 1):
        for word in page.get_text("words"):
            assert word[0] >= 0 and word[1] >= 0 and word[2] <= page.rect.width + .1 and word[3] <= page.rect.height + .1, (page_index, word)
    normalized_text = re.sub(r"\s+", " ", text).lower()
    for marker in ["0.7078", "0.6730", "13.423%", "17.33%", "11.36%", "previously evaluated"]:
        assert marker.lower() in normalized_text, marker
    for marker in ["16. Evaluation walkthrough", "All five listed evaluation metrics", "two preprocessing", "1950-2024", "no causal"]:
        assert marker.lower() in normalized_text, marker
    assert "2025" not in text

    result = {
        "status": "PASS",
        "code_cells_passed_in_fresh_kernel": 182,
        "execution_warnings": 0,
        "original_analysis_model_code_unchanged": True,
        "changed_markdown_cells_1based": origin["changed_markdown_cells_1based"],
        "only_supplied_dataset": True,
        "supplied_dataset_years": [1950, 2024],
        "no_external_evaluation_artifacts_or_network_imports": True,
        "raw_csvs_unchanged": 14,
        "model_comparison_rows": len(scores),
        "feature_configuration_results": 40,
        "inference_complete_partial_and_reload": "PASS",
        "pdf_pages": len(pdf),
        "notebook_figures": len(figures),
        "pdf_figures": len(image_refs),
        "pdf_figures_match_exact_notebook_pixel_arrays": True,
        "pdf_captions_in_notebook_order": True,
        "pdf_text_within_page_bounds": True,
        "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        "report_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "scope": "Fresh execution verified in the available Python environment; no Kaggle/GitHub publication performed.",
    }
    (reports / "verification_summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
