import ast
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "notebooks" / "train_smolvla_colab.ipynb"


def code_cells():
    return ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]


def test_notebook_never_uploads_and_maps_the_camera():
    code = "\n".join(code_cells())
    for required in (
        "--policy.push_to_hub=false",
        "--trackio.push_to_hub=false",
        "observation.images.camera1",
        "--policy.empty_cameras=0",
        "lerobot[smolvla,dataset,training]==0.7.1",
        "--resume=true",
    ):
        assert required in code, required
    for forbidden in ("huggingface-cli login", "push_to_hub=true", "notebook_login", "HF_TOKEN"):
        assert forbidden not in code, forbidden


def test_notebook_training_flags_match_the_local_script():
    code = "\n".join(code_cells())
    script = (REPO / "scripts" / "train_smolvla.sh").read_text()
    for flag in ("--policy.path=lerobot/smolvla_base", "--policy.empty_cameras=0", '{"observation.images.front": "observation.images.camera1"}'):
        assert flag in code and flag in script, flag


def test_notebook_code_is_valid_python_apart_from_shell_lines():
    for cell in code_cells():
        ast.parse("\n".join(line for line in cell.splitlines() if not line.startswith("!")))


def test_committed_notebook_is_what_the_builder_produces():
    spec = importlib.util.spec_from_file_location("build_notebook", REPO / "scripts" / "build_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert NOTEBOOK.read_text() == module.build()


def test_both_training_scripts_keep_everything_local():
    for name in ("train_smolvla.sh", "train_act.sh"):
        lines = (REPO / "scripts" / name).read_text().splitlines()
        script = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
        for flag in ("--policy.push_to_hub=false", "--trackio.push_to_hub=false"):
            assert flag in script, f"{name}: {flag}"
        assert "push_to_hub=true" not in script, name
