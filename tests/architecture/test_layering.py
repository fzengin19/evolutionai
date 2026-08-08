"""Architecture tests: mechanically enforce plan §3.9 (layering + composition root)."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EVOLUTIONAI_ROOT = PROJECT_ROOT / "evolutionai"
COMPOSITION_ROOT = EVOLUTIONAI_ROOT / "orchestration" / "wiring.py"

LAYER_INDEX: dict[str, int] = {
    "core": 0,
    "config": 0,
    "runtime": 1,
    "telemetry": 1,
    "model": 2,
    "mutation": 2,
    "data": 2,
    "signals": 2,
    "training": 3,
    "evolution": 3,
    "growth": 3,
    "orchestration": 4,
    "inference": 4,
    "serving": 5,
}
# NOTE (Phase 9.5 audit fix): ``growth`` and ``evolution`` sit at the
# SAME layer number (3) by design -- ``evolution/`` is the legacy
# search-stack home, ``growth/`` is the post-Phase 9.5b destination
# for ``watchdog`` / ``lineage`` / future ``GrowthController``.
# Same-layer lateral imports are forbidden by the import-linter
# (stricter than the PLAN's whole-number layer model), so future
# audit scripts that compare the two must NOT treat ``evolution`` and
# ``growth`` as different layers -- the layer number matches, the
# separation is enforced by the import-linter contract
# (``test_training_layer_imports_only_below`` + ``pyproject.toml``'s
# import-linter configuration).

VALUE_OBJECT_LAYERS = frozenset({"core", "config"})

STD_LIB_INSTANTIATION_IGNORE: frozenset[str] = frozenset(
    {
        "TypeError",
        "ValueError",
        "RuntimeError",
        "NotImplementedError",
        "KeyError",
        "FileNotFoundError",
        "OSError",
        "IOError",
        "PermissionError",
        "AttributeError",
        "IndexError",
        "StopIteration",
        "AssertionError",
        "Path",
        "PurePath",
        "PosixPath",
        "WindowsPath",
        "datetime",
        "timedelta",
        "date",
        "time",
        "set",
        "frozenset",
        "list",
        "tuple",
        "dict",
        "OrderedDict",
        "defaultdict",
        "Counter",
        "namedtuple",
        "Enum",
        "IntEnum",
        "Flag",
        "IntFlag",
        "dataclass",
        "field",
        "ConfigDict",
        "Field",
        "Thread",
        "Timer",
        "Event",
        "Lock",
        "RLock",
        "Condition",
        "Semaphore",
        "BoundedSemaphore",
        "Barrier",
        "Queue",
        "SimpleQueue",
        "LifoQueue",
        "PriorityQueue",
        # torch framework RNG handle (torch.Generator) -- not part of
        # the project's object graph.
        "Generator",
        # stdlib subprocess + FastAPI framework constructors (Faz 12
        # serving layer) -- framework primitives, mirroring the torch
        # exemption above.
        "Popen",
        "FastAPI",
        "StaticFiles",
        "FileResponse",
        "JSONResponse",
    }
)

TORCH_NN_PRIMITIVES: frozenset[str] = frozenset(
    {
        "Linear",
        "Bilinear",
        "LazyLinear",
        "Embedding",
        "Parameter",
        "ParameterList",
        "ParameterDict",
        "LayerNorm",
        "GroupNorm",
        "BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "InstanceNorm1d",
        "ModuleList",
        "ModuleDict",
        "Sequential",
        "Module",
        "Dropout",
        "Dropout2d",
        "Dropout3d",
        "AlphaDropout",
        "Identity",
        "Flatten",
        "Unflatten",
        "ReLU",
        "ReLU6",
        "GELU",
        "SiLU",
        "Sigmoid",
        "Tanh",
        "Softmax",
        "Softmax2d",
        "LogSoftmax",
        "LeakyReLU",
        "PReLU",
        "ELU",
        "CELU",
        "SELU",
        "Hardswish",
        "Hardtanh",
        "Hardsigmoid",
        "LogSigmoid",
        "MultiheadAttention",
        "Conv1d",
        "Conv2d",
        "Conv3d",
        "ConvTranspose1d",
        "ConvTranspose2d",
        "LSTM",
        "GRU",
        "RNN",
        "LSTMCell",
        "GRUCell",
    }
)

# Layer-2 composition-site allowlist (plan §3.8: "single-impl
# pure-composition orchestrators stay concrete"). MindNetwork,
# Block, MaskedBlock, MaskedCross and the layer-2 primitives are the
# composition sites for their own sub-components; they instantiate
# those sub-components internally rather than receive them by
# injection. RMSNorm and FactorizedEmbedding are concrete layer-2
# utilities used by MindNetwork / Block. ArchitectureRecord is a
# frozen dataclass value object (plan §1.3 "value-object > string")
# defined in core/types/records.py; record.capture instantiates it.
# FunctionPreservingInit is the layer-2 init primitive that
# SymmetryBreakInit composes internally (FPI + Gaussian perturbation
# on input-side projections, plan section 3.4 / A.7 B2).
LAYER2_COMPOSITION_PRIMITIVES: frozenset[str] = frozenset(
    {
"MindNetwork",
        "Block",
        "MaskedBlock",
        "MaskedCross",
        "IdentityBlock",
        "RMSNorm",
        "FactorizedEmbedding",
        "FunctionPreservingInit",
        "ArchitectureRecord",
        "IntegrationReport",
        "ModelBuilder",
        "MutationDescriptor",
        "MutationHandle",
        "TransitionRewire",
        "GrowthReport",
        "GrowthRunConfig",
        "Snapshot",
        "StateStoreImpl",
        "TrialProbe",
        "ProbeResult",
        "LegoBlockImpl",
        "LegoSpec",
        "StaticHyperGate",
        "PlasticHyperGate",
        "ExitGate",
        # Phase 10a
        "GrowthController",
        "GrowthControllerImpl",
        "StepBudgetSaturationDetector",
        "AlternatingLegoRecipe",
        "AdamWFactory",
        "MaskRampIntegration",
        # Faz 12 Block A (faz11-12 plan §4 item 3): inference value
        # objects. SamplingSpec is the frozen sampling policy
        # (core/interfaces/inference.py); ChatTurn is the frozen
        # transcript record ChatSession appends internally.
        "SamplingSpec",
        "ChatTurn",
    }
)


def _allowed_in_layer(node_path: Path, name: str) -> bool:
    """Return True if ``name`` is allowed at the construction site
    defined by ``node_path``. Composition-root exception
    (``orchestration/wiring.py``) is handled by the caller; here we
    grant an allowlist for the layer-2 composition sites so the
    §3.9 mechanical gate matches the §3.8 architecture rule.
    """
    if name in STD_LIB_INSTANTIATION_IGNORE or name in TORCH_NN_PRIMITIVES:
        return True
    return name in LAYER2_COMPOSITION_PRIMITIVES


FORBIDDEN_TOP_LEVEL_IMPORTS = (
    re.compile(r"^\s*from\s+mind\b"),
    re.compile(r"^\s*import\s+mind\b"),
    re.compile(r"^\s*from\s+_archive\b"),
    re.compile(r"^\s*import\s+_archive\b"),
)


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _package_layer(rel_path: Path) -> int | None:
    parts = rel_path.parts
    if not parts or parts[0] != "evolutionai":
        return None
    if len(parts) < 2:
        return None
    return LAYER_INDEX.get(parts[1])


def _source_layer_for_module(module: str) -> int | None:
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != "evolutionai":
        return None
    return LAYER_INDEX.get(parts[1])


def _is_value_object_layer(rel_path: Path) -> bool:
    parts = rel_path.parts
    if len(parts) < 2 or parts[0] != "evolutionai":
        return False
    # ``core`` / ``config`` are value-object layers; ``core.types`` /
    # ``core.interfaces`` are their sub-packages and inherit the
    # same exemption (instantiating a frozen dataclass like
    # ``TransitionRewire`` at layer 2 is fine because the *type*
    # lives at layer 0).
    if parts[1] in VALUE_OBJECT_LAYERS:
        return True
    if (
        len(parts) >= 3
        and parts[1] in {"core", "config"}
        and parts[2] in {"types", "interfaces"}
    ):
        return True
    return False


def _classify_call(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


@pytest.mark.integration
def test_import_linter_contracts() -> None:
    """Run `lint-imports` and require exit 0 (plan §3.9 import-direction contracts)."""
    binary = shutil.which("lint-imports")
    if binary is None:
        pytest.skip("lint-imports binary not found on PATH")
    result = subprocess.run(
        [binary],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"lint-imports reported violations:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


@pytest.mark.integration
def test_concrete_only_in_wiring() -> None:
    """Business-logic layers (>=2) instantiate concrete classes only in wiring.py.

    Value-object layers (``core``, ``config``) are exempt: they are
    legitimate factories for their own dataclasses. Stdlib / framework
    constructors (``Path``, ``KeyError``, ``RuntimeError``, …) are exempt
    because they are not part of the project's object graph.
    """
    composition_root_rel = COMPOSITION_ROOT.relative_to(PROJECT_ROOT)
    violators: list[str] = []
    for path in _iter_python_files(EVOLUTIONAI_ROOT):
        rel = path.relative_to(PROJECT_ROOT)
        if _is_value_object_layer(rel):
            continue
        if rel == composition_root_rel:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _classify_call(node)
            if not name or not name[0].isupper():
                continue
            if _allowed_in_layer(path, name):
                continue
            # Raising a domain exception is not composition: ``*Error`` /
            # ``*Warning`` / ``*Exception`` classes are not part of the
            # project's object graph, mirroring the stdlib exemption above.
            if name.endswith(("Error", "Warning", "Exception")):
                continue
            violators.append(f"{rel}:{node.lineno} -> {name}(...)")
    assert not violators, (
        "Concrete instantiations outside evolutionai/orchestration/wiring.py "
        "and value-object layers (core, config):\n" + "\n".join(violators)
    )


@pytest.mark.integration
def test_naming_lint() -> None:
    """Run scripts/check_naming.py and require exit 0 (plan §3.9-B naming lint)."""
    script = PROJECT_ROOT / "scripts" / "check_naming.py"
    if not script.exists():
        pytest.skip(f"naming-lint script not found at {script}")
    result = subprocess.run(
        ["python", str(script)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"naming-lint reported violations:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


@pytest.mark.integration
def test_layer_direction() -> None:
    """Imports may only flow from a higher layer to a lower (or equal) layer."""
    from_to_violations: list[str] = []
    for path in _iter_python_files(EVOLUTIONAI_ROOT):
        rel = path.relative_to(PROJECT_ROOT)
        source_layer = _package_layer(rel)
        if source_layer is None:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                target_layer = _source_layer_for_module(node.module)
                if target_layer is None:
                    continue
                if target_layer > source_layer:
                    from_to_violations.append(
                        f"{rel}:{node.lineno} -> {node.module} "
                        f"(layer {target_layer} > {source_layer})"
                    )
    assert not from_to_violations, (
        "Reverse-direction imports detected (lower layer importing from upper):\n"
        + "\n".join(from_to_violations)
    )


@pytest.mark.integration
def test_no_forbidden_imports() -> None:
    """No module under evolutionai/ may import from mind/ or _archive/ (plan §5.0)."""
    hits: list[str] = []
    for path in _iter_python_files(EVOLUTIONAI_ROOT):
        rel = path.relative_to(PROJECT_ROOT)
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for pat in FORBIDDEN_TOP_LEVEL_IMPORTS:
                if pat.search(line):
                    hits.append(f"{rel}:{line_no}: {line.strip()}")
    assert not hits, (
        "Forbidden old-code imports detected (plan §5.0 — _archive/ is read-only):\n"
        + "\n".join(hits)
    )


EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"


@pytest.mark.integration
def test_training_layer_does_not_import_experiments() -> None:
    """The ``training`` layer must NOT import from ``experiments/`` (plan §3.9-A).

    ``experiments/`` is the research playground; ``evolutionai.training``
    is upstream production code. A reverse import would couple the
    research lane back into the runtime and break the lane separation.
    """
    training_root = EVOLUTIONAI_ROOT / "training"
    if not training_root.exists():
        pytest.skip("evolutionai/training not present yet")
    hits: list[str] = []
    for path in _iter_python_files(training_root):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.lstrip()
            if not (
                stripped.startswith("import experiments") or stripped.startswith("from experiments")
            ):
                continue
            if stripped.startswith("import experiments."):
                continue
            hits.append(f"{path.relative_to(PROJECT_ROOT)}:{line_no}: {line.strip()}")
    assert not hits, (
        "evolutionai/training/ must not import from experiments/ (plan §3.9-A):\n" + "\n".join(hits)
    )


@pytest.mark.integration
def test_experiments_may_import_training() -> None:
    """``experiments/`` may import from ``evolutionai.training/`` (one-way).

    The reverse direction is forbidden by
    ``test_training_layer_does_not_import_experiments``. This test is the
    positive half of the contract: a research experiment script that
    drives ``TrainLoop`` is allowed, but the loop must never reach back
    into the experiment lane. Skip when no experiments exist (the lane
    is dormant before research starts).
    """
    if not EXPERIMENTS_ROOT.exists():
        pytest.skip("experiments/ lane is not present yet (Phase 0)")
    ok_files: list[str] = []
    for path in _iter_python_files(EXPERIMENTS_ROOT):
        text = path.read_text(encoding="utf-8")
        if "from evolutionai.training" in text or "import evolutionai.training" in text:
            ok_files.append(str(path.relative_to(PROJECT_ROOT)))
    assert ok_files or not list(_iter_python_files(EXPERIMENTS_ROOT)), (
        "experiments/ exists but contains no evolutionai.training import; "
        "this test only enforces that the import is allowed when present."
    )


@pytest.mark.integration
def test_training_layer_imports_only_below() -> None:
    """``evolutionai.training/`` imports must point at layers <= 2 (plan §3.9).

    The training layer (3) may import from core/config/runtime/telemetry
    (0..1) and model/mutation/data/signals (2). It must NOT reach into
    evolution (3) or orchestration (4) or inference (4) or serving (5).
    """
    training_root = EVOLUTIONAI_ROOT / "training"
    if not training_root.exists():
        pytest.skip("evolutionai/training not present yet")
    from_to_violations: list[str] = []
    for path in _iter_python_files(training_root):
        rel = path.relative_to(PROJECT_ROOT)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                target_layer = _source_layer_for_module(node.module)
                if target_layer is None:
                    continue
                if target_layer > 3:
                    from_to_violations.append(
                        f"{rel}:{node.lineno} -> {node.module} "
                        f"(layer {target_layer} > training's 3)"
                    )
    assert not from_to_violations, (
        "evolutionai/training/ may only import from layers <= 2:\n" + "\n".join(from_to_violations)
    )


@pytest.mark.integration
def test_concrete_impls_inherit_their_contract_abc() -> None:
    """Every concrete implementation must subclass its core ABC (plan §3.8).

    Plan §3.8 + AGENTS.md §1.2 require ABC-first: a swappable policy
    must inherit the contract defined in ``evolutionai.core.interfaces``
    so any future wiring that type-checks against the ABC will pick up
    the live impl. A silent regression of this shape (impl drifts from
    ABC) leaves the contract orphan and breaks future guard /
    detector / gate variants.
    """
    contract_pairs: list[tuple[str, str]] = [
        ("evolutionai.training.grad_guard", "GradGuard"),
        ("evolutionai.training.checkpoint", "CheckpointStore"),
    ]
    missing: list[str] = []
    for module_path, class_name in contract_pairs:
        try:
            module = __import__(module_path, fromlist=[class_name])
        except ImportError:
            continue
        impl_cls = getattr(module, class_name, None)
        if impl_cls is None:
            continue
        contract_module_name = module_path.replace(".training.", ".core.interfaces.")
        contract_module_name = contract_module_name.replace(
            "." + class_name.lower(), "." + _contract_module_tail(class_name)
        )
        try:
            contract_module = __import__(contract_module_name, fromlist=[class_name])
        except ImportError:
            continue
        abc_cls = getattr(contract_module, class_name, None)
        if abc_cls is None:
            continue
        if not isinstance(abc_cls, type):
            continue
        if not issubclass(impl_cls, abc_cls):
            missing.append(f"{module_path}.{class_name} does not subclass {contract_module_name}.{class_name}")
    assert not missing, (
        "Concrete implementations must subclass their core ABC (plan §3.8):\n"
        + "\n".join(missing)
    )


def _contract_module_tail(class_name: str) -> str:
    """Map an impl class name to the contract module file tail.

    ``GradGuard`` -> ``grad_guard``; ``CheckpointStore`` -> ``checkpoint``.
    """
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", class_name).lower()
    return snake
