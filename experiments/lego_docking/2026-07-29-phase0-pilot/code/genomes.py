"""Phase-0 feasibility/power pilot -- genome manifest generator.

Pre-registered constraints (protocol section "Port sayısı genomdan SONRA
rastgelelenir", council item 8): the port count is drawn AFTER the
genome, from a SEPARATE RNG instance, so genome topology and port count
are statistically independent -- the council's reason: today's producer
draws port count together with the genome, so the "mechanism effect" and
the "campaign-policy effect" never get separated. We fix that here.

Two fixed seeds:
  - GENERATOR_SEED -> ``random_legos.generate`` (the topology source).
    ``random.Random(int(GENERATOR_SEED))`` so the candidate set is
    reproducible across machines.
  - PORT_COUNT_SEED -> an independent ``random.Random`` instance used
    ONLY to draw ``n_ports`` per genome (after the genome is locked).
    Its initial state is decoupled from the topology RNG: a fresh
    ``random.Random(PORT_COUNT_SEED)`` is constructed once at manifest
    build time and NEVER shared with the topology RNG.

24 genomes: each ``(genome_id, arch_hash, trainable_param_count, n_ports,
both_seeds)`` row is written to ``results/genome_manifest.json`` BEFORE
any training, and the manifest hash is the pre-registered identifier the
runner uses to skip work when rows already exist (resumability).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SURROGATE_CODE = (
    REPO
    / "experiments"
    / "growth_surrogate"
    / "2026-07-06-probe-discrimination"
    / "code"
)
for _p in (str(HERE), str(REPO), str(SURROGATE_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import random_legos as RL  # noqa: E402
from arms import GenomeSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Pre-registered seeds (these are frozen -- pre-registered in protocol.md).
# ---------------------------------------------------------------------------
GENERATOR_SEED: int = 20260729
PORT_COUNT_SEED: int = 31415
TARGET_GENOME_COUNT: int = 24

# The zero-port condition is an ARM, never an incumbent draw. Drawing zero
# here would make an incumbent cell collapse onto the zero-port control.
PORT_COUNT_RANGE: tuple[int, ...] = (1, 2)


@dataclass(frozen=True)
class GenomeManifestEntry:
    """One row in ``genome_manifest.json`` -- the pre-registered identity."""
    genome_id: str
    architecture_hash: str
    trainable_param_count: int
    n_ports: int
    depth: int
    attention_sequence: list[str]
    position_sequence: list[str]
    ffn_kind_sequence: list[str]
    norm_sequence: list[str]
    ffn_hidden_mult_sequence: list[float]
    hyper_ports: list[int]
    generator_seed: int
    port_count_seed: int
    generator_version: str


@dataclass(frozen=True)
class GenomeManifest:
    """The complete manifest, written once before any training."""
    generator_seed: int
    port_count_seed: int
    generator_version: str
    scale_path_id: str
    base_param_count: int
    lego_param_min: int
    lego_param_max: int
    depth_range: tuple[int, int]
    n_base_blocks: int
    genomes: list[GenomeManifestEntry]


def build_genome_manifest(
    *,
    base_spec: Any = None,
    results_dir: Path | str,
    scale_path_id: str = "scale_1",
    target_count: int = TARGET_GENOME_COUNT,
    max_attempts: int = 2000,
    generator_seed: int = GENERATOR_SEED,
    port_count_seed: int = PORT_COUNT_SEED,
) -> tuple[GenomeManifest, list[GenomeSpec]]:
    """Generate ``target_count`` genomes (with independent port counts) and write
    the manifest.

    Returns ``(manifest, genome_specs)``: the manifest is also persisted
    to ``results_dir/genome_manifest.json`` so the runner can verify the
    pre-registered identity.
    """
    results_dir = Path(results_dir)
    manifest_path = results_dir / "genome_manifest.json"
    if manifest_path.is_file() and manifest_path.stat().st_size > 0:
        try:
            existing = load_manifest(results_dir)
            _validate_manifest_identity(
                existing,
                generator_seed=int(generator_seed),
                port_count_seed=int(port_count_seed),
                target_count=int(target_count),
            )
        except (OSError, TypeError, ValueError, KeyError) as exc:
            raise SystemExit(
                "refusing to overwrite non-empty genome manifest: "
                f"{manifest_path} ({exc})"
            ) from exc
        return existing, _genome_specs_from_manifest(existing)

    from evolutionai.config.base_run import BASE_RUN_SPEC
    if base_spec is None:
        base_spec = BASE_RUN_SPEC

    profile = _resolve_scale_profile(scale_path_id)
    n_base_blocks = int(getattr(base_spec, "n_layers", 16))
    param_min, param_max = profile["param_range"]
    depth_range = profile["depth_range"]

    cfg = RL.GeneratorConfig(
        target_candidates=int(target_count),
        max_attempts=int(max_attempts),
        seed=int(generator_seed),
        depth_min=int(depth_range[0]),
        depth_max=int(depth_range[1]),
        d_model_min=int(base_spec.dim),
        d_model_max=int(base_spec.dim),
        ffn_hidden_mult_min=2.0,
        ffn_hidden_mult_max=4.0,
        hyper_port_count_min=1,
        hyper_port_count_max=2,
        min_total_trainable_params=int(param_min),
        max_total_trainable_params=int(param_max),
        n_base_blocks=int(n_base_blocks),
    )
    accepted = RL.generate(cfg, base_spec=base_spec)["accepted"]
    if len(accepted) < int(target_count):
        raise RuntimeError(
            f"only {len(accepted)} genomes accepted under the budget; "
            f"need {target_count}. Raise max_attempts or relax the band."
        )

    # Independent port-count RNG: constructed FRESH, never shared with the
    # topology generator. Only the count is drawn from this stream. Port
    # positions are restamped deterministically so regenerating the count
    # stream consumes exactly one draw per genome.
    port_rng = random.Random(int(port_count_seed))
    entries: list[GenomeManifestEntry] = []
    genome_specs: list[GenomeSpec] = []
    seen_effective_hashes: set[str] = set()
    for cand in accepted[: int(target_count)]:
        n_ports = port_rng.choice(PORT_COUNT_RANGE)
        # Re-stamp hyper_ports so the effective architecture matches the
        # independent count. The topology generator's own ports are not the
        # count source.
        new_ports = _restamp_hyper_ports(
            cand.spec.hyper_ports,
            int(n_ports),
            int(n_base_blocks),
            architecture_key=str(cand.architecture_hash),
        )
        from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec
        effective_hash = _arch_hash(cand.spec.layers, new_ports)
        if effective_hash in seen_effective_hashes:
            raise RuntimeError(
                "independent port restamping produced a duplicate effective "
                f"architecture hash: {effective_hash}"
            )
        seen_effective_hashes.add(effective_hash)
        genome_id = f"rl_s{int(generator_seed)}_{effective_hash}"
        spec = LegoSpec(
            name=genome_id,
            layers=cand.spec.layers,
            hyper_ports=tuple(int(p) for p in new_ports),
            gate_type=GATE_PLASTIC,
            exit_gate=cand.spec.exit_gate,
            exit_gate_max_iters=cand.spec.exit_gate_max_iters,
            extras=dict(cand.spec.extras),
        )
        meta = dict(cand.metadata)
        measured = RL.island_param_count(spec, base_spec)
        entry = GenomeManifestEntry(
            genome_id=genome_id,
            architecture_hash=effective_hash,
            trainable_param_count=int(measured),
            n_ports=int(n_ports),
            depth=int(meta.get("depth", len(cand.spec.layers))),
            attention_sequence=list(meta.get("attention_sequence", [])),
            position_sequence=list(meta.get("position_sequence", [])),
            ffn_kind_sequence=list(meta.get("ffn_kind_sequence", [])),
            norm_sequence=list(meta.get("norm_sequence", [])),
            ffn_hidden_mult_sequence=list(
                meta.get("ffn_hidden_mult_sequence", [])
            ),
            hyper_ports=list(new_ports),
            generator_seed=int(generator_seed),
            port_count_seed=int(port_count_seed),
            generator_version=str(meta.get("generator_version", "3")),
        )
        entries.append(entry)
        genome_specs.append(
            GenomeSpec(
                spec=spec,
                architecture_hash=effective_hash,
                trainable_param_count=int(measured),
                n_ports=int(n_ports),
                genome_id=genome_id,
            )
        )

    manifest = GenomeManifest(
        generator_seed=int(generator_seed),
        port_count_seed=int(port_count_seed),
        generator_version=str(entries[0].generator_version if entries else "3"),
        scale_path_id=str(scale_path_id),
        base_param_count=int(profile["base_param_count"]),
        lego_param_min=int(param_min),
        lego_param_max=int(param_max),
        depth_range=(int(depth_range[0]), int(depth_range[1])),
        n_base_blocks=int(n_base_blocks),
        genomes=entries,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest, genome_specs


def _arch_hash(layers: tuple[dict, ...], hyper_ports: tuple[int, ...]) -> str:
    """Hash the effective architecture after the independent port draw."""
    payload = json.dumps(
        {
            "layers": [dict(sorted(layer.items())) for layer in layers],
            "hyper_ports": [int(port) for port in hyper_ports],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _restamp_hyper_ports(
    original: tuple[int, ...],
    n_ports: int,
    n_base: int,
    *,
    architecture_key: str,
) -> tuple[int, ...]:
    """Return a valid deterministic port tuple of the independently drawn size.

    The count stream must consume one draw per genome, so this helper does not
    draw from that RNG. Existing generator ports are retained where possible;
    missing positions are selected by a deterministic digest-derived rotation.
    """
    requested = int(n_ports)
    if requested not in PORT_COUNT_RANGE:
        raise ValueError(f"n_ports must be one of {PORT_COUNT_RANGE}, got {requested}")
    valid = sorted({int(port) for port in original if 0 <= int(port) < int(n_base)})
    selected = valid[:requested]
    if len(selected) < requested:
        available = [index for index in range(int(n_base)) if index not in selected]
        digest = hashlib.sha256(
            f"{architecture_key}:{requested}".encode()
        ).digest()
        if available:
            offset = int.from_bytes(digest[:8], "big") % len(available)
            rotated = available[offset:] + available[:offset]
            selected.extend(rotated[: requested - len(selected)])
    if len(selected) != requested:
        raise ValueError(
            f"cannot construct {requested} distinct ports from n_base={n_base}"
        )
    return tuple(sorted(selected))


def _resolve_scale_profile(scale_path_id: str) -> dict:
    """Return a minimal profile dict used by the manifest builder.

    Avoids the engine's ``resolve_scale`` so the manifest builder is
    pure-Python + stdlib at import time; the actual scale-side
    resolution is performed by the runner (which can pull in torch).
    """
    if scale_path_id == "scale_1":
        return {
            "base_param_count": 8_896_146,
            "param_range": (310_000, 2_790_000),
            "depth_range": (1, 4),
        }
    return {
        "base_param_count": 57_364_307,
        "param_range": (2_000_000, 18_000_000),
        "depth_range": (1, 4),
    }


def load_manifest(results_dir: Path | str) -> GenomeManifest:
    """Load a previously-written manifest."""
    results_dir = Path(results_dir)
    raw = json.loads((results_dir / "genome_manifest.json").read_text(
        encoding="utf-8"
    ))
    entries = [
        GenomeManifestEntry(**dict(entry)) for entry in raw.pop("genomes")
    ]
    raw["genomes"] = entries
    raw["depth_range"] = tuple(raw["depth_range"])
    return GenomeManifest(**raw)


def _validate_manifest_identity(
    manifest: GenomeManifest,
    *,
    generator_seed: int,
    port_count_seed: int,
    target_count: int,
) -> None:
    """Validate a persisted manifest before it is reused."""
    if int(manifest.generator_seed) != int(generator_seed):
        raise ValueError("generator_seed does not match the requested run")
    if int(manifest.port_count_seed) != int(port_count_seed):
        raise ValueError("port_count_seed does not match the requested run")
    if len(manifest.genomes) != int(target_count):
        raise ValueError(
            f"manifest has {len(manifest.genomes)} genomes, expected {target_count}"
        )
    for entry in manifest.genomes:
        if int(entry.n_ports) not in PORT_COUNT_RANGE:
            raise ValueError(
                f"manifest entry {entry.genome_id} has invalid n_ports={entry.n_ports}"
            )
        if len(entry.hyper_ports) != int(entry.n_ports):
            raise ValueError(
                f"manifest entry {entry.genome_id} has inconsistent hyper_ports"
            )


def _genome_specs_from_manifest(manifest: GenomeManifest) -> list[GenomeSpec]:
    """Convert persisted entries to arm-builder value objects."""
    from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec

    genomes: list[GenomeSpec] = []
    for entry in manifest.genomes:
        layers = tuple(
            {
                "position": entry.position_sequence[index],
                "attention": entry.attention_sequence[index],
                "ffn": entry.ffn_kind_sequence[index],
                "norm": entry.norm_sequence[index],
                "cross": "none",
                "ffn_hidden_mult": entry.ffn_hidden_mult_sequence[index],
            }
            for index in range(int(entry.depth))
        )
        spec = LegoSpec(
            name=str(entry.genome_id),
            layers=layers,
            hyper_ports=tuple(int(port) for port in entry.hyper_ports),
            gate_type=GATE_PLASTIC,
        )
        genomes.append(
            GenomeSpec(
                spec=spec,
                architecture_hash=str(entry.architecture_hash),
                trainable_param_count=int(entry.trainable_param_count),
                n_ports=int(entry.n_ports),
                genome_id=str(entry.genome_id),
            )
        )
    return genomes


__all__ = [
    "GENERATOR_SEED",
    "PORT_COUNT_SEED",
    "TARGET_GENOME_COUNT",
    "PORT_COUNT_RANGE",
    "GenomeManifestEntry",
    "GenomeManifest",
    "build_genome_manifest",
    "load_manifest",
]
