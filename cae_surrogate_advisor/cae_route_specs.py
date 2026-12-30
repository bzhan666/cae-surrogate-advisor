"""Single source of truth for surrogate routes A-F."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RouteSpec:
    min_packages: tuple[str, ...]
    optimal_packages: tuple[str, ...]
    primary: str
    library_alternatives: tuple[str, ...]
    primary_packages: tuple[str, ...]
    alternative_packages: tuple[str, ...]
    implementation_recipe: tuple[str, ...]
    architecture: str
    install: str
    docker_needed: bool = False
    docker_image: str | None = None
    reference_tutorials: tuple[str, ...] = ()


ROUTE_SPECS: dict[str, RouteSpec] = {
    "A": RouteSpec(
        min_packages=("numpy",),
        optimal_packages=("numpy",),
        primary="numpy lstsq",
        library_alternatives=(),
        primary_packages=(),
        alternative_packages=(),
        implementation_recipe=(
            "Assemble the train-only design matrix [1, standardized inputs].",
            "Fit fields with numpy.linalg.lstsq and store coefficients plus "
            "standardization metadata.",
            "Validate on the producer test split and ship the basis directly.",
        ),
        architecture="linear basis (no training needed - ship the G1 basis)",
        install="pip install numpy",
    ),
    "B": RouteSpec(
        # EZyRB's reduction/AE modules import torch at import time, so a
        # find_spec("ezyrb") hit alone does not make Route B runnable.
        min_packages=("numpy", "EZyRB", "torch"),
        optimal_packages=("numpy", "EZyRB", "torch", "OpenTURNS"),
        primary="EZyRB (POD + RBF/Kriging/MLP)",
        library_alternatives=("OpenTURNS (KL + PCE)", "SMT (PODI)"),
        primary_packages=("EZyRB",),
        alternative_packages=("SMT", "OpenTURNS"),
        implementation_recipe=(
            "Stack training snapshots into a field matrix and compute POD modes, "
            "choosing rank by held-out reconstruction error.",
            "Project each training field to modal coefficients.",
            "Fit RBF, Kriging or MLP coefficient regressors with EZyRB.",
            "Reconstruct held-out fields and report coefficient, field and peak "
            "errors separately.",
        ),
        architecture="POD + RBF/Kriging/MLP coefficient regression",
        install="pip install ezyrb",
        reference_tutorials=(
            "https://github.com/mathLab/EZyRB/blob/master/tutorials/tutorial-1.ipynb",
            "https://github.com/mathLab/EZyRB/blob/master/tutorials/tutorial-2.ipynb",
        ),
    ),
    "C": RouteSpec(
        min_packages=("numpy", "PyDMD"),
        optimal_packages=("numpy", "PyDMD"),
        primary="PyDMD",
        library_alternatives=("modred",),
        primary_packages=("PyDMD",),
        alternative_packages=("scipy",),
        implementation_recipe=(
            "Arrange snapshots as time or frequency x spatial channels and retain "
            "the producer scenario split.",
            "Use PyDMD for DMD, DMDc, PiDMD or ParametricDMD, or use scipy/vector "
            "fitting for FRF and input-output data.",
            "Validate complete held-out trajectories, including phase, amplitude "
            "and long-horizon stability.",
            "Export the modal operator and interpolation metadata with the ROM.",
        ),
        architecture="DMD / Koopman modal decomposition + time continuation",
        install="pip install pydmd",
        reference_tutorials=(
            "https://github.com/PyDMD/PyDMD/tree/master/tutorials/tutorial1",
            "https://github.com/PyDMD/PyDMD/tree/master/tutorials/tutorial7",
            "https://github.com/PyDMD/PyDMD/tree/master/tutorials/tutorial10",
        ),
    ),
    "D": RouteSpec(
        min_packages=("numpy", "torch", "PhysicsNeMo"),
        optimal_packages=("numpy", "torch", "PhysicsNeMo", "pyvista"),
        primary="PhysicsNeMo (model family confirmed via physicsnemo-discover)",
        library_alternatives=("NeuralOperator", "DeepXDE"),
        primary_packages=("PhysicsNeMo", "torch"),
        alternative_packages=(),
        implementation_recipe=(
            "Use physicsnemo-discover (fallback references/PHYSICSNEMO_EXAMPLES.md, "
            "marked unverified) to pick candidate model families and official "
            "examples for the data shape; confirm one model family with the user.",
            "Adapt the official example's datapipe and model into a project "
            "training_entrypoint that writes checkpoint.pt, architecture.json "
            "and metrics.json (no built-in trainer ships with this skill).",
            "Use train-only normalization, per-case physical relative loss and "
            "hard boundary-condition enforcement where applicable.",
            "Run in the official PhysicsNeMo Docker image, import the checkpoint "
            "as a neural_operator package, then run field, peak, latency and "
            "OOD acceptance checks.",
        ),
        architecture=(
            "PhysicsNeMo neural operator (model family confirmed via "
            "physicsnemo-discover; project training_entrypoint required)"
        ),
        install="pip install nvidia-physicsnemo",
        docker_needed=True,
        docker_image="nvcr.io/nvidia/physicsnemo/physicsnemo:26.03",
    ),
    "E": RouteSpec(
        min_packages=("numpy",),
        optimal_packages=("numpy", "SMT"),
        primary="SMT (kriging/RBF/PCE)",
        library_alternatives=("sklearn", "XGBoost"),
        primary_packages=("SMT",),
        alternative_packages=("scikit-learn", "XGBoost"),
        implementation_recipe=(
            "Fit a term-selected polynomial baseline before a larger learner.",
            "Fit SMT Kriging/RBF/PCE, or compare scikit-learn GPR and XGBoost.",
            "Use cross-validation or the producer split and report absolute error "
            "at zero/near-zero outputs.",
            "Add uncertainty or conformal intervals before deployment decisions.",
        ),
        architecture="scalar response surface (kriging / XGBoost)",
        install="pip install smt",
        reference_tutorials=(
            "https://github.com/SMTorg/smt/blob/master/tutorial/PODI/SMT_PODI_tutorial.ipynb",
        ),
    ),
    "F": RouteSpec(
        # The default Krylov projection is pure scipy (splu); pyMOR is only
        # needed for IRKA, so it belongs to the optimal stack, not the minimum.
        min_packages=("numpy", "scipy"),
        optimal_packages=("numpy", "scipy", "pyMOR"),
        primary="scipy (rational Krylov); pyMOR optional for IRKA",
        library_alternatives=("libROM (MPI-parallel, MFEM)",),
        primary_packages=("scipy",),
        alternative_packages=(),
        implementation_recipe=(
            "Load the first-order state-space matrices (A/B/C[/D][/E]) from a "
            ".mat, .npz or Twin Builder ROM Builder .red container; factor the "
            "descriptor form E*dx/dt = A*x + B*u into a standard system.",
            "Build a one-sided block rational Krylov basis (shift=0 matches DC; "
            "multi-shift IRKA for tighter transients) with scipy.sparse.linalg."
            "splu; pyMOR supplies the LTIModel wrapper and IRKA (params "
            "method=krylov|irka|both, irka_projection=orth|biorth); IRKA "
            "needs a stage basis on large systems, and with projection='orth' "
            "the projected E is not identity, so reduce the generalized form "
            "before reading the spectrum.",
            "Validate against the full-order unit-step response (exact ZOH up "
            "to 1000 states, then budgeted BDF2 substeps with one sparse solve "
            "per substep) per input/output pair; select on effective relL2 "
            "(measured plus reference error estimate) and report the reduced "
            "spectrum.",
            "Export the reduced state space as npz + Modelica and report the "
            "vendor .red fidelity when present.",
        ),
        architecture="projection ROM (rational Krylov / IRKA, state space)",
        install="pip install scipy; IRKA: pip install pymor",
        reference_tutorials=(
            "https://docs.pymor.org/latest/getting_started.html",
        ),
    ),
}


def _derived_views() -> tuple[dict, dict, dict, dict, dict, dict, dict, dict]:
    requirements = {
        route: {
            "min": list(spec.min_packages),
            "optimal": list(spec.optimal_packages),
        }
        for route, spec in ROUTE_SPECS.items()
    }
    libraries = {
        route: {
            "primary": spec.primary,
            "alternatives": list(spec.library_alternatives),
        }
        for route, spec in ROUTE_SPECS.items()
    }
    primary_packages = {
        route: list(spec.primary_packages) for route, spec in ROUTE_SPECS.items()
    }
    alternative_packages = {
        route: list(spec.alternative_packages) for route, spec in ROUTE_SPECS.items()
    }
    recipes = {
        route: list(spec.implementation_recipe)
        for route, spec in ROUTE_SPECS.items()
    }
    architectures = {
        route: spec.architecture for route, spec in ROUTE_SPECS.items()
    }
    details = {}
    for route, spec in ROUTE_SPECS.items():
        detail = {
            "primary": spec.primary,
            "install": spec.install,
            "docker_needed": spec.docker_needed,
        }
        if spec.library_alternatives:
            detail["alternatives"] = ", ".join(spec.library_alternatives)
        if spec.docker_image:
            detail["docker_image"] = spec.docker_image
        details[route] = detail
    tutorials = {
        route: list(spec.reference_tutorials)
        for route, spec in ROUTE_SPECS.items()
    }
    return (
        requirements, libraries, primary_packages, alternative_packages,
        recipes, architectures, details, tutorials,
    )


(
    ROUTE_REQUIREMENTS,
    ROUTE_LIBRARIES,
    ROUTE_PRIMARY_PACKAGES,
    ROUTE_ALTERNATIVE_PACKAGES,
    ROUTE_IMPLEMENTATION_RECIPES,
    ROUTE_ARCHITECTURE,
    ROUTE_LIBRARIES_DETAIL,
    ROUTE_REFERENCE_TUTORIALS,
) = _derived_views()
