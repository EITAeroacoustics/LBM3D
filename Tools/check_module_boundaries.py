"""Check source ownership, imports, production links and installed headers."""

from __future__ import annotations

from collections.abc import Iterator
from os.path import normpath
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HEADER_SUFFIXES = {".H", ".h", ".hh", ".hpp", ".hxx", ".cuh"}
UNIT_SUFFIXES = {".cpp", ".cc", ".cxx", ".cu", ".c", ".C"}
SOURCE_SUFFIXES = HEADER_SUFFIXES | UNIT_SUFFIXES
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
# Only direct source references are checked, without expanding C++ macros.
NON_CODE = re.compile(
    r'//[^\n]*|/\*.*?\*/|R"(?P<tag>[^\s()\\]{0,16})\(.*?\)(?P=tag)"'
    r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])'""",
    re.DOTALL,
)
ADVANCE = re.compile(r"(?:\.|->|::)\s*(?:AdvanceOneStep|AdvanceAA)\s*\(")
DEVICE_IO = (
    (re.compile(r"\b(cuda[A-Z]\w*)\s*\("), "Source/Input/DeviceTelemetry.H"),
    (re.compile(r"\b(cg_\w+)\s*\("), "Source/Output/GridCgns.cpp"),
)
MPI_CALL = re.compile(r"\b(P?MPI_\w+)\s*\(")
# The global functions (e.g. H5free_memory) have no uppercase module prefix.
# Also catch function pointers and deleters, constants, types and C++ names.
HDF5_NATIVE = re.compile(
    r"\b(H5\w+|H5(?=\s*::)|"
    r"h(?:id|s?size|err|tri|bool|addr|vl|obj_ref|dset_reg_ref)_t)\b"
)
HDF5_HEADER = re.compile(r"(?:hdf5(?:_hl)?|H5\w+)\.h", re.IGNORECASE)
HDF5_BACKENDS = {
    "Source/CaseIO/Hdf5Archive.cpp",
    "Source/CaseIO/Hdf5Storage.H",
    "Source/CaseIO/Mpio.H",
    "Source/CaseIO/ParallelSeries.cpp",
    "Source/CaseIO/RepairImage.cpp",
}
HDF5_PRIVATE_HEADERS = {
    Path(path).name for path in HDF5_BACKENDS if Path(path).suffix in HEADER_SUFFIXES
}
SOURCE_HEADER = re.compile(
    r"Source/[A-Za-z0-9_./-]+(?:"
    + "|".join(re.escape(ext) for ext in sorted(HEADER_SUFFIXES))
    + r")\b"
)
ALLOWED_IMPORTS = {
    "Model": set(),
    "Input": set(),
    "Case": {"Model"},
    "CaseIO": {"Case", "Model"},
    "Preprocess": {"Input", "CaseIO", "Case", "Model"},
    "LBM3D": {"Model"},
    "SlidingInterface": set(),  # Header-only research operators.
    "Refinement": {"LBM3D"},
    "Solver": {"LBM3D", "Refinement"},
    "IBM": {"LBM3D", "Case", "Model"},
    "Sampling": {"LBM3D", "Model", "Case"},
    "Output": {"Sampling", "Input", "Solver", "LBM3D", "CaseIO", "Case", "IBM"},
    "Application": {
        "Sampling",
        "Output",
        "Input",
        "Solver",
        "LBM3D",
        "IBM",
        "CaseIO",
        "Case",
    },
}

# A new file in either split directory starts on the lower layer. Register
# hierarchy and writer components explicitly, including their private headers.
MODULE_TARGETS = {
    "Input": "lbm3d_input",
    "CaseIO": "lbm3d_caseio",
    "Preprocess": "exaflow_preprocess",
    "LBM3D": "lbm3d_kernel",
    "Solver": "lbm3d_solver",
    "Refinement": "lbm3d_hierarchy",
    "IBM": "lbm3d_ibm",
    "Sampling": "exaflow",
    "Output": "exaflow",
    "Application": "exaflow",
}
# Exact cross-module contracts only. The CPU writer consumes the host support API.
SUPPORT_IMPORT = (
    "Source/Preprocess/preprocess.cpp",
    "Source/Sampling/SurfaceSupport.H",
)
PUBLIC_IMPORTS = {
    SUPPORT_IMPORT,
    ("Source/SlidingInterface/Transfer.H", "Source/LBM3D/Collision.H"),
    ("Source/Solver/MultiRegionDriver.H", "Source/Model/CaseRegion.H"),
    ("Source/Application/JointSurfacePlan.H", "Source/Model/CaseRegion.H"),
}
# Reused header-only helpers and public headers exported by the solver.
# No application, input library or direct kernel link is implied.
FWH_HEADERS = {
    "Source/LBM3D/ArrayCapacity.H",
    "Source/LBM3D/CollectiveCallback.H",
    "Source/LBM3D/LBM3D.H",
    "Source/LBM3D/InitialStateWriter.H",
    "Source/LBM3D/OddBoundaryLinks.H",
    "Source/LBM3D/PhysicalPopulations.H",
    "Source/Input/StagedTextFile.H",
    "Source/Input/DeviceTelemetry.H",
    "Source/Sampling/CentroidFit.H",
    "Source/Sampling/OutputMask.H",
}
SPLIT_COMPONENTS = {
    "Source/Preprocess/DistributedRecords": "lbm3d_distributed_records",
    **{
        f"Source/Preprocess/{unit}": "lbm3d_stl"
        for unit in (
            "SurfelTypes",
            "StlSurface",
            "SurfaceIntersection",
            "DistributedSurfaceIntersection",
            "DistributedSurfaceValidation",
        )
    },
    "Source/Application/JointSurfacePlan": "lbm3d_fwh",
    "Source/Application/CheckpointBlocks": "lbm3d_fwh",
    "Source/Application/NativeCheckpoint": "lbm3d_fwh",
    "Source/Output/SurfaceSeries": "lbm3d_fwh",
    "Source/Sampling/SurfaceSupport": "lbm3d_fwh",
    "Source/Sampling/CentroidBudget": "lbm3d_fwh",
    "Source/Sampling/SurfelSampler": "lbm3d_fwh",
    "Source/Sampling/ArrayBudget": "lbm3d_fwh",
    "Source/Sampling/SampleStorage": "lbm3d_fwh",
    "Source/Sampling/SolidSurface": "lbm3d_fwh",
    "Source/Sampling/SurfaceData": "lbm3d_fwh",
    "Source/Sampling/SurfaceCollectives": "lbm3d_fwh",
    "Source/Sampling/SurfaceRows": "lbm3d_fwh",
    "Source/Solver/FixedHierarchyDriver": "lbm3d_hierarchy",
    "Source/Solver/CompositeMetrics": "lbm3d_hierarchy",
    "Source/Solver/CompositeMetricsPlan": "lbm3d_hierarchy",
    "Source/CaseIO/GeneratedPackage": "lbm3d_caseio_writer",
    "Source/CaseIO/CasePackageWriter": "lbm3d_caseio_writer",
    "Source/CaseIO/EbPackageWriter": "lbm3d_caseio_writer",
    "Source/CaseIO/SpongePackageWriter": "lbm3d_caseio_writer",
    "Source/CaseIO/SurfelBoxWriter": "lbm3d_caseio_writer",
}
# These case libraries ship in the CPU executable. Other benchmark sources
# remain independent tests or research programs.
CASE_SOURCES = {
    "Benchmarks/ChannelWMLES/PreprocessCase.cpp": "lbm3d_channel_case",
    "Benchmarks/TGV3D/PreprocessCase.cpp": "lbm3d_tgv3d_case",
    "Benchmarks/SquareDuct/PreprocessCase.cpp": "lbm3d_square_duct_case",
    "Benchmarks/Sphere3D/PreprocessCase.cpp": "lbm3d_sphere3d_case",
}
TEST_HOOK_SOURCES = {
    "Tests/Core/MpiProfile.cpp": "lbm3d_kernel",
    "Tests/Core/StateStream.cpp": "exaflow",
    "Tests/PackageConsumer/VelocityObserver.cpp": "exaflow",
}
EXTERNAL_SOURCES = {
    **CASE_SOURCES,
    **TEST_HOOK_SOURCES,
    "Postprocess/FWH/Pack.cpp": "exaflow_fwh_pack",
    "Tools/amrex_layout.cpp": "lbm3d_layout",
    "Tools/verification/compare_state.cpp": "lbm3d_compare_state",
}


def source_target(path: Path) -> str | None:
    """Return the owning target for a repository-relative path."""
    if path.parts[0] != "Source":
        return EXTERNAL_SOURCES.get(path.as_posix())
    if len(path.parts) < 3:
        return None
    return SPLIT_COMPONENTS.get(
        path.with_suffix("").as_posix(), MODULE_TARGETS.get(path.parts[1])
    )


# Check project-local edges explicitly, including PRIVATE links of static libs.
APPLICATION_TARGETS = {
    "exaflow_objects",
    "exaflow_diagnostics",
    "exaflow_observers",
    "exaflow_main",
    "exaflow_runtime",
    "exaflow_config_entry",
    "exaflow_parameters",
}
ALLOWED_LINKS = {
    "lbm3d_distributed_records": set(),
    "lbm3d_stl": {"lbm3d_distributed_records"},
    "lbm3d_input": set(),
    "lbm3d_caseio": set(),
    "lbm3d_caseio_writer": {"lbm3d_caseio"},
    "lbm3d_kernel": set(),
    "lbm3d_solver": {"lbm3d_kernel"},
    "lbm3d_fwh": {"lbm3d_solver", "lbm3d_caseio"},
    "lbm3d_hierarchy": {"lbm3d_solver", "lbm3d_kernel"},
    "lbm3d_ibm": {"lbm3d_kernel"},
    "exaflow_fwh_pack": {"lbm3d_caseio"},
    # The offline verifier keeps its independent MPI/HDF5 reader.
    "lbm3d_compare_state": set(),
    # The installed AMReX layout tool has no LBM3D library dependencies.
    "lbm3d_layout": set(),
    **{target: {"lbm3d_caseio"} for target in CASE_SOURCES.values()},
    "exaflow": {
        *APPLICATION_TARGETS,
        "lbm3d_fwh",
        "lbm3d_input",
        "lbm3d_caseio",
        "lbm3d_kernel",
        "lbm3d_solver",
        "lbm3d_hierarchy",
        "lbm3d_ibm",
    },
    "exaflow_preprocess": {
        "exaflow_preprocess_objects",
        "lbm3d_distributed_records",
        "lbm3d_stl",
        "lbm3d_input",
        "lbm3d_caseio",
        "lbm3d_caseio_writer",
        *CASE_SOURCES.values(),
    },
}

# Inspect literal declarations in both backend branches without running CMake.
# Keep quotes and bracket arguments intact so their contents cannot start a
# command. Project target names can also occur inside a generator expression.
CMAKE_TOKEN = re.compile(
    r'#?\[(?P<equals>=*)\[.*?\](?P=equals)\]|#[^\n]*|"(?:[^"\\]|\\.)*"|[()]|[^\s#"()]+',
    re.DOTALL,
)
LINK_NAME = re.compile(r"(?:^|[\s:;,])([\w.+-]+(?:::[\w.+-]+)*)(?=$|[\s>;,])")
PROJECT_PATH = re.compile(
    r"(?<![\w.-])(?:Source|Tests|Tools|Benchmarks|Postprocess)/[\w./+-]+"
)
TARGET_OBJECTS = re.compile(r"\$<TARGET_OBJECTS:([\w.+:-]+)>")


def cmake_target_commands(path: Path) -> Iterator[tuple[str, list[str]]]:
    depth = 0
    command = ""
    args = []
    for match in CMAKE_TOKEN.finditer(path.read_text(encoding="utf-8")):
        token = match.group()
        if token.startswith("#"):
            continue
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth == 0:
                if command in {
                    "add_library",
                    "add_executable",
                    "target_sources",
                    "target_link_libraries",
                }:
                    yield command, args
                args = []
        elif depth == 0:
            command = token.lower()
        else:
            args.append(token.strip('"'))


def check_target_links(root: Path) -> list[str]:
    paths = [root / "CMakeLists.txt", *sorted((root / "cmake").rglob("*.cmake"))]
    verifier = root / "Tools/verification/CMakeLists.txt"
    if verifier.is_file():
        paths.append(verifier)
    aliases = {}
    targets = set(ALLOWED_LINKS) | APPLICATION_TARGETS | {"exaflow_preprocess_objects"}
    links = []
    findings = []
    for path in paths:
        for command, args in cmake_target_commands(path):
            if not args:
                continue
            owner, *items = args
            # Group internal application objects, device archive and launchers.
            if owner in APPLICATION_TARGETS:
                owner = "exaflow"
            elif owner == "exaflow_preprocess_objects":
                owner = "exaflow_preprocess"
            if command == "target_link_libraries":
                if owner in ALLOWED_LINKS:
                    links.append((path, owner, items))
                continue
            if len(items) == 2 and items[0] == "ALIAS":
                aliases[owner] = items[1]
                continue
            if "IMPORTED" in items:
                continue
            if command != "target_sources":
                targets.add(owner)
            if owner in ALLOWED_LINKS:
                sources = " ".join(items)
                # An object library also introduces a dependency when its
                # objects are added without target_link_libraries().
                objects = TARGET_OBJECTS.findall(sources)
                if objects:
                    links.append((path, owner, objects))
                for name in PROJECT_PATH.findall(sources):
                    unit = Path(normpath(name))
                    if unit.suffix not in UNIT_SUFFIXES:
                        continue
                    if unit == Path("Source/Input/ConfigEntry.cpp") and owner in {
                        "exaflow",
                        "exaflow_preprocess",
                    }:
                        continue
                    if (
                        unit == Path("Source/Sampling/SurfaceSupport.cpp")
                        and owner == "exaflow_preprocess"
                    ):
                        continue
                    expected = source_target(unit)
                    if expected != owner:
                        findings.append(
                            f"{path.relative_to(root)}: {owner} compiles {name} "
                            f"(expected {expected or 'an explicitly registered source'})"
                        )

    for path, owner, items in links:
        for name in LINK_NAME.findall(" ".join(items)):
            target = aliases.get(name, name)
            if target.startswith("LBM3D::"):
                target = "lbm3d_" + target.removeprefix("LBM3D::")
            if target not in targets and not target.startswith("lbm3d_"):
                continue
            if target not in ALLOWED_LINKS[owner]:
                findings.append(
                    f"{path.relative_to(root)}: {owner} links forbidden target {target}"
                )
    return findings


def source_headers(root: Path) -> tuple[dict[str, Path], list[str]]:
    headers: dict[str, Path] = {}
    findings: list[str] = []
    for path in sorted((root / "Source").rglob("*")):
        if path.suffix not in HEADER_SUFFIXES or not path.is_file():
            continue
        prior = headers.get(path.name)
        if prior is not None:
            findings.append(
                f"Ambiguous internal header {path.name}: "
                f"{prior.relative_to(root)} and {path.relative_to(root)}"
            )
        else:
            headers[path.name] = path
    return headers, findings


def scan_source(path: Path, source: str) -> tuple[list[str], list[str]]:
    """Use one view of direct includes for imports, HDF5 and installed headers."""

    # Keep offsets so quoted include names and diagnostics use the original text.
    def mask(match):
        token = match[0]
        if token.startswith('"'):
            return '"' + " " * (len(token) - 2) + '"'
        return " " * len(token)

    code = NON_CODE.sub(mask, source)
    findings = []
    for call in MPI_CALL.finditer(code):
        # AMReX has no pre-initialization query for the loaded MPI library.
        if (
            path.as_posix() == "Source/Input/MpiRuntime.H"
            and call[1] == "MPI_Get_library_version"
        ):
            continue
        line = source.count("\n", 0, call.start()) + 1
        findings.append(f"{path}:{line} route {call[1]} via AMReX")
    for pattern, owner in DEVICE_IO:
        if path.as_posix() != owner:
            for call in pattern.finditer(code):
                line = source.count("\n", 0, call.start()) + 1
                findings.append(f"{path}:{line} isolate {call[1]} in {owner}")
    native_hdf5 = path.as_posix() in HDF5_BACKENDS
    if not native_hdf5:
        for token in HDF5_NATIVE.finditer(code):
            line = source.count("\n", 0, token.start()) + 1
            findings.append(f"{path}:{line} route HDF5 {token[1]} via CaseIO")
    if path.parts[1] in {"Sampling", "Output"}:
        for call in ADVANCE.finditer(code):
            line = source.count("\n", 0, call.start()) + 1
            findings.append(f"{path}:{line} observers cannot advance AA")
    includes = []
    for match in INCLUDE.finditer(code):
        name = source[match.start(1) : match.end(1)]
        includes.append(name)
        header = Path(name).name
        if header == "cgnslib.h" and path.as_posix() != "Source/Output/GridCgns.cpp":
            findings.append(f"{path} isolate {name} in GridCgns.cpp")
        if not native_hdf5 and (
            header in HDF5_PRIVATE_HEADERS or HDF5_HEADER.fullmatch(header)
        ):
            line = source.count("\n", 0, match.start(1)) + 1
            findings.append(f"{path}:{line} route HDF5 header {name} via CaseIO")
    return includes, findings


def check_imports(
    root: Path, headers: dict[str, Path]
) -> tuple[dict[Path, list[str]], list[str]]:
    header_imports = {}
    findings: list[str] = []
    for module in sorted((root / "Source").iterdir()):
        if not module.is_dir():
            continue
        if module.name not in ALLOWED_IMPORTS:
            findings.append(f"Unknown Source module: {module.relative_to(root)}")
            continue
        for path in sorted(module.rglob("*")):
            if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
                continue
            relative = path.relative_to(root)
            owner = source_target(relative)
            source = path.read_text(encoding="utf-8")
            includes, violations = scan_source(relative, source)
            findings.extend(violations)
            if path.suffix in HEADER_SUFFIXES:
                header_imports[path] = includes
            for include in includes:
                target = headers.get(Path(include).name)
                if target is None:
                    continue
                target_module = target.relative_to(root).parts[1]
                dependency = source_target(target.relative_to(root))
                if (
                    module.name == "Application"
                    and target_module == "Sampling"
                    and target.name in {"PointGather.H", "SamplePointPlan.H"}
                ):
                    findings.append(
                        f"{path.relative_to(root)} includes {include} "
                        "instead of the PointLayout.H sampling contract"
                    )
                    continue
                edge = relative.as_posix(), target.relative_to(root).as_posix()
                if (
                    target_module != module.name
                    and target_module not in ALLOWED_IMPORTS[module.name]
                    and edge not in PUBLIC_IMPORTS
                ):
                    findings.append(
                        f"{path.relative_to(root)} includes {include} "
                        f"from forbidden module {target_module}"
                    )
                elif (
                    owner
                    and dependency
                    and dependency != owner
                    and edge != SUPPORT_IMPORT
                    and dependency not in ALLOWED_LINKS[owner]
                    and not (
                        owner == "lbm3d_fwh"
                        and target.relative_to(root).as_posix() in FWH_HEADERS
                    )
                ):
                    findings.append(
                        f"{path.relative_to(root)} ({owner}) includes {include} "
                        f"from forbidden target {dependency}"
                    )
    return header_imports, findings


def installed_header_sets(root: Path) -> tuple[list[set[Path]], list[str]]:
    cmake = "\n".join(
        line.split("#", 1)[0]
        for line in (root / "CMakeLists.txt").read_text(encoding="utf-8").splitlines()
    )
    caseio_match = re.search(r"set\s*\(\s*lbm3d_caseio_headers\s+([^()]*)\)", cmake)
    if caseio_match is None:
        return [], ["CMakeLists.txt has no lbm3d_caseio_headers list"]
    caseio_headers = {
        root / name for name in SOURCE_HEADER.findall(caseio_match.group(1))
    }
    if not caseio_headers:
        return [], ["CMakeLists.txt has an empty lbm3d_caseio_headers list"]
    # The CPU branch appends writer headers and returns before the CUDA install.
    # Keep each install(FILES ...) match within one command.
    remainder = cmake[caseio_match.end() :]
    cpu_branch = re.search(
        r"if\s*\(\s*LBM_PREPROCESS_ONLY\s*\)(.*?)return\s*\(\s*\)",
        remainder,
        flags=re.DOTALL,
    )
    if cpu_branch is None:
        return [], ["Cannot identify CPU-only installation branch in CMakeLists.txt"]
    cpu = cpu_branch.group(1)
    cuda = remainder[cpu_branch.end() :]
    files = re.compile(
        r"install\s*\(\s*FILES\s+([^()]*?)\s+DESTINATION\s+"
        r"\$\{CMAKE_INSTALL_INCLUDEDIR\}/lbm3d\s*\)"
    )
    append = re.compile(r"list\s*\(\s*APPEND\s+lbm3d_caseio_headers\s+([^()]*)\)")
    installed_sets = []
    findings = []
    for backend, branch in (("CPU", cpu), ("CUDA", cuda)):
        installs = list(files.finditer(branch))
        if len(installs) != 1:
            return [], [
                f"Expected one {backend} public-header install in CMakeLists.txt"
            ]
        body = installs[0].group(1)
        expected = caseio_headers.copy()
        for extra in append.findall(branch, 0, installs[0].start()):
            expected.update(root / name for name in SOURCE_HEADER.findall(extra))
        installed = {root / name for name in SOURCE_HEADER.findall(body)}
        if "${lbm3d_caseio_headers}" in body:
            installed.update(expected)
        if not expected.issubset(installed):
            findings.append(f"{backend} install omits lbm3d_caseio_headers")
        installed_sets.append(installed)
    return installed_sets, findings


def check_installed_headers(
    root: Path, headers: dict[str, Path], header_imports: dict[Path, list[str]]
) -> list[str]:
    installed_sets, findings = installed_header_sets(root)
    for backend, installed in zip(("CPU", "CUDA"), installed_sets):
        for path in sorted(installed):
            if path.name in HDF5_PRIVATE_HEADERS:
                findings.append(
                    f"{backend} install exposes private HDF5 header {path.name}"
                )
            if not path.is_file():
                findings.append(
                    f"{backend} install lists missing header {path.relative_to(root)}"
                )
                continue
            if path not in header_imports:
                findings.append(
                    f"{backend} install lists unscanned header {path.relative_to(root)}"
                )
                continue
            for include in header_imports[path]:
                target = headers.get(Path(include).name)
                if target is not None and target not in installed:
                    findings.append(
                        f"{backend} installed {path.relative_to(root)} includes "
                        f"uninstalled {target.relative_to(root)}"
                    )
    return findings


def check_repository(root: Path) -> list[str]:
    headers, findings = source_headers(root)
    header_imports, violations = check_imports(root, headers)
    findings.extend(violations)
    # check_imports covers the Source modules. Keep the standalone verifier
    # outside these production checks.
    extra = [*(root / "Source").iterdir(), *(root / "Postprocess").rglob("*")]
    for path in sorted(extra):
        if path.suffix in SOURCE_SUFFIXES and path.is_file():
            _, violations = scan_source(
                path.relative_to(root), path.read_text(encoding="utf-8")
            )
            findings.extend(violations)
    findings.extend(check_target_links(root))
    findings.extend(check_installed_headers(root, headers, header_imports))
    return findings


def main() -> int:
    findings = check_repository(ROOT)
    if findings:
        for finding in findings:
            print(f"module boundary: {finding}")
        return 1
    print(
        "Source ownership, imports, production links and installed header closure: passed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
