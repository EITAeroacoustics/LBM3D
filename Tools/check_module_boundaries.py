"""Check Source imports, production target links and installed header closure."""

from __future__ import annotations

from collections.abc import Iterator
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {".H", ".hpp", ".cpp", ".cc", ".cu", ".cuh"}
HEADER_SUFFIXES = {".H", ".hpp", ".cuh"}
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
SOURCE_HEADER = re.compile(r"Source/[A-Za-z0-9_./-]+\.(?:H|hpp|cuh)\b")
ALLOWED_IMPORTS = {
    "Model": set(),
    "Input": set(),
    "Case": {"Model"},
    "CaseIO": {"Case", "Model"},
    "Preprocess": {"Input", "CaseIO", "Case", "Model"},
    "LBM3D": {"Model"},
    "Refinement": {"LBM3D"},
    "Solver": {"LBM3D", "Refinement"},
    "IBM": {"LBM3D", "Case", "Model"},
    "Application": {
        "Input",
        "Solver",
        "LBM3D",
        "IBM",
        "CaseIO",
        "Case",
    },
}

# The two drivers share a Source directory but belong to separate libraries.
# Check project-local edges explicitly, including PRIVATE links of static libs.
ALLOWED_LINKS = {
    "lbm3d_input": set(),
    "lbm3d_caseio": set(),
    "lbm3d_caseio_writer": {"lbm3d_caseio"},
    "lbm3d_solver": set(),
    "lbm3d_hierarchy": {"lbm3d_solver"},
    "lbm3d_ibm": {"lbm3d_solver"},
    "lbm3d": {
        "lbm3d_input",
        "lbm3d_caseio",
        "lbm3d_solver",
        "lbm3d_hierarchy",
        "lbm3d_ibm",
    },
    "lbm3d_preprocess": {
        "lbm3d_input",
        "lbm3d_caseio",
        "lbm3d_caseio_writer",
        "lbm3d_tgv3d_case",
        "lbm3d_square_duct_case",
        "lbm3d_sphere3d_case",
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
    aliases = {}
    targets = set(ALLOWED_LINKS)
    links = []
    for path in paths:
        for command, args in cmake_target_commands(path):
            if not args:
                continue
            owner, *items = args
            if command == "target_link_libraries":
                if owner in ALLOWED_LINKS:
                    links.append((path, owner, items))
            elif len(items) == 2 and items[0] == "ALIAS":
                aliases[owner] = items[1]
            elif "IMPORTED" not in items:
                targets.add(owner)

    findings = []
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


def included_headers(path: Path) -> list[str]:
    return INCLUDE.findall(path.read_text(encoding="utf-8"))


def check_imports(root: Path, headers: dict[str, Path]) -> list[str]:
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
            for include in included_headers(path):
                target = headers.get(Path(include).name)
                if target is None:
                    continue
                target_module = target.relative_to(root).parts[1]
                if (
                    target_module != module.name
                    and target_module not in ALLOWED_IMPORTS[module.name]
                ):
                    findings.append(
                        f"{path.relative_to(root)} includes {include} "
                        f"from forbidden module {target_module}"
                    )
    return findings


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


def check_installed_headers(root: Path, headers: dict[str, Path]) -> list[str]:
    installed_sets, findings = installed_header_sets(root)
    for backend, installed in zip(("CPU", "CUDA"), installed_sets):
        for path in sorted(installed):
            if not path.is_file():
                findings.append(
                    f"{backend} install lists missing header {path.relative_to(root)}"
                )
                continue
            for include in included_headers(path):
                target = headers.get(Path(include).name)
                if target is not None and target not in installed:
                    findings.append(
                        f"{backend} installed {path.relative_to(root)} includes "
                        f"uninstalled {target.relative_to(root)}"
                    )
    return findings


def check_repository(root: Path) -> list[str]:
    headers, findings = source_headers(root)
    findings.extend(check_imports(root, headers))
    findings.extend(check_target_links(root))
    findings.extend(check_installed_headers(root, headers))
    return findings


def main() -> int:
    findings = check_repository(ROOT)
    if findings:
        for finding in findings:
            print(f"module boundary: {finding}")
        return 1
    print(
        "Source module imports, production links and installed header closure: passed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
