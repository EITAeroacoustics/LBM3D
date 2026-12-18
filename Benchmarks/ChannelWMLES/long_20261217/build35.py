"""Build an isolated, single-source zero-step H35 seed exporter."""

from pathlib import Path
import subprocess

here = Path.cwd()
base = here.parent / "w21c"
src = base / "src/Source/Application/Checkpoint.cpp"
text = src.read_text()
old = "auto header = Header(m_plan.m_metadata, step, levels.size(),"
new = """// Export an initial condition only. Never advance with a changed identity.
    auto seed = m_plan.m_metadata;
    auto const pos = seed.find(" layer=4 static=0");
    AMREX_ALWAYS_ASSERT(step == 1225000 && m_plan.m_step == step &&
                        m_plan.m_restart == "source_1225000" &&
                        m_plan.m_prefix == "state" && levels.size() == 1 &&
                        (m_plan.m_identities.at(0) == 9576387677156090997ULL ||
                         m_plan.m_identities.at(0) == 3999257916010800409ULL) &&
                        pos != std::string::npos);
    seed.insert(pos + 8, " reflection=shifted_centered_v1");
    auto header = Header(seed, step, levels.size(),"""
if text.count(old) != 1:
    raise ValueError(src)
(here / "Checkpoint.cpp").write_text(text.replace(old, new))
obj = "CMakeFiles/exaflow_objects.dir/Source/Application/Checkpoint.cpp.o"
commands = subprocess.check_output(
    ["ninja", "-t", "commands", "exaflow"], cwd=base / "build", text=True
)
for line in commands.splitlines():
    if obj in line:
        line = (
            line.replace(str(src), str(here / "Checkpoint.cpp"))
            .replace(obj, str(here / "seed.o"))
            .replace(
                "CMakeFiles/exaflow.dir/cmake_device_link.o", str(here / "seedlink.o")
            )
            .replace(" -o exaflow ", " -o " + str(here / "exporter") + " ")
        )
        if " -o exaflow" in line:
            raise ValueError(line)
        subprocess.run(line, cwd=base / "build", shell=True, check=True)
