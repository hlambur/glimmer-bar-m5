"""Run one benchmark while sampling system memory pressure and swap on macOS."""

import argparse, datetime, json, re, subprocess, sys
from pathlib import Path


def snapshot():
    info = subprocess.check_output(
        ["/usr/sbin/sysctl", "kern.memorystatus_vm_pressure_level", "vm.swapusage"], text=True
    )
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", vm)[1])
    stats = {k.strip(): int(v) * page for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", vm, re.M)}
    ac = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True).splitlines()[0]
    return dict(
        at=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        pressure=int(info.splitlines()[0].split(":")[-1]),
        swap_mib=float(re.search(r"used\s*=\s*([\d.]+)M", info)[1]),
        swap_out=stats["Swapouts"],
        wired=stats["Pages wired down"],
        compressed=stats["Pages occupied by compressor"],
        ac="AC Power" in ac,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    with a.out.open("x") as f:

        def emit():
            print(json.dumps(snapshot()), file=f, flush=True)

        emit()
        with subprocess.Popen([sys.executable, "-u", *a.command]) as proc:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    emit()
            emit()
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
