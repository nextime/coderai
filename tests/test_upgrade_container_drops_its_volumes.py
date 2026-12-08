"""The hourly upgrade check leaked three podman volumes a run.

The image declares VOLUME /config /models /cache, so the throwaway upgrade
container got three anonymous volumes, and `rm -f` without -v left them. On
podman each volume holds a lock: prod ru002848 fell to 77 free locks
(2026-12-08), and at zero no container on the host can start.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN_OCI = (ROOT / "packaging/linux/run_oci.sh").read_text()


def test_every_removal_of_the_upgrade_container_drops_its_volumes():
    removals = re.findall(r'"\$ENGINE" rm ([^"]*)"\$UP_NAME"', RUN_OCI)
    assert removals, "no removal of the upgrade container found"
    for flags in removals:
        assert "-v" in flags.split(), f"rm {flags}\"$UP_NAME\" keeps the anonymous volumes"


def test_engine_cgroup_option_puts_the_container_under_the_delegated_group():
    import re
    from pathlib import Path
    text = Path(__file__).resolve().parents[1].joinpath("packaging/linux/run_oci.sh").read_text()
    assert "--engine-cgroup)" in text
    block = text[text.index('if [[ -n "$ENGINE_CGROUP" ]]; then'):]
    assert "--cgroupns=host" in block and "--cgroup-parent=" in block
    assert re.search(r'CODERAI_ENGINE_CGROUP=/run/coderai/cgroup/engines', block)
