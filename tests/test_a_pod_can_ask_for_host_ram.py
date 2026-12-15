"""A runpod model can ask for a host with enough system RAM and vCPUs.

One card type is sold on machines with very different RAM: an A40 pod came
with ~46 GB, too little for a model that keeps experts and tables in host
memory, and the engine was killed while loading. ``min_ram_gb`` /
``min_vcpus`` (whole pod) reach RunPod as GraphQL ``minMemoryInGb`` /
``minVcpuCount`` and REST v1 ``minRAMPerGPU`` / ``minVCPUPerGPU`` (per GPU).
"""
import pathlib

from codai.api import runpod_worker as rw

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _client():
    from codai.api.runpod_client import RunpodClient
    c = RunpodClient.__new__(RunpodClient)
    sent = {}
    c._gql = lambda q, v, timeout=0: sent.setdefault("gql", v["input"]) and {
        "podFindAndDeployOnDemand": {"id": "p1"}}
    c._rest = lambda method, path, body=None, timeout=0: sent.setdefault("rest", body) and {"id": "p2"}
    return c, sent


def test_the_runpod_block_parses_host_floors():
    m = rw.parse_model_runpod({"min_ram_gb": "120", "min_vcpus": 16})
    assert (m.min_ram_gb, m.min_vcpus) == (120, 16)
    m = rw.parse_model_runpod({})
    assert (m.min_ram_gb, m.min_vcpus) == (0, 0)
    assert rw.parse_model_runpod({"min_ram_gb": -5}).min_ram_gb == 0


def test_graphql_create_sends_the_pod_total():
    c, sent = _client()
    c.create_pod(name="n", image="i", gpu_type_id="NVIDIA A40", port=8000,
                 gpu_count=2, min_ram_gb=120, min_vcpus=16)
    assert sent["gql"]["minMemoryInGb"] == 120
    assert sent["gql"]["minVcpuCount"] == 16


def test_rest_create_sends_per_gpu_rounded_up():
    c, sent = _client()
    c.create_pod(name="n", image="i", gpu_type_id="NVIDIA A40", port=8000,
                 start_cmd=["x"], gpu_count=2, min_ram_gb=121, min_vcpus=9)
    assert sent["rest"]["minRAMPerGPU"] == 61
    assert sent["rest"]["minVCPUPerGPU"] == 5


def test_no_floor_sends_nothing():
    c, sent = _client()
    c.create_pod(name="n", image="i", gpu_type_id="NVIDIA A40", port=8000)
    assert "minMemoryInGb" not in sent["gql"] and "minVcpuCount" not in sent["gql"]
    c, sent = _client()
    c.create_pod(name="n", image="i", gpu_type_id="NVIDIA A40", port=8000, start_cmd=["x"])
    assert "minRAMPerGPU" not in sent["rest"] and "minVCPUPerGPU" not in sent["rest"]


def test_a_card_rule_can_set_its_own_floor():
    # llamAmpere on a 48 GB card needs a big host; Strata on the same pool may not.
    assert "min_ram_gb" in rw.ENGINE_RULE_RUNPOD_KEYS
    assert "min_vcpus" in rw.ENGINE_RULE_RUNPOD_KEYS


def test_the_rental_passes_the_rules_floor():
    src = (ROOT / "codai/api/runpod_worker.py").read_text()
    i = src.index("pod_id = client.create_pod(")
    call = src[i:i + 2500]
    assert 'min_ram_gb=int(getattr(kit["mcfg"], "min_ram_gb"' in call
    assert 'min_vcpus=int(getattr(kit["mcfg"], "min_vcpus"' in call


def test_the_model_page_edits_and_saves_them():
    html = (ROOT / "codai/admin/templates/models.html").read_text()
    for needle in ('id="cfg-rp-min-ram"', 'id="cfg-rp-min-vcpus"',
                   "min_ram_gb:         intOrU('cfg-rp-min-ram')",
                   "min_vcpus:          intOrU('cfg-rp-min-vcpus')",
                   "set('cfg-rp-min-ram'", "set('cfg-rp-min-vcpus'"):
        assert needle in html, needle
    routes = (ROOT / "codai/admin/routes.py").read_text()
    i = routes.index('for k in ("container_disk_gb", "min_ram_gb", "min_vcpus",')
    assert "rpo[k] = int(v)" in routes[i:i + 1200]
