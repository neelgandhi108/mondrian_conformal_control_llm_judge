"""Automated Vast.ai GPU provisioning, vLLM health checking, and guaranteed teardown."""

from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

VAST_API_BASE = "https://console.vast.ai/api/v0"
STATE_FILE = Path(".vast_active_instance.json")


@dataclass
class VastOffer:
    """Filtered candidate GPU offer from Vast.ai marketplace."""

    offer_id: int
    gpu_name: str
    gpu_ram_mb: float
    compute_cap: int
    dph_total: float
    inet_down_mbps: float
    reliability: float
    cuda_max_good: float
    disk_space_gb: float
    direct_port_count: int


@dataclass
class ActiveVastInstance:
    """Running Vast.ai vLLM instance connection metadata."""

    instance_id: int
    offer: VastOffer
    model_id: str
    base_url: str
    api_key: str
    started_at: float


def filter_and_rank_offers(
    raw_offers: list[dict[str, Any]],
    *,
    min_gpu_ram_mb: int = 22000,
    min_compute_cap: int = 800,
    min_reliability: float = 0.98,
    min_inet_down_mbps: float = 300.0,
    min_disk_gb: float = 50.0,
    max_dph_usd: float = 0.45,
) -> list[VastOffer]:
    """Filter raw Vast.ai offers strictly for Ampere+/Ada/Hopper 24GB+ verified GPUs."""
    valid: list[VastOffer] = []
    for o in raw_offers:
        ver_flag = o.get("verified")
        ver_str = str(o.get("verification", "")).lower()
        is_verified = (ver_flag is True) or (ver_str == "verified")
        if (ver_flag is False) or (ver_str and ver_str != "verified") or (not is_verified):
            continue
        if not o.get("rentable", True):
            continue
        if int(o.get("num_gpus", 0)) != 1:
            continue
        gpu_ram = float(o.get("gpu_ram", 0))
        compute_cap = int(o.get("compute_cap", 0) or 0)
        dph = float(o.get("dph_total", 999.0))
        inet_down = float(o.get("inet_down", 0.0))
        rel = float(o.get("reliability2", o.get("reliability", 0.0)))
        disk = float(o.get("disk_space", 0.0))
        direct_ports = int(o.get("direct_port_count", 0) or 0)
        cuda = float(o.get("cuda_max_good", 0.0) or 0.0)

        if (
            gpu_ram < min_gpu_ram_mb
            or compute_cap < min_compute_cap
            or dph > max_dph_usd
            or inet_down < min_inet_down_mbps
            or rel < min_reliability
            or disk < min_disk_gb
            or direct_ports < 1
            or cuda < 12.0
        ):
            continue

        valid.append(
            VastOffer(
                offer_id=int(o["id"]),
                gpu_name=str(o.get("gpu_name", "UNKNOWN")),
                gpu_ram_mb=gpu_ram,
                compute_cap=compute_cap,
                dph_total=dph,
                inet_down_mbps=inet_down,
                reliability=rel,
                cuda_max_good=cuda,
                disk_space_gb=disk,
                direct_port_count=direct_ports,
            )
        )

    # Rank balancing low cost and high download bandwidth (faster image + model pull saves billed minutes!)
    valid.sort(key=lambda x: (round(x.dph_total / 0.06), -x.inet_down_mbps, x.dph_total))
    return valid


class VastManager:
    """Manages Vast.ai vLLM instance lifecycle with strict cost & orphan protection."""

    def __init__(self, api_key: str | None = None, state_file: Path = STATE_FILE) -> None:
        self.api_key = api_key or os.environ.get("VAST_API_KEY", "")
        if not self.api_key:
            raise ValueError("VAST_API_KEY is not set.")
        self.state_file = state_file
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def search_offers(self, vast_cfg: dict[str, Any], limit: int = 100) -> list[VastOffer]:
        """Query Vast.ai marketplace and return strictly filtered candidate offers."""
        q = {
            "verified": {"eq": True},
            "rentable": {"eq": True},
            "num_gpus": {"eq": 1},
            "gpu_ram": {"gte": int(vast_cfg.get("min_gpu_ram_mb", 22000))},
            "disk_space": {"gte": int(vast_cfg.get("min_disk_gb", 50))},
            "direct_port_count": {"gte": 1},
            "inet_down": {"gte": int(vast_cfg.get("min_inet_down_mbps", 300))},
            "order": [["dph_total", "asc"]],
            "limit": limit,
        }
        url = f"{VAST_API_BASE}/bundles/?q={quote(json.dumps(q))}"
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, headers=self.headers)
            resp.raise_for_status()
            raw = resp.json().get("offers", [])

        return filter_and_rank_offers(
            raw,
            min_gpu_ram_mb=int(vast_cfg.get("min_gpu_ram_mb", 22000)),
            min_compute_cap=int(vast_cfg.get("min_compute_cap", 800)),
            min_reliability=float(vast_cfg.get("min_reliability", 0.98)),
            min_inet_down_mbps=float(vast_cfg.get("min_inet_down_mbps", 300)),
            min_disk_gb=float(vast_cfg.get("min_disk_gb", 50)),
            max_dph_usd=float(vast_cfg.get("max_dph_usd", 0.45)),
        )

    def get_active_instances(self) -> list[dict[str, Any]]:
        """List all instances currently on the Vast.ai account."""
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(f"{VAST_API_BASE}/instances/", headers=self.headers)
            resp.raise_for_status()
            return resp.json().get("instances", [])

    def get_instance(self, instance_id: int) -> dict[str, Any] | None:
        """Fetch live status dict for a single instance via the single-instance endpoint."""
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(f"{VAST_API_BASE}/instances/{instance_id}/", headers=self.headers)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            inst = data.get("instances", data)
            if isinstance(inst, list):
                for row in inst:
                    if int(row.get("id", -1)) == int(instance_id):
                        return row
                return None
            return inst if isinstance(inst, dict) and inst.get("id") else None

    def destroy_instance(self, instance_id: int) -> bool:
        """Permanently destroy a Vast.ai instance and clean local state marker."""
        with httpx.Client(timeout=20.0) as client:
            resp = client.delete(f"{VAST_API_BASE}/instances/{instance_id}/", headers=self.headers)
            ok = resp.status_code in (200, 202, 204, 404)
        if self.state_file.exists():
            try:
                st = json.loads(self.state_file.read_text())
                if int(st.get("instance_id", -1)) == int(instance_id):
                    self.state_file.unlink(missing_ok=True)
            except Exception:
                pass
        return ok

    def create_vllm_instance(
        self,
        offer: VastOffer,
        *,
        model_id: str,
        vast_cfg: dict[str, Any],
        docker_image: str | None = None,
    ) -> dict[str, Any]:
        """Accept a Vast.ai offer and immediately persist instance_id + api_key to STATE_FILE."""
        port = int(vast_cfg.get("vllm_port", 8000))
        disk_gb = int(vast_cfg.get("min_disk_gb", 50))
        max_model_len = int(vast_cfg.get("max_model_len", 4096))
        gpu_mem = float(vast_cfg.get("gpu_memory_utilization", 0.90))
        image = docker_image or str(vast_cfg.get("docker_image", "vllm/vllm-openai:v0.10.0"))
        vllm_token = secrets.token_urlsafe(24)

        args = [
            "--model",
            model_id,
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            str(gpu_mem),
            "--api-key",
            vllm_token,
            "--disable-log-requests",
        ]

        payload: dict[str, Any] = {
            "client_id": "me",
            "image": image,
            "disk": disk_gb,
            "runtype": "args",
            "args": args,
            "env": {
                f"-p {port}:{port}": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "HF_HUB_ENABLE_HF_TRANSFER": "0",
            },
            "label": f"mjudge-{model_id.split('/')[-1][:18]}",
            "cancel_unavail": True,
        }

        with httpx.Client(timeout=30.0) as client:
            resp = client.put(
                f"{VAST_API_BASE}/asks/{offer.offer_id}/",
                headers=self.headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        instance_id = int(data.get("new_contract") or data.get("id") or 0)
        if not instance_id:
            raise RuntimeError(f"Vast.ai failed to return instance id: {data}")

        started_at = time.time()
        state = {
            "instance_id": instance_id,
            "offer_id": offer.offer_id,
            "gpu_name": offer.gpu_name,
            "dph_total": offer.dph_total,
            "model_id": model_id,
            "port": port,
            "api_key": vllm_token,
            "base_url": None,
            "started_at": started_at,
        }
        self.state_file.write_text(json.dumps(state, indent=2))
        return state

    def wait_until_ready(
        self,
        state: dict[str, Any],
        *,
        timeout_s: int = 480,
        poll_interval_s: int = 25,
    ) -> dict[str, Any]:
        """Poll Vast.ai gently (with 429 backoff) until vLLM /v1/models responds 200."""
        instance_id = int(state["instance_id"])
        port = int(state.get("port", 8000))
        vllm_token = str(state["api_key"])
        started_at = float(state["started_at"])
        deadline = time.time() + timeout_s
        last_status = ""
        cached_url: str | None = state.get("base_url")

        while time.time() < deadline:
            # Once public_ip:host_port is known, hit vLLM directly without hammering Vast.ai API!
            if cached_url:
                try:
                    with httpx.Client(timeout=8.0) as hc:
                        r = hc.get(
                            f"{cached_url}/models",
                            headers={"Authorization": f"Bearer {vllm_token}"},
                        )
                        if r.status_code == 200 and r.json().get("data"):
                            models_list = [m.get("id") for m in r.json().get("data", [])]
                            state["base_url"] = cached_url
                            self.state_file.write_text(json.dumps(state, indent=2))
                            print(
                                f"[vast:{instance_id}] vLLM READY at {cached_url} "
                                f"models={models_list} in {time.time()-started_at:.0f}s",
                                flush=True,
                            )
                            return state
                except Exception:
                    pass

            # Query Vast.ai instance metadata gently
            try:
                inst = self.get_instance(instance_id)
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    print(f"[vast:{instance_id}] Vast API 429 rate-limit; backing off 30s...", flush=True)
                    time.sleep(30)
                    continue
                raise
            except httpx.HTTPError as e:
                print(f"[vast:{instance_id}] Transient HTTP error ({e}); retrying in 20s...", flush=True)
                time.sleep(20)
                continue

            if inst is None:
                raise RuntimeError(f"Vast.ai instance {instance_id} no longer exists.")

            actual_status = str(inst.get("actual_status", ""))
            status_msg = str(inst.get("status_msg") or "").replace("\n", " | ")[:100]
            if actual_status != last_status or status_msg:
                last_status = actual_status
                print(
                    f"[vast:{instance_id}] status={actual_status} "
                    f"elapsed={time.time()-started_at:.0f}s msg={status_msg}",
                    flush=True,
                )

            if actual_status in ("exited", "error", "offline") and (time.time() - started_at) > 60:
                raise RuntimeError(f"Vast.ai instance {instance_id} failed ({actual_status}): {status_msg}")

            public_ip = inst.get("public_ipaddr")
            ports = inst.get("ports") or {}
            port_key = f"{port}/tcp"
            if actual_status == "running" and public_ip and port_key in ports and ports[port_key]:
                host_port = ports[port_key][0].get("HostPort")
                if host_port:
                    cached_url = f"http://{public_ip}:{host_port}/v1"
                    # Immediate probe right after port appears
                    try:
                        with httpx.Client(timeout=8.0) as hc:
                            r = hc.get(
                                f"{cached_url}/models",
                                headers={"Authorization": f"Bearer {vllm_token}"},
                            )
                            if r.status_code == 200 and r.json().get("data"):
                                models_list = [m.get("id") for m in r.json().get("data", [])]
                                state["base_url"] = cached_url
                                self.state_file.write_text(json.dumps(state, indent=2))
                                print(
                                    f"[vast:{instance_id}] vLLM READY at {cached_url} "
                                    f"models={models_list} in {time.time()-started_at:.0f}s",
                                    flush=True,
                                )
                                return state
                    except Exception:
                        pass

            time.sleep(poll_interval_s)

        raise TimeoutError(f"Vast.ai instance {instance_id} not ready within {timeout_s}s (still booting).")

    def launch_vllm(
        self,
        offer: VastOffer,
        *,
        model_id: str,
        vast_cfg: dict[str, Any],
        docker_image: str | None = None,
        startup_timeout_s: int = 480,
    ) -> ActiveVastInstance:
        """Create and wait for a Vast.ai vLLM instance, destroying on fatal startup errors."""
        state = self.create_vllm_instance(
            offer, model_id=model_id, vast_cfg=vast_cfg, docker_image=docker_image
        )
        try:
            ready = self.wait_until_ready(state, timeout_s=startup_timeout_s)
            return ActiveVastInstance(
                instance_id=int(ready["instance_id"]),
                offer=offer,
                model_id=model_id,
                base_url=str(ready["base_url"]),
                api_key=str(ready["api_key"]),
                started_at=float(ready["started_at"]),
            )
        except Exception:
            self.destroy_instance(int(state["instance_id"]))
            raise

    def estimated_spend_usd(self, active: ActiveVastInstance) -> float:
        """Compute conservative billed spend so far for an active instance."""
        elapsed_hr = max(0.0, (time.time() - active.started_at) / 3600.0)
        return elapsed_hr * active.offer.dph_total
