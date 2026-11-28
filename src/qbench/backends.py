"""Provider adapters behind one interface (SPEC.md §5).

Adapters: IBM (Qiskit Runtime SamplerV2), IQM (Resonance via iqm-client), and
local mocks (IBM fake backends via SamplerV2 local mode, IQM fake Garnet).
Open Quantum was dropped (PROGRESS.md, 2026-10-31) and has no adapter.

Only `submit` on a real adapter spends QPU time; it refuses unless called with
``confirm=True``. Everything else (backend lookup, transpilation, calibration
fetch) is free.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml
from qiskit import QuantumCircuit
from qiskit.providers import BackendV2

from qbench.transpile import transpile_circuit

REPO_ROOT = Path(__file__).resolve().parents[2]


class SpendRefused(RuntimeError):
    """Raised when a real-hardware submission is attempted without confirmation."""


def jsonable(obj: Any) -> Any:
    """Recursively convert datetimes, UUIDs, enums, tuples and numpy scalars to JSON types."""
    if isinstance(obj, dict):
        return {str(k) if not isinstance(k, tuple) else "__".join(map(str, k)): jsonable(v)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, UUID):
        return str(obj)
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        return obj.item()
    return obj


def _load_env() -> None:
    """Load .env from the repo root (explicit path; auto-discovery is unreliable)."""
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")


def load_devices(path: str | Path = REPO_ROOT / "config" / "devices.yaml") -> dict:
    """Load config/devices.yaml."""
    with open(path) as f:
        return yaml.safe_load(f)


class BackendAdapter(ABC):
    """Common interface for every device used in the study."""

    provider: str
    is_mock: bool

    def __init__(self, device_id: str, backend_name: str, transpile_seed: int,
                 optimization_level: int = 1) -> None:
        self.device_id = device_id
        self.backend_name = backend_name
        self.transpile_seed = transpile_seed
        self.optimization_level = optimization_level
        self._backend: BackendV2 | None = None

    def get_backend(self) -> BackendV2:
        """Return the (cached) Qiskit backend object."""
        if self._backend is None:
            self._backend = self._load_backend()
        return self._backend

    @abstractmethod
    def _load_backend(self) -> BackendV2: ...

    def transpile(self, circuit: QuantumCircuit,
                  layout: Sequence[int] | None = None) -> QuantumCircuit:
        """Transpile with the study's fixed settings."""
        return transpile_circuit(circuit, self.get_backend(), self.transpile_seed,
                                 self.optimization_level, layout)

    @abstractmethod
    def submit(self, circuits: Sequence[QuantumCircuit], shots: int, *,
               confirm: bool = False) -> Any:
        """Submit transpiled circuits as one job and return the job handle."""

    @abstractmethod
    def fetch(self, job: Any) -> list[dict[str, int]]:
        """Block until done; return counts per circuit, in submission order."""

    @abstractmethod
    def get_calibration(self) -> dict:
        """JSON-serialisable calibration snapshot, captured now."""

    @abstractmethod
    def qpu_seconds(self, job: Any) -> float | None:
        """QPU seconds charged for a finished job (None for mocks)."""

    @abstractmethod
    def job_timing(self, job: Any) -> dict:
        """Provider-side timestamps for a finished job (UTC ISO strings or None)."""

    def wait(self, job: Any) -> Any:
        """Block until the job is final; return a job handle that is safe to read."""
        return job

    def job_id(self, job: Any) -> str:
        """Provider job ID."""
        return str(job.job_id())

    def retrieve(self, job_id: str) -> Any:
        """Job handle for an already submitted job (to resume after a crash)."""
        raise NotImplementedError(f"{type(self).__name__} cannot retrieve jobs")


# --------------------------------------------------------------------- IBM

def _ibm_calibration(backend: BackendV2) -> dict:
    """BackendProperties as a dict: enough to rebuild an offline noise model."""
    props = backend.properties(refresh=True) if not _is_fake(backend) else backend.properties()
    return {
        "format": "ibm_backend_properties",
        "backend_name": backend.name,
        "last_update_date": jsonable(props.last_update_date),
        "properties": jsonable(props.to_dict()),
    }


def _is_fake(backend: BackendV2) -> bool:
    return type(backend).__module__.startswith("qiskit_ibm_runtime.fake_provider")


def _sampler_counts(job: Any) -> list[dict[str, int]]:
    result = job.result()
    return [dict(result[i].join_data().get_counts()) for i in range(len(result))]


class IBMAdapter(BackendAdapter):
    """Real IBM Quantum backend via Qiskit Runtime SamplerV2 (job mode)."""

    provider = "ibm"
    is_mock = False

    def __init__(self, device_id: str, backend_name: str, transpile_seed: int,
                 optimization_level: int = 1, provider_cfg: dict | None = None) -> None:
        super().__init__(device_id, backend_name, transpile_seed, optimization_level)
        self.cfg = provider_cfg or {}
        self._service = None

    def service(self):
        """Authenticated QiskitRuntimeService (token and instance from the environment)."""
        if self._service is None:
            from qiskit_ibm_runtime import QiskitRuntimeService

            _load_env()
            self._service = QiskitRuntimeService(
                channel=self.cfg.get("channel", "ibm_quantum_platform"),
                token=os.environ[self.cfg.get("token_env", "IBM_QUANTUM_TOKEN")],
                instance=os.environ[self.cfg.get("instance_env", "IBM_QUANTUM_INSTANCE")],
            )
        return self._service

    def _load_backend(self) -> BackendV2:
        return self.service().backend(self.backend_name)

    def submit(self, circuits, shots, *, confirm=False):
        if not confirm:
            raise SpendRefused(f"refusing to submit to {self.backend_name} without confirm=True")
        from qiskit_ibm_runtime import SamplerV2

        return SamplerV2(mode=self.get_backend()).run(list(circuits), shots=shots)

    def wait(self, job, poll_s: float = 60):
        # Queue waits can last hours, longer than the login session; on a 401
        # (seen 2026-11-01) reconnect and re-retrieve the job by ID.
        import time

        from qiskit_ibm_runtime.exceptions import IBMNotAuthorizedError

        while True:
            try:
                if job.in_final_state():
                    return job
            except IBMNotAuthorizedError:
                self._service = None
                self._backend = None
                job = self.retrieve(job.job_id())
                continue
            time.sleep(poll_s)

    def fetch(self, job):
        return _sampler_counts(job)

    def retrieve(self, job_id):
        return self.service().job(job_id)

    def get_calibration(self):
        return _ibm_calibration(self.get_backend())

    def qpu_seconds(self, job, wait_s: float = 300, poll_s: float = 5):
        # IBM fills in usage a few seconds after the job finishes; until then it
        # reports 0 (seen 2026-11-01). Wait for usage.status == "complete".
        import time

        deadline = time.monotonic() + wait_s
        while True:
            usage = job.metrics().get("usage") or {}
            if usage.get("status") == "complete" or time.monotonic() > deadline:
                return usage.get("quantum_seconds") if usage.get("status") == "complete" else None
            time.sleep(poll_s)

    def job_timing(self, job):
        ts = job.metrics().get("timestamps", {})
        return {"created": ts.get("created"), "start": ts.get("running"),
                "end": ts.get("finished"), "raw": jsonable(job.metrics())}


class FakeIBMAdapter(BackendAdapter):
    """IBM fake backend (Aer with the snapshot noise model) via SamplerV2 local mode."""

    provider = "fake_ibm"
    is_mock = True

    def _load_backend(self) -> BackendV2:
        import qiskit_ibm_runtime.fake_provider as fp

        return getattr(fp, self.backend_name)()

    def submit(self, circuits, shots, *, confirm=False):
        from qiskit_ibm_runtime import SamplerV2

        return SamplerV2(mode=self.get_backend()).run(list(circuits), shots=shots)

    def fetch(self, job):
        return _sampler_counts(job)

    def get_calibration(self):
        return _ibm_calibration(self.get_backend())

    def qpu_seconds(self, job):
        return None

    def job_timing(self, job):
        return {"created": None, "start": None, "end": None, "raw": None}


# --------------------------------------------------------------------- IQM

def _qubit_names(backend: BackendV2) -> dict[str, str]:
    """Qiskit index -> IQM qubit name (QB1..)."""
    return {str(i): backend.index_to_qubit_name(i) for i in range(backend.num_qubits)}


def _iqm_counts(job: Any) -> list[dict[str, int]]:
    result = job.result()
    return [dict(result.get_counts(i)) for i in range(len(result.results))]


class IQMAdapter(BackendAdapter):
    """Real IQM device via IQM Resonance (token read from IQM_TOKEN by iqm-client)."""

    provider = "iqm"
    is_mock = False

    def __init__(self, device_id: str, backend_name: str, transpile_seed: int,
                 optimization_level: int = 1, provider_cfg: dict | None = None) -> None:
        super().__init__(device_id, backend_name, transpile_seed, optimization_level)
        self.cfg = provider_cfg or {}

    def _load_backend(self) -> BackendV2:
        from iqm.qiskit_iqm import IQMProvider

        _load_env()
        # Do not pass token=: iqm-client refuses mixed auth sources when IQM_TOKEN is set.
        provider = IQMProvider(self.cfg.get("url", "https://resonance.meetiqm.com/"),
                               quantum_computer=self.backend_name)
        return provider.get_backend()

    def submit(self, circuits, shots, *, confirm=False):
        if not confirm:
            raise SpendRefused(f"refusing to submit to {self.backend_name} without confirm=True")
        return self.get_backend().run(list(circuits), shots=shots)

    def fetch(self, job):
        return _iqm_counts(job)

    def retrieve(self, job_id):
        return self.get_backend().retrieve_job(job_id)

    def get_calibration(self):
        backend = self.get_backend()
        cal_id = backend.architecture.calibration_set_id
        qms = backend.client.get_quality_metric_set()
        # Gate durations live in the calibration set, not the quality-metric set.
        # iqm-client exposes it only through a private attribute (36.0.0); keep just
        # the `gates.*.duration` observations (the full set is ~2600 pulse parameters).
        cal_set = backend.client._storage.get_calibration_set(cal_id)
        durations = [o.model_dump(mode="json") for o in cal_set.observations
                     if o.dut_field.startswith("gates.") and o.dut_field.endswith(".duration")]
        return {
            "format": "iqm_quality_metric_set",
            "backend_name": self.backend_name,
            "calibration_set_id": jsonable(cal_id),
            "qubit_names": _qubit_names(backend),
            "quality_metric_set": jsonable(qms.model_dump(mode="json")),
            "gate_durations": jsonable(durations),
        }

    def _timeline(self, job) -> dict[str, str]:
        data = self.get_backend().client.get_job(UUID(str(job.job_id()))).job_data
        return {e.status: e.timestamp.astimezone(timezone.utc).isoformat() for e in data.timeline}

    def qpu_seconds(self, job):
        # Execution window from the job timeline. Whether this equals the billed time
        # is checked against the dashboard credit balance during the pilot.
        tl = self._timeline(job)
        if "execution_started" not in tl or "execution_ended" not in tl:
            return None
        start = datetime.fromisoformat(tl["execution_started"])
        end = datetime.fromisoformat(tl["execution_ended"])
        return (end - start).total_seconds()

    def job_timing(self, job):
        tl = self._timeline(job)
        return {"created": tl.get("created"), "start": tl.get("execution_started"),
                "end": tl.get("execution_ended"), "raw": tl}


class FakeIQMAdapter(BackendAdapter):
    """IQM fake backend (Aer with IQM's bundled error profile)."""

    provider = "fake_iqm"
    is_mock = True

    def _load_backend(self) -> BackendV2:
        import iqm.qiskit_iqm as qi
        from iqm.qiskit_iqm.fake_backends import fake_garnet

        cls = getattr(qi, self.backend_name, None) or getattr(fake_garnet, self.backend_name)
        return cls()

    def submit(self, circuits, shots, *, confirm=False):
        return self.get_backend().run(list(circuits), shots=shots)

    def fetch(self, job):
        return _iqm_counts(job)

    def get_calibration(self):
        backend = self.get_backend()
        return {
            "format": "iqm_fake_error_profile",
            "backend_name": backend.name,
            "qubit_names": _qubit_names(backend),
            "error_profile": jsonable(vars(backend.error_profile)),
        }

    def qpu_seconds(self, job):
        return None

    def job_timing(self, job):
        return {"created": None, "start": None, "end": None, "raw": None}


# ----------------------------------------------------------------- factory

ADAPTERS: dict[str, type[BackendAdapter]] = {
    "ibm": IBMAdapter,
    "fake_ibm": FakeIBMAdapter,
    "iqm": IQMAdapter,
    "fake_iqm": FakeIQMAdapter,
}


def get_adapter(device_id: str, devices: dict, experiment: dict) -> BackendAdapter:
    """Build the adapter for a device ID from devices.yaml + experiment.yaml."""
    if device_id not in devices["devices"]:
        raise KeyError(f"unknown device {device_id!r}; see config/devices.yaml")
    dev = devices["devices"][device_id]
    cls = ADAPTERS[dev["provider"]]
    kwargs: dict[str, Any] = {
        "transpile_seed": experiment["seeds"]["transpile"],
        "optimization_level": experiment["transpile"]["optimization_level"],
    }
    if not cls.is_mock:
        kwargs["provider_cfg"] = devices["providers"][dev["provider"]]
    return cls(device_id, dev["backend"], **kwargs)


def enabled_devices(devices: dict, mock: bool) -> list[str]:
    """Enabled device IDs, either only mocks or only real devices."""
    return [d for d, v in devices["devices"].items()
            if v.get("enabled", True) and ADAPTERS[v["provider"]].is_mock == mock]
