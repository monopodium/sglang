"""uccl-p2p relay receiver for the ``sendrecv_broadcast_uccl`` weight-update mode.

This is the receiver (relay TP0) half of the one-sided RDMA-write transport that
replaces the cross-node NCCL ``isend``/``irecv`` of ``sendrecv_broadcast``. See
``docs/UCCL_P2P_WEIGHT_SYNC_DESIGN.md`` for the full design.

Roles (uccl forces writer = ``connect`` side, receiver = ``accept`` side):
  * trainer rank0  = client / writer  (miles side)
  * relay   TP0    = server / receiver (this module)

The relay owns a small ring of pre-registered GPU "arena" buffers. Each buffer is
``advertise``-d once at connection setup, and the resulting 64-byte ``FifoItem``
blobs are shipped to the trainer (base64, over the existing Ray/HTTP control plane).
The trainer RDMA-writes each flattened bucket into ``arena[slot]`` and then — only
after its ``poll_async`` reports the write complete — fires the metadata RPC that
tells this side to reconstruct + enqueue that slot. Because the RPC arrives strictly
after the remote-HBM write is acked (IB RC ordering), the arena slot is guaranteed
fully written when we read it.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)

# Ring depth and per-slot size are intentionally small, tunable constants. The
# writer gates K-deep on the receive refs so a slot is never overwritten before
# this side has copied it out.
DEFAULT_NUM_SLOTS = 2
# Per-slot headroom multiplier over --update-weight-buffer-size, to absorb a single
# oversized tensor (e.g. an 8B embedding ~1.24 GB > a 1 GB bucket cap) and any HF
# conversion overspill.
DEFAULT_SLOT_SIZE_MULT = 2


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s.encode("ascii"))


class UcclRelayReceiver:
    """Holds the relay-side uccl endpoint + registered arena for one trainer PP source.

    One instance per ``group_name`` (i.e. per trainer PP stage). Lives on relay TP0.
    """

    def __init__(self, device: torch.device, gpu_idx: int):
        self.device = device
        self.gpu_idx = gpu_idx
        self.ep = None
        self.conn_id: Optional[int] = None
        self.num_slots: int = 0
        self.slot_bytes: int = 0
        self.arena: List[torch.Tensor] = []
        self.mr_ids: List[int] = []
        self.fifo_blobs: List[bytes] = []
        self._accept_thread: Optional[threading.Thread] = None
        self._accept_error: Optional[str] = None

    def setup(self, num_slots: int, slot_bytes: int) -> str:
        """Create the endpoint + arena and return a ``UCCLMETA:<b64>`` message token.

        The token base64-encodes ``{meta, fifo_blobs, num_slots, slot_bytes}`` so it
        survives the ``" | ".join`` that ``FanOutCommunicator.merge_results`` applies
        to per-rank messages (base64 has no spaces or ``|``).
        """
        from uccl import p2p  # lazy: only import when the uccl mode is actually used

        self.num_slots = num_slots
        self.slot_bytes = slot_bytes

        self.ep = p2p.Endpoint(self.gpu_idx)
        meta = self.ep.get_metadata()

        # Pre-register the arena and advertise every slot exactly once.
        self.arena = []
        self.mr_ids = []
        self.fifo_blobs = []
        for slot in range(num_slots):
            buf = torch.empty(slot_bytes, dtype=torch.uint8, device=self.device)
            ok, mr_id = self.ep.reg(buf.data_ptr(), slot_bytes)
            if not ok:
                raise RuntimeError(f"uccl relay: reg() failed for slot {slot}")
            ok, fifo_blob = self.ep.advertise(mr_id, buf.data_ptr(), slot_bytes)
            if not ok:
                raise RuntimeError(f"uccl relay: advertise() failed for slot {slot}")
            self.arena.append(buf)
            self.mr_ids.append(mr_id)
            self.fifo_blobs.append(bytes(fifo_blob))

        # accept() blocks until the trainer connects. Run it off the RPC thread so we
        # can return `meta` first — the trainer needs `meta` to call connect().
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="uccl-relay-accept", daemon=True
        )
        self._accept_thread.start()

        payload = {
            "meta": _b64e(bytes(meta)),
            "fifo_blobs": [_b64e(fb) for fb in self.fifo_blobs],
            "num_slots": num_slots,
            "slot_bytes": slot_bytes,
        }
        return "UCCLMETA:" + _b64e(json.dumps(payload).encode("ascii"))

    def _accept_loop(self) -> None:
        try:
            ok, r_ip, r_gpu, conn_id = self.ep.accept()
            if not ok:
                self._accept_error = "uccl relay: accept() returned failure"
                return
            self.conn_id = conn_id
            logger.info(
                "uccl relay: accepted trainer connection from %s (conn_id=%s)",
                r_ip,
                conn_id,
            )
        except Exception as e:  # noqa: BLE001
            self._accept_error = f"uccl relay: accept() raised {e!r}"
            logger.error(self._accept_error)

    def wait_connected(self, timeout_s: float = 120.0) -> None:
        if self._accept_thread is not None:
            self._accept_thread.join(timeout_s)
        if self._accept_error is not None:
            raise RuntimeError(self._accept_error)
        if self.conn_id is None:
            raise RuntimeError("uccl relay: trainer did not connect within timeout")

    def copy_out_slot(self, slot: int, total_bytes: int) -> torch.Tensor:
        """Return a fresh contiguous uint8 GPU buffer holding ``arena[slot][:total_bytes]``.

        Copying out frees the arena slot immediately (so it may be reused for the next
        write once this RPC returns), and makes the downstream loader path byte-identical
        to the NCCL ``irecv`` path (which also loads from a fresh per-bucket buffer).
        """
        if self.conn_id is None:
            self.wait_connected()
        if slot < 0 or slot >= self.num_slots:
            raise RuntimeError(f"uccl relay: slot {slot} out of range [0,{self.num_slots})")
        if total_bytes > self.slot_bytes:
            raise RuntimeError(
                f"uccl relay: bucket {total_bytes} B exceeds slot size {self.slot_bytes} B; "
                "increase --update-weight-buffer-size headroom or slot count."
            )
        # The RDMA write into arena[slot] is guaranteed complete before this RPC was
        # sent (writer only signals after poll_async). Sync so the NIC's GPUDirect
        # writes are visible to the copy kernel, then copy out.
        torch.get_device_module(self.device).synchronize()
        recv_buf = torch.empty(total_bytes, dtype=torch.uint8, device=self.device)
        recv_buf.copy_(self.arena[slot][:total_bytes])
        return recv_buf

    def close(self) -> None:
        try:
            if self.ep is not None:
                for mr_id in self.mr_ids:
                    try:
                        self.ep.dereg(mr_id)
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            self.ep = None
            self.conn_id = None
            self.arena = []
            self.mr_ids = []
            self.fifo_blobs = []


def parse_uccl_meta_message(message: str) -> dict:
    """Trainer-side: extract the ``UCCLMETA:<b64>`` token from a merged RPC message."""
    for tok in message.split():
        if tok.startswith("UCCLMETA:"):
            raw = _b64d(tok[len("UCCLMETA:") :])
            payload = json.loads(raw.decode("ascii"))
            return {
                "meta": _b64d(payload["meta"]),
                "fifo_blobs": [_b64d(fb) for fb in payload["fifo_blobs"]],
                "num_slots": payload["num_slots"],
                "slot_bytes": payload["slot_bytes"],
            }
    raise RuntimeError(f"uccl relay: no UCCLMETA token in message: {message!r}")
