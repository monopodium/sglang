# SPDX-License-Identifier: Apache-2.0

import base64
import bisect
import enum
import importlib
import importlib.util
import logging
import time
from typing import List

import requests

logger = logging.getLogger(__name__)


class RemoteInstanceWeightLoaderBackend(str, enum.Enum):
    NCCL = "nccl"
    TRANSFER_ENGINE = "transfer_engine"
    MODELEXPRESS = "modelexpress"


def trigger_init_weights_send_group_for_remote_instance_request(
    remote_instance_weight_loader_seed_instance_ip: str,
    remote_instance_weight_loader_seed_instance_service_port: int,
    remote_instance_weight_loader_send_weights_group_ports: List[int],
    remote_instance_weight_loader_client_id: str,
):
    seed_instance_service_url = f"http://{remote_instance_weight_loader_seed_instance_ip}:{remote_instance_weight_loader_seed_instance_service_port}"
    # Only support loading weights from instance with same parallelism strategy.
    # Per TP rank pair between seed and dst instances will build a communication group for sending weights.
    # i.e. seed TP 0 <-> dst TP 0, seed TP 1 <-> dst TP 1, etc.
    # Each communication group will have a world size 2.
    try:
        requests.post(
            f"{seed_instance_service_url}/init_weights_send_group_for_remote_instance",
            json={
                "master_address": remote_instance_weight_loader_seed_instance_ip,
                "ports": (
                    ",".join(
                        str(p)
                        for p in remote_instance_weight_loader_send_weights_group_ports
                    )
                ),
                "group_rank": 0,
                "world_size": 2,
                "group_name": f"send_weights_{remote_instance_weight_loader_client_id}",
                "backend": "nccl",
            },
        )
    except Exception as e:
        logger.error(
            f"Failed to trigger init_weights_send_group_for_remote_instance_request to seed instance {seed_instance_service_url}: {e}."
        )
        raise


def trigger_transferring_weights_request(
    remote_instance_weight_loader_seed_instance_ip: str,
    remote_instance_weight_loader_seed_instance_service_port: int,
    remote_instance_weight_loader_send_weights_group_ports: List[int],
    remote_instance_weight_loader_client_id: str,
):
    seed_instance_service_url = f"http://{remote_instance_weight_loader_seed_instance_ip}:{remote_instance_weight_loader_seed_instance_service_port}"
    try:
        requests.post(
            f"{seed_instance_service_url}/send_weights_to_remote_instance",
            json={
                "master_address": remote_instance_weight_loader_seed_instance_ip,
                "ports": (
                    ",".join(
                        str(p)
                        for p in remote_instance_weight_loader_send_weights_group_ports
                    )
                ),
                "group_name": f"send_weights_{remote_instance_weight_loader_client_id}",
            },
        )
    except Exception as e:
        logger.error(f"Failed to trigger send weights to remote instance request: {e}")
        raise


def get_remote_instance_transfer_engine_info_per_rank(
    seed_url: str, rank: int, role: str
):
    try:
        response = requests.get(
            f"{seed_url}/get_remote_instance_transfer_engine_info",
            params={"rank": rank, "role": role},
        )

        if response.status_code == 200:
            data = response.json()

            if "remote_instance_transfer_engine_info" in data:
                return data["remote_instance_transfer_engine_info"]
            else:
                logger.error(
                    "Failed to get `remote_instance_transfer_engine_info` in response."
                )
                return None
        else:
            logger.error(f"request.get failed: {response.status_code}")
            return None
    except Exception as e:
        logger.error(f"Exception: {e}")
        return None


def register_memory_region(model, transfer_engine):
    if importlib.util.find_spec("torch") is None:
        return register_memory_region_v1(model, transfer_engine)
    else:
        return register_memory_region_v2(model, transfer_engine)


def register_memory_region_v1(model, transfer_engine):
    start_tic = time.time()

    weight_mr_dict = {}
    for name, weight in model.named_parameters():
        ret = transfer_engine.register_memory(
            weight.data_ptr(), weight.numel() * weight.element_size()
        )
        if ret != 0:
            raise RuntimeError(
                f"register memory failed for weight {name}, error: {ret}"
            )
        weight_mr_dict[name] = (
            weight.data_ptr(),
            weight.numel(),
            weight.element_size(),
        )

    end_tic = time.time()
    logger.debug(f"Register memory region time: {(end_tic - start_tic):.4f}s")
    return weight_mr_dict


def register_memory_region_v2(model, transfer_engine):
    start_tic = time.time()

    weight_mr_dict, weight_blocks_for_reg_mr = _collect_weight_blocks(model)

    # Register merged memory blocks that hold weights.
    for weight_block in weight_blocks_for_reg_mr:
        address, size = weight_block
        ret = transfer_engine.register_memory(address, size)
        if ret != 0:
            raise RuntimeError(
                f"register memory failed for weight block at address {address} with size {size}, error: {ret}"
            )

    end_tic = time.time()
    logger.debug(f"Register memory region v2 time: {(end_tic - start_tic):.4f}s")
    return weight_mr_dict


def register_memory_region_nixl(model, nixl_agent, gpu_id):
    """Registers the weights with `nixl_agent` as VRAM blocks; returns the weight table and the registration,
    which must stay referenced while peers write."""
    weight_mr_dict, weight_blocks = _collect_weight_blocks(model)
    registration = nixl_agent.register_memory(
        [(address, size, gpu_id, "") for address, size in weight_blocks], "VRAM"
    )
    return weight_mr_dict, registration


def register_memory_region_uccl(model, endpoint):
    """Registers the weights' memory blocks with the UCCL-P2P `endpoint` and advertises every weight as an RDMA
    write target.

    Returns the weight table, each weight's 64-byte UCCL write descriptor (base64), each weight's dtype (the peer
    picks the lossless codec by it), and the registered mr ids, which must stay registered while peers write.
    """
    weight_mr_dict, weight_blocks = _collect_weight_blocks(model)
    blocks = []  # (start, size, mr_id), sorted by start
    for address, size in sorted(weight_blocks):
        ok, mr_id = endpoint.reg(address, size)
        if not ok:
            raise RuntimeError(f"UCCL could not register the weight block at {address:#x} ({size} bytes)")
        blocks.append((address, size, mr_id))
    block_starts = [start for start, _, _ in blocks]
    mr_ids = [mr_id for _, _, mr_id in blocks]

    descriptors, dtypes = {}, {}
    for name, weight in model.named_parameters():
        address, numel, element_size = weight_mr_dict[name]
        nbytes = numel * element_size
        dtypes[name] = str(weight.dtype).removeprefix("torch.")
        if nbytes == 0:
            continue
        if nbytes >= 1 << 32:
            raise ValueError(f"{name} is {nbytes} bytes; a UCCL write descriptor covers < 4 GiB")
        index = bisect.bisect_right(block_starts, address) - 1
        if index >= 0 and address + nbytes <= blocks[index][0] + blocks[index][1]:
            mr_id = blocks[index][2]
        else:
            # not inside a caching-allocator block (e.g. allocated outside torch's allocator)
            ok, mr_id = endpoint.reg(address, nbytes)
            if not ok:
                raise RuntimeError(f"UCCL could not register {name} at {address:#x} ({nbytes} bytes)")
            mr_ids.append(mr_id)
        ok, blob = endpoint.advertise(mr_id, address, nbytes)
        if not ok:
            raise RuntimeError(f"UCCL could not advertise {name}")
        descriptors[name] = base64.b64encode(bytes(blob)).decode("ascii")
    return weight_mr_dict, descriptors, dtypes, mr_ids


def _collect_weight_blocks(model):
    weight_mr_dict = {}
    weight_addr_set = set()
    for name, weight in model.named_parameters():
        weight_mr_dict[name] = (
            weight.data_ptr(),
            weight.numel(),
            weight.element_size(),
        )
        weight_addr_set.add(weight.data_ptr())

    import torch

    memory_snapshot = torch.cuda.memory.memory_snapshot()
    weight_blocks_for_reg_mr = []
    # Blocks in each segment have continuous physical addresses,
    # so they can be merged for memory registration.
    for segment in memory_snapshot:
        current_weight_block = None
        blocks = segment.get("blocks", [])
        for block in blocks:
            address = block.get("address", -1)
            size = block.get("size", -1)
            state = block.get("state", "")
            if address < 0 or size < 0 or state == "":
                continue
            # Only register active allocated memory blocks that hold weights.
            if state == "active_allocated":
                if address in weight_addr_set:
                    if current_weight_block is None:
                        current_weight_block = (address, size)
                    elif current_weight_block[0] + current_weight_block[1] == address:
                        current_weight_block = (
                            current_weight_block[0],
                            current_weight_block[1] + size,
                        )
                    else:
                        weight_blocks_for_reg_mr.append(current_weight_block)
                        current_weight_block = (address, size)
        if current_weight_block is not None:
            weight_blocks_for_reg_mr.append(current_weight_block)
    return weight_mr_dict, weight_blocks_for_reg_mr
