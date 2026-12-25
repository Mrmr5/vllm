# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only snapshot of the local rollback prototype for issue #77096."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _commit_gdn_kernel(
    SSM,
    CONV,
    TABLE,
    OFFSET,
    table_stride,
    ssm_stride,
    conv_stride,
    time_stride,
    channel_stride,
    SIZE: tl.constexpr,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    table = TABLE + row * table_stride
    accepted = tl.load(OFFSET + row)
    base = tl.load(table).to(tl.int64)
    scratch = tl.load(table + 1).to(tl.int64)
    source = tl.load(table + accepted).to(tl.int64)
    if base == 0 or scratch == 0:
        return

    if block < tl.cdiv(SIZE, BLOCK):
        i = block * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(SSM + source * ssm_stride + i, mask=i < SIZE, other=0)
        tl.store(SSM + base * ssm_stride + i, x, mask=i < SIZE)
        tl.store(SSM + scratch * ssm_stride + i, x, mask=i < SIZE)
    else:
        # Each program owns disjoint channels. Move the window left in
        # ascending time order so overlapping source values survive.
        c = (block - tl.cdiv(SIZE, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        for j in tl.static_range(WIDTH):
            ptr = CONV + base * conv_stride + c * channel_stride
            history = tl.load(
                ptr + (accepted + j) * time_stride, mask=c < CHANNELS, other=0
            )
            tl.store(ptr + j * time_stride, history, mask=c < CHANNELS)
            dst = CONV + scratch * conv_stride + c * channel_stride
            tl.store(dst + j * time_stride, history, mask=c < CHANNELS)


def commit_gdn_state(
    ssm: torch.Tensor,
    conv: torch.Tensor,
    table: torch.Tensor,
    offset: torch.Tensor,
    width: int,
) -> None:
    """Commit verified history to column 0 and fork column 1 for drafting.

    conv is a [blocks, time, channels] view. Block strides can include
    padding, and the source SSM may alias either destination.
    """
    assert table.size(1) >= 2 and table.stride(1) == 1
    assert ssm[0].is_contiguous() and offset.is_contiguous()
    size, channels = ssm[0].numel(), conv.size(2)
    block = 512
    grid = (table.size(0), triton.cdiv(size, block) + triton.cdiv(channels, block))
    _commit_gdn_kernel[grid](
        ssm,
        conv,
        table,
        offset,
        table.stride(0),
        ssm.stride(0),
        *conv.stride(),
        size,
        channels,
        width,
        block,
    )
