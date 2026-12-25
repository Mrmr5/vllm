# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from .prototype import commit_gdn_state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("dim_first", [False, True])
def test_commit_gdn_state(depth, dim_first):
    # Nonconsecutive slots and padded strides, including a partial last tile.
    n, width, channels = 4, 3, 577
    count = n * (depth + 1) + 1
    generator = torch.Generator().manual_seed(77096)
    blocks = (torch.randperm(count - 1, generator=generator) + 1).view(n, -1)
    table = torch.nn.functional.pad(blocks, (0, 1)).int().cuda()[:, :-1]
    ssm = torch.randn(count, 1060, generator=generator).cuda()[:, :1025]
    conv = (
        torch.randn(count, width + depth, channels, generator=generator)
        .bfloat16()
        .cuda()
    )
    if dim_first:
        conv = conv.transpose(1, 2).contiguous().transpose(1, 2)
    for step in range(3):
        offsets = (torch.arange(n) % (depth + 1)).roll(step)
        expected_s, expected_c = ssm.clone(), conv.clone()
        for row, k in zip(blocks.tolist(), offsets.tolist()):
            for dst in row[:2]:
                expected_s[dst] = ssm[row[k]]
                expected_c[dst, :width] = conv[row[0], k : k + width]
        commit_gdn_state(ssm, conv, table, offsets.cuda(), width)
        torch.testing.assert_close(ssm, expected_s, rtol=0, atol=0)
        torch.testing.assert_close(conv, expected_c, rtol=0, atol=0)
        # Simulate speculative writes and reorder the batch.
        ssm[table[:, 1].long()] = -1
        conv[table[:, 1].long()] = -1
        blocks = blocks.roll(1, 0)
        table = table.roll(1, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "schedule",
    [
        pytest.param(
            [("ABCD", [3, 0, 2, 1]), ("ABCD", [0, 2, 1, 3])], id="mixed-lengths"
        ),
        pytest.param(
            [("ABCD", [1, 2, 3, 0]), ("DACE", [3, 1, 0, 2]), ("EAD", [0, 3, 2])],
            id="reorder-retire-admit",
        ),
        pytest.param([("ABCD", [3, 3, 3, 3])] * 3, id="all-accepted"),
    ],
)
def test_gdn_committed_history(schedule):
    """Compare GPU slot selection with serial history keyed by request ID."""
    # Each row has four nonadjacent slots. E reuses B's retired allocation.
    slots = {name: [i + 4 * j for j in range(4)] for i, name in enumerate("ABCD", 1)}
    slots["E"] = slots["B"]
    ssm = torch.full((17, 1), -1, device="cuda", dtype=torch.int64)
    conv = torch.full((17, 6, 1), -1, device="cuda", dtype=torch.bfloat16)
    histories = {}
    for step, (names, accepted) in enumerate(schedule):
        rows = [slots[name] for name in names]
        for name, row, k in zip(names, rows, accepted, strict=True):
            if name not in histories:
                histories[name] = [ord(name)]
                ssm[row[0]] = ord(name)
                conv[row[0], :3] = 0
                conv[row[0], 2] = ord(name)
            # A simple order-sensitive recurrence tags all candidate states.
            # The first input is mandatory, then up to three accepted drafts.
            tokens = [10 * step + ord(name) - 64 + i for i in range(4)]
            value = ssm[row[0]].clone()
            window = conv[row[0], :3].clone()
            for dst, token in zip(row, tokens, strict=True):
                value = value * 17 + token
                ssm[dst] = value
            conv[row[0], :2] = window[1:]
            conv[row[0], 2:, 0] = torch.tensor(tokens, device="cuda")
            histories[name].extend(tokens[: 1 + k])

        table = torch.tensor(rows, device="cuda", dtype=torch.int32)
        offsets = torch.tensor(accepted, device="cuda", dtype=torch.int32)
        commit_gdn_state(ssm, conv, table, offsets, 3)
        for name, row in zip(names, rows, strict=True):
            history = histories[name]
            expected = 0
            for token in history:
                expected = expected * 17 + token
            for dst in row[:2]:
                assert ssm[dst].item() == expected, (step, name, dst)
                assert conv[dst, :3, 0].tolist() == ([0, 0] + history)[-3:]
            # Draft-only writes must never leak into the next round.
            ssm[row[1]] = -99
            conv[row[1]] = -99
        assert ssm[0].item() == -1
