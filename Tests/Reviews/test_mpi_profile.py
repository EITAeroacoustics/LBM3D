"""Exercise MPI window accounting without AMReX or a GPU."""

import unittest

from Tests.Core.T74_mpi_profile import (
    check_ibm_odd,
    compare_staging,
    profile_nodes,
    summarize,
)


def record(
    level,
    rank,
    cells,
    *,
    exchange=False,
    timing="sample_mpi_s=0 route_mpi_s=0 ibm_wait_s=0",
):
    steps = 20 * 2**level
    calls = steps if exchange else 0
    phases = "".join(
        f" route_{parity}_calls={calls // 2} route_{parity}_mpi_s=0"
        f" route_{parity}_send_peers=0 route_{parity}_recv_peers=0"
        f" route_{parity}_send_bytes=0 route_{parity}_recv_bytes=0 route_{parity}_max_bytes=0"
        for parity in ("even", "odd")
    )
    return (
        f"LBM_MPI_PROFILE level={level} rank={rank} steps={steps} cells={cells}"
        f" reverse_calls={steps // 2} halo_calls={steps} boxes={int(cells > 0)}"
        " sources=0 window_s=1 level_s=0.25 samples=0 routes=0"
        " sample_d2h_bytes=0 sample_h2d_bytes=0 route_d2h_bytes=0 route_h2d_bytes=0"
        " send_messages=0 recv_messages=0 send_bytes=0 recv_bytes=0"
        " parent_messages=0 parent_recv_messages=0 parent_send_bytes=0 parent_recv_bytes=0"
        " interface_send_bytes=0 interface_recv_bytes=0"
        " interface_messages=0 interface_recv_messages=0"
        " sample_send_bytes=0 sample_recv_bytes=0 route_send_bytes=0 route_recv_bytes=0"
        f" {timing} sample_calls={calls} route_calls={calls} sample_send_peers=0 route_send_peers=0"
        " odd_link_bytes=0 odd_link_updates=0 odd_save_ms=0 odd_restore_ms=0"
        f" odd_restore_wait_s=0{phases}"
    )


class MpiProfileTest(unittest.TestCase):
    def test_ibm_odd_plan_and_execution(self):
        rank = dict(
            rank=0,
            steps=20,
            cells=64,
            boxes=2,
            send_messages=10,
            recv_messages=10,
            sample_calls=20,
            route_calls=20,
            corrected_even_s=0.1,
            corrected_odd_s=0.1,
            corrected_odd_splits=10,
            odd_producer_cells=16,
            odd_interior_cells=48,
            remote_collision_ms=1,
            interior_stream_ms=2,
            even_target_slots=4,
            even_target_boxes=1,
            odd_target_slots=3,
            odd_target_boxes=2,
        )
        empty = dict(
            rank,
            rank=1,
            cells=0,
            boxes=0,
            send_messages=0,
            recv_messages=0,
            corrected_odd_splits=0,
            odd_producer_cells=0,
            odd_interior_cells=0,
            even_target_slots=0,
            even_target_boxes=0,
            odd_target_slots=0,
            odd_target_boxes=0,
        )
        levels = [{"rows": [rank, empty]}]
        check_ibm_odd(levels, "split")
        with self.assertRaisesRegex(ValueError, "split count"):
            check_ibm_odd(levels, "batched")
        rank["corrected_odd_splits"] = 0
        check_ibm_odd(levels, "batched")
        with self.assertRaisesRegex(ValueError, "split count"):
            check_ibm_odd(levels, "split")
        local = dict(empty, cells=64, boxes=2, odd_interior_cells=64)
        check_ibm_odd([{"rows": [local]}], "batched")
        local.update(odd_producer_cells=1, odd_interior_cells=63)
        with self.assertRaisesRegex(ValueError, "cell partition"):
            check_ibm_odd([{"rows": [local]}], "batched")
        rank["odd_interior_cells"] -= 1
        with self.assertRaisesRegex(ValueError, "cell partition"):
            check_ibm_odd(levels, "batched")

    def test_empty_rank_and_subcycling(self):
        log = "\n".join(
            record(level, rank, 20 * rank) for level in range(2) for rank in range(2)
        )
        fine = summarize(log, 2, 2)[1]
        self.assertEqual(fine["ranks_without_boxes"], 1)
        self.assertEqual(fine["metrics"]["cells"]["max_over_mean"], 2)
        self.assertIsNone(fine["metrics"]["routes"]["max_over_mean"])

    def test_ibm_wait_and_post_by_rank(self):
        a = record(0, 0, 10, timing="sample_mpi_s=0.5 route_mpi_s=0.125 ibm_wait_s=0.5")
        b = record(0, 1, 10, timing="sample_mpi_s=0.25 route_mpi_s=0.5 ibm_wait_s=0.25")
        log = a + "\n" + b
        metrics = summarize(log, 2, 1)[0]["metrics"]
        self.assertEqual(metrics["ibm_mpi_s"]["max"], 0.75)
        self.assertEqual(metrics["ibm_post_s"]["max"], 0.5)
        with self.assertRaisesRegex(ValueError, "partial IBM MPI"):
            summarize(log.replace(" ibm_wait_s=0.25", ""), 2, 1)
        with self.assertRaisesRegex(ValueError, "wait exceeds"):
            summarize(log.replace("ibm_wait_s=0.5", "ibm_wait_s=1"), 2, 1)

    def test_send_only_and_receive_only(self):
        sender = (
            record(0, 0, 10, exchange=True)
            .replace("routes=0", "routes=100")
            .replace("route_send_bytes=0", "route_send_bytes=80")
            .replace("route_d2h_bytes=0", "route_d2h_bytes=80")
            .replace("route_send_peers=0", "route_send_peers=1")
            .replace("route_odd_send_bytes=0", "route_odd_send_bytes=80")
            .replace("route_odd_send_peers=0", "route_odd_send_peers=1")
            .replace("route_odd_max_bytes=0", "route_odd_max_bytes=8")
        )
        receiver = (
            record(0, 1, 10, exchange=True)
            .replace("route_recv_bytes=0", "route_recv_bytes=80")
            .replace("route_h2d_bytes=0", "route_h2d_bytes=80")
            .replace("route_odd_recv_bytes=0", "route_odd_recv_bytes=80")
            .replace("route_odd_recv_peers=0", "route_odd_recv_peers=1")
        )
        log = sender + "\n" + receiver
        self.assertEqual(
            summarize(log, 2, 1)[0]["metrics"]["route_send_bytes"]["max"], 80
        )
        with self.assertRaisesRegex(ValueError, "inconsistent IBM staging"):
            summarize(log.replace("route_d2h_bytes=80", "route_d2h_bytes=800"), 2, 1)
        with self.assertRaisesRegex(ValueError, "unbalanced AA route"):
            summarize(sender + "\n" + record(0, 1, 10, exchange=True), 2, 1)

    def test_missing_counter_groups(self):
        row = record(0, 0, 10)
        for prefix, error in (
            (("ibm_wait_s=", "sample_mpi_s=", "route_mpi_s="), "partial IBM MPI"),
            (
                (
                    "sample_calls=",
                    "route_calls=",
                    "sample_send_peers=",
                    "route_send_peers=",
                    "odd_",
                ),
                "partial communication",
            ),
            (("route_even_", "route_odd_"), "partial AA"),
        ):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, error):
                summarize(
                    " ".join(
                        field for field in row.split() if not field.startswith(prefix)
                    ),
                    1,
                    1,
                )

    def test_reflection_peers_and_odd_links(self):
        log = "\n".join(record(0, rank, 10, exchange=True) for rank in range(2))
        self.assertEqual(summarize(log, 2, 1)[0]["metrics"]["sample_calls"]["min"], 20)
        for before, after, error in (
            ("route_calls=20", "route_calls=49", "collective calls"),
            ("sample_send_peers=0", "sample_send_peers=2", "peer count"),
            ("odd_link_updates=0", "odd_link_updates=25", "boundary link"),
            ("odd_link_bytes=0", "", "partial communication"),
        ):
            with self.assertRaisesRegex(ValueError, error):
                summarize(log.replace(before, after, 1), 2, 1)

    def test_aa_route_fanout(self):
        from Tests.Core.T74_mpi_profile import check_route_phases

        rows = []
        for rank in range(2):
            row = dict(
                route_calls=20,
                route_send_peers=1 - rank,
                route_send_bytes=80 * (1 - rank),
                route_recv_bytes=80 * rank,
            )
            for phase in ("even", "odd"):
                prefix = f"route_{phase}_"
                send = int(phase == "odd" and rank == 0)
                recv = int(phase == "odd" and rank == 1)
                for key, value in dict(
                    calls=10,
                    send_peers=send,
                    recv_peers=recv,
                    max_bytes=8 * send,
                    send_bytes=80 * send,
                    recv_bytes=80 * recv,
                    mpi_s=0,
                ).items():
                    row[prefix + key] = value
            rows.append(row)
        check_route_phases(rows, 2)
        for key in ("route_send_peers", "route_odd_calls", "route_odd_max_bytes"):
            with self.assertRaisesRegex(ValueError, "AA route"):
                check_route_phases([{**rows[0], key: 0}, rows[1]], 2)
        # One peer sends 16 bytes per odd call. A nonzero peak of 8
        # cannot carry this traffic, even though the totals balance.
        sender = dict(rows[0], route_send_bytes=160, route_odd_send_bytes=160)
        receiver = dict(rows[1], route_recv_bytes=160, route_odd_recv_bytes=160)
        with self.assertRaisesRegex(ValueError, "AA route maximum"):
            check_route_phases([sender, receiver], 2)
        sender["route_odd_max_bytes"] = 16
        check_route_phases([sender, receiver], 2)
        rows[1].pop("route_even_recv_peers")
        with self.assertRaisesRegex(ValueError, "partial AA"):
            check_route_phases(rows, 2)

    def test_gpu_permutation(self):
        def placement(order):
            return "\n".join(
                f"CASE_MAPPING rank={rank} boxes=1 cells=10 box_ids={rank}\n"
                f"LBM_PROFILE_DEVICE rank={rank} device_id=0 visible_devices={gpu} "
                "hardware=host|model\n"
                + record(0, rank, 10)
                + f" d2h_ms={gpu + 1} h2d_ms=1"
                for rank, gpu in enumerate(order)
            )

        first = placement([0, 1])
        second = placement([1, 0])
        original, swapped = compare_staging(first, second, 2)["1"]
        self.assertEqual((original["rank"], swapped["rank"]), (1, 0))
        self.assertEqual(original["d2h_ms"], swapped["d2h_ms"])
        for invalid in (
            first,
            placement([1, 1]),
            placement([2, 0]),
            second.replace("box_ids=1", "box_ids=0"),
            second.replace("box_ids=0", "box_ids=2"),
            second.replace("cells=10", "cells=20"),
            second.replace("send_bytes=0 recv_bytes=0", "send_bytes=4 recv_bytes=4"),
            second.replace("host|", "other|", 1),
            second.replace("visible_devices=0", "visible_devices=0,1"),
            second.replace("visible_devices=0", "visible_devices=unset"),
            second.replace("LBM_PROFILE_DEVICE rank=1", "LBM_PROFILE_DEVICE rank=0"),
            second.replace("CASE_MAPPING rank=0", "CASE_MAPPING rank=1"),
            second.replace("LBM_PROFILE_DEVICE rank=0", "missing"),
        ):
            with self.subTest(log=invalid), self.assertRaises(ValueError):
                compare_staging(first, invalid, 2)

    def test_interleaved_nodes(self):
        log = "\n".join(
            f"LBM_PROFILE_DEVICE rank={rank} device_id=0 visible_devices={rank // 2} "
            f"hardware=node{rank % 2}|model"
            for rank in (3, 1, 2, 0)
        )
        self.assertEqual(
            profile_nodes(log, 4, 2),
            {
                "node0": {"0": 0, "1": 2},
                "node1": {"0": 1, "1": 3},
            },
        )
        with self.assertRaisesRegex(ValueError, "observed 2"):
            profile_nodes(log, 4, 3)
        with self.assertRaisesRegex(ValueError, "distinct visible GPU"):
            profile_nodes(log.replace("visible_devices=1", "visible_devices=0"), 4, 2)

    def test_invalid_window(self):
        row = record(0, 0, 100)
        for invalid in (
            "",
            row + "\n" + row,
            row.replace("sample_d2h_bytes=0", "sample_d2h_bytes=152"),
            row.replace("sample_h2d_bytes=0", "sample_h2d_bytes=152"),
            row.replace("parent_send_bytes=0", "parent_send_bytes=4"),
            row.replace("parent_recv_messages=0", "parent_recv_messages=1"),
            row.replace("interface_send_bytes=0", "interface_send_bytes=4"),
            row.replace("interface_recv_messages=0", "interface_recv_messages=1"),
            row.replace("steps=20", "steps=49"),
            row.replace("send_bytes=0", "send_bytes=4", 1),
            row.replace("level_s=0.25", "level_s=nan"),
        ):
            with self.subTest(log=invalid), self.assertRaises(ValueError):
                summarize(invalid, 1, 1)
