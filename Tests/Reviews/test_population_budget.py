"""Exercise T81's staging accounting without a GPU or solver binary."""

import unittest

from Tests.Core.T81_population_budget import check_staging


def plan(sent, received=None):
    # Only the numerator counts the compact AA messages.
    return {
        "rank0_send_values": f"{sent}/{sent * 2}",
        "rank0_recv_values": f"{sent if received is None else received}/{sent * 2}",
    }


def storage(device, pinned, *, rank=0, level=0, **extra):
    return {
        "rank": rank,
        "level": level,
        "halo_device_bytes": device,
        "halo_pinned_bytes": pinned,
        "interface_device_buffer_bytes": 0,
        "interface_pinned_buffer_bytes": 0,
        **extra,
    }


class PopulationBudget(unittest.TestCase):
    def test_single_level_uses_exact_plan(self):
        check_staging([storage(32, 64)], [plan(8)], 2, 1)
        for row in (storage(32, 60), storage(28, 56), storage(36, 72)):
            with self.subTest(row=row), self.assertRaises(AssertionError):
                check_staging([row], [plan(8)], 2, 1)

    def test_asymmetric_shared_staging(self):
        # Two-rank RefinedTGV. The smaller direction still covers 10240 floats.
        halos = [plan(10240), plan(4992)]
        for rank in (0, 1):
            rows = [
                storage(102592, 143552, rank=rank),
                storage(0, 0, rank=rank, level=1),
            ]
            check_staging(rows, halos, 2, 2)

    def test_missing_or_duplicate_storage(self):
        for row in (
            storage(0, 0),
            storage(32, 64, level=1),
            storage(32, 64, interface_device_buffer_bytes=4),
            storage(32, 64, interface_pinned_buffer_bytes=4),
            storage(40, 68, rank=1),  # Valid ratio, but only 28 bytes for 8 floats.
            storage(40, 36),
            storage(40, 84),
            storage(39, 72),
            storage(40, 73),
        ):
            with self.subTest(row=row), self.assertRaises(AssertionError):
                check_staging([row], [plan(4), plan(8)], 2, 2)

    def test_no_remote_traffic(self):
        for ranks in (1, 2):
            check_staging([storage(0, 0)], [plan(0), plan(0)], ranks, 2)
        with self.assertRaises(AssertionError):
            check_staging([storage(4, 8)], [plan(0), plan(0)], 1, 2)

    def test_invalid_halo_plan(self):
        for halos in ([plan(8)], [plan(8), plan(8, 4)]):
            with self.subTest(halos=halos), self.assertRaises(AssertionError):
                check_staging([storage(32, 64)], halos, 2, 2)
