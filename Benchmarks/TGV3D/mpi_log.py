"""Shared MPI teardown checks for live benchmark runs and log replay."""


def check_mpi_exit(log):
    # A complete solver report can precede an error during MPI teardown.
    for message in (
        "exiting improperly",
        "TERMINATED WITHOUT SYNC",
        "finwait timeout fired",
    ):
        if message in log:
            raise ValueError(f"Abnormal MPI exit: {message}")
