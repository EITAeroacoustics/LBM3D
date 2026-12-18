#include <mpi.h>
#include <stdio.h>
int MPI_Isend(const void* data, int n, MPI_Datatype type, int dest, int tag,
              MPI_Comm comm, MPI_Request* req) {
  int bytes, rank;
  PMPI_Type_size(type, &bytes);
  PMPI_Comm_rank(comm, &rank);
  fprintf(stderr, "EDGE_SEND %d %d %d %ld %.9f\n", rank, dest, tag,
          (long)n * bytes, PMPI_Wtime());
  return PMPI_Isend(data, n, type, dest, tag, comm, req);
}
