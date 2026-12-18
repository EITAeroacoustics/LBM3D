#include <mpi.h>
#include <stdio.h>
static int step,stage;
static double seconds[2];
static int calls[2];
int MPI_Isend(const void* data,int n,MPI_Datatype type,int dest,int tag,MPI_Comm comm,MPI_Request* req) {
  int bytes;
  PMPI_Type_size(type,&bytes);
  if ((long)n*bytes==292320){++step;stage=0;}
  else if((long)n*bytes==5040 || (long)n*bytes==23520) stage=1;
  return PMPI_Isend(data,n,type,dest,tag,comm,req);
}
static void record(double begin) {
  if(step>100 && step<=1000){seconds[stage]+=PMPI_Wtime()-begin;++calls[stage];}
}
int MPI_Wait(MPI_Request *r,MPI_Status *s){
  double begin=PMPI_Wtime();
  int code=PMPI_Wait(r,s);record(begin);return code;
}
int MPI_Waitall(int n,MPI_Request *r,MPI_Status *s){
  double begin=PMPI_Wtime();
  int code=PMPI_Waitall(n,r,s);record(begin);return code;
}
int MPI_Finalize(void){
  int rank;
  PMPI_Comm_rank(MPI_COMM_WORLD,&rank);
  fprintf(stderr,"WAITS %d %d %d %.9f %d %.9f\n",rank,step,calls[0],seconds[0],calls[1],seconds[1]);
  return PMPI_Finalize();
}
