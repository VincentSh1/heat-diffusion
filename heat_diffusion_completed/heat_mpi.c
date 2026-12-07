#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <errno.h>
#include "clockcycle.h"
#include "heat_cpu.h"
#include "heat_gpu.h"

static int rank, ranks;
static void die(const char *msg) {
    fprintf(stderr,"Rank %d: %s\n",rank,msg); MPI_Abort(MPI_COMM_WORLD,1); exit(1);
}
static void mpi_check(int rc,const char *call) {
    if(rc!=MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING]; int len=0;
        MPI_Error_string(rc,message,&len);
        fprintf(stderr,"Rank %d: %s: %.*s\n",rank,call,len,message);
        MPI_Abort(MPI_COMM_WORLD,1); exit(1);
    }
}
#define MPI_OK(x) mpi_check((x),#x)
#ifndef NO_CUDA
#define GPU_OK(x) do { if((x)!=0) die(gpu_error()); } while(0)
#else
#define GPU_OK(x) do { die("GPU mode is unavailable in CPU-only build"); } while(0)
#endif
static void *alloc(size_t n,size_t s) {
    if(n>SIZE_MAX/s) die("Allocation size overflow");
    void *p=calloc(n,s); if(!p) die("Allocation failed"); return p;
}
static long long parse(const char *s) {
    char *end; errno=0; long long v=strtoll(s,&end,10);
    if(errno || !*s || *end || v<=0) die("Invalid positive integer argument");
    return v;
}
static double max_time(double t) {
    double result=0; MPI_OK(MPI_Allreduce(&t,&result,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD)); return result;
}
static void exchange(float *top,float *bottom,const float *first,const float *last,int cols) {
    MPI_Request req[4]; int count=0;
    if(rank>0) {
        MPI_OK(MPI_Irecv(top,cols,MPI_FLOAT,rank-1,11,MPI_COMM_WORLD,&req[count++]));
        MPI_OK(MPI_Isend(first,cols,MPI_FLOAT,rank-1,12,MPI_COMM_WORLD,&req[count++]));
    } else memset(top,0,(size_t)cols*sizeof(float));
    if(rank<ranks-1) {
        MPI_OK(MPI_Irecv(bottom,cols,MPI_FLOAT,rank+1,12,MPI_COMM_WORLD,&req[count++]));
        MPI_OK(MPI_Isend(last,cols,MPI_FLOAT,rank+1,11,MPI_COMM_WORLD,&req[count++]));
    } else memset(bottom,0,(size_t)cols*sizeof(float));
    if(count) MPI_OK(MPI_Waitall(count,req,MPI_STATUSES_IGNORE));
}

/* Small debug cases: compare EVERY cell to a serial CPU run on rank 0. */
static double verify_serial(const float *local,int n,int cols,int64_t rows,int steps) {
    size_t total=(size_t)rows*cols;
    float *gathered=NULL,*a=NULL,*b=NULL; double err=0;
    if(total>16777216ULL) die("--check is limited to 16M cells; use small debug grids");
    if(rank==0) {
        gathered=alloc(total,sizeof(float));
        a=alloc(((size_t)rows+2)*cols,sizeof(float));
        b=alloc(((size_t)rows+2)*cols,sizeof(float));
        for(int64_t y=0;y<rows;++y) for(int x=0;x<cols;++x)
            a[(size_t)(y+1)*cols+x]=initial_value(y,x,rows,cols);
        for(int s=0;s<steps;++s) {
            cpu_step(a,b,(int)rows,cols,0,rows);
            float *tmp=a; a=b; b=tmp;
        }
    }
    MPI_OK(MPI_Gather(local,n*cols,MPI_FLOAT,gathered,n*cols,MPI_FLOAT,0,MPI_COMM_WORLD));
    if(rank==0) {
        for(size_t i=0;i<total;++i) {
            double diff=fabs((double)gathered[i]-a[i+cols]);
            if(!isfinite(diff)) err=INFINITY; else if(diff>err) err=diff;
        }
        free(gathered); free(a); free(b);
    }
    MPI_OK(MPI_Bcast(&err,1,MPI_DOUBLE,0,MPI_COMM_WORLD)); return err;
}

/* One shared file, native float data, contiguous row blocks, no rank-0 gathering. */
static int checkpoint(const char *path,const float *local,int count,MPI_Offset offset,
                      MPI_Offset bytes,double *write_sec,double *read_sec) {
    MPI_File fh; MPI_Status st; int got=0,ok=1;
    float *back=alloc((size_t)count,sizeof(float));
    MPI_OK(MPI_Barrier(MPI_COMM_WORLD)); uint64_t start=clock_now();
    MPI_OK(MPI_File_open(MPI_COMM_WORLD,(char*)path,MPI_MODE_WRONLY|MPI_MODE_CREATE|MPI_MODE_EXCL,MPI_INFO_NULL,&fh));
    MPI_OK(MPI_File_set_size(fh,bytes));
    MPI_OK(MPI_File_write_at_all(fh,offset,(void*)local,count,MPI_FLOAT,&st));
    MPI_OK(MPI_Get_count(&st,MPI_FLOAT,&got)); if(got!=count) ok=0;
    MPI_OK(MPI_File_sync(fh)); MPI_OK(MPI_File_close(&fh));
    *write_sec=max_time(elapsed(start));
    MPI_OK(MPI_Barrier(MPI_COMM_WORLD)); start=clock_now();
    MPI_OK(MPI_File_open(MPI_COMM_WORLD,(char*)path,MPI_MODE_RDONLY,MPI_INFO_NULL,&fh));
    MPI_OK(MPI_File_read_at_all(fh,offset,back,count,MPI_FLOAT,&st));
    MPI_OK(MPI_Get_count(&st,MPI_FLOAT,&got)); if(got!=count) ok=0;
    MPI_OK(MPI_File_close(&fh)); *read_sec=max_time(elapsed(start));
    if(memcmp(local,back,(size_t)count*sizeof(float))) ok=0;
    free(back);
    MPI_OK(MPI_Barrier(MPI_COMM_WORLD));
    if(rank==0) MPI_OK(MPI_File_delete((char*)path,MPI_INFO_NULL));
    MPI_OK(MPI_Barrier(MPI_COMM_WORLD));
    return ok;
}

int main(int argc,char **argv) {
    MPI_OK(MPI_Init(&argc,&argv));
    MPI_OK(MPI_Comm_rank(MPI_COMM_WORLD,&rank)); MPI_OK(MPI_Comm_size(MPI_COMM_WORLD,&ranks));
    if(argc<6 || argc>7 || (argc==7 && strcmp(argv[6],"--check"))) {
        if(rank==0) fprintf(stderr,"Usage: %s serial|cpu|gpu rows cols steps checkpoint_path|- [--check]\n",argv[0]);
        MPI_Finalize(); return 2;
    }
    int gpu=!strcmp(argv[1],"gpu"), serial=!strcmp(argv[1],"serial");
    if(!gpu && !serial && strcmp(argv[1],"cpu")) die("Unknown mode");
    if(serial && ranks!=1) die("serial mode requires one MPI rank");
    int64_t rows=parse(argv[2]); long long c=parse(argv[3]),s=parse(argv[4]);
    if(rows<3 || rows>INT_MAX-2 || c<3 || c>INT_MAX || s>INT_MAX || rows%ranks) die("Grid must be >=3x3; rows divisible by ranks");
    int cols=(int)c,steps=(int)s,n=(int)(rows/ranks);
    if((int64_t)n*cols>INT_MAX) die("Local cell count exceeds MPI int count");
    if((uint64_t)rows*(uint64_t)cols>INT64_MAX/sizeof(float)) die("File size overflow");
    if(argc==7 && (uint64_t)rows*cols>16777216ULL) die("--check grid too large");
    int64_t first=(int64_t)rank*n;
    size_t local_count=(size_t)n*cols, padded=((size_t)n+2)*cols;
    float *a=alloc(padded,sizeof(float)),*b=NULL;
    float *send_top=NULL,*send_bottom=NULL,*recv_top=NULL,*recv_bottom=NULL;
    for(int y=1;y<=n;++y) for(int x=0;x<cols;++x)
        a[(size_t)y*cols+x]=initial_value(first+y-1,x,rows,cols);
    double setup=0,compute=0,comm=0,transfer=0,download=0;
    if(gpu) {
        MPI_Comm localcomm; int device;
        MPI_OK(MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&localcomm));
        MPI_OK(MPI_Comm_rank(localcomm,&device)); MPI_OK(MPI_Comm_free(&localcomm));
        uint64_t t=clock_now(); GPU_OK(gpu_init(device,n,cols,a)); setup=elapsed(t);
        send_top=alloc(cols,sizeof(float)); send_bottom=alloc(cols,sizeof(float));
        recv_top=alloc(cols,sizeof(float)); recv_bottom=alloc(cols,sizeof(float));
        char name[MPI_MAX_PROCESSOR_NAME]; int len; MPI_OK(MPI_Get_processor_name(name,&len));
        printf("GPU_MAPPING rank=%d node=%s device=%d\n",rank,name,device); fflush(stdout);
    } else b=alloc(padded,sizeof(float));
    setup=max_time(setup);
    MPI_OK(MPI_Barrier(MPI_COMM_WORLD)); uint64_t begin=clock_now();
    for(int step=0;step<steps;++step) {
        uint64_t t;
        if(ranks>1) {
            if(gpu) {
                t=clock_now(); GPU_OK(gpu_edges(send_top,send_bottom)); transfer+=elapsed(t);
                t=clock_now(); exchange(recv_top,recv_bottom,send_top,send_bottom,cols); comm+=elapsed(t);
                t=clock_now(); GPU_OK(gpu_ghosts(recv_top,recv_bottom)); transfer+=elapsed(t);
            } else {
                t=clock_now(); exchange(a,a+((size_t)n+1)*cols,a+cols,a+(size_t)n*cols,cols); comm+=elapsed(t);
            }
        }
        t=clock_now();
        if(gpu) { GPU_OK(gpu_step(first,rows)); }
        else { cpu_step(a,b,n,cols,first,rows); float *tmp=a; a=b; b=tmp; }
        compute+=elapsed(t);
    }
    double local_loop=elapsed(begin);
    /* Use the phases on the slowest loop rank, not the sum of independent maxima. */
    struct { double value; int rank; } in={local_loop,rank},out;
    MPI_OK(MPI_Allreduce(&in,&out,1,MPI_DOUBLE_INT,MPI_MAXLOC,MPI_COMM_WORLD));
    double phases[3]={compute,comm,transfer};
    MPI_OK(MPI_Bcast(phases,3,MPI_DOUBLE,out.rank,MPI_COMM_WORLD));
    if(gpu) { uint64_t t=clock_now(); GPU_OK(gpu_download(a)); download=elapsed(t); }
    download=max_time(download);
    float *local=a+cols;
    double local_sum=0,local_sq=0,local_weight=0,maxerr=-1; int ok=1;
    for(size_t i=0;i<local_count;++i) {
        double v=local[i]; uint64_t j=(uint64_t)first*cols+i;
        if(!isfinite(v) || v<0 || v>100.001) ok=0;
        local_sum+=v; local_sq+=v*v; local_weight+=v*(1+(j%997));
    }
    double sums[3]={local_sum,local_sq,local_weight},global[3];
    MPI_OK(MPI_Allreduce(sums,global,3,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD));
    if(argc==7) { maxerr=verify_serial(local,n,cols,rows,steps); if(maxerr>1e-4 || !isfinite(maxerr)) ok=0; }
    double write_sec=0,read_sec=0;
    MPI_Offset bytes=(MPI_Offset)rows*cols*sizeof(float);
    if(strcmp(argv[5],"-")) {
        if(!checkpoint(argv[5],local,(int)local_count,(MPI_Offset)first*cols*sizeof(float),bytes,&write_sec,&read_sec)) ok=0;
    }
    int all_ok=0; MPI_OK(MPI_Allreduce(&ok,&all_ok,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD));
    double mib=(double)bytes/1048576.0;
    if(rank==0) {
        printf("Mode=%s ranks=%d grid=%lldx%d steps=%d cells=%lld\n",argv[1],ranks,(long long)rows,cols,steps,(long long)rows*cols);
        printf("Loop %.9f s; compute %.9f s; MPI halo %.9f s; GPU halo transfer %.9f s (slowest loop rank %d)\n",out.value,phases[0],phases[1],phases[2],out.rank);
        printf("GPU setup %.9f s; final download %.9f s; MPI I/O write %.9f s; read %.9f s\n",setup,download,write_sec,read_sec);
        printf("Sum=%.12g L2Squared=%.12g WeightedSum=%.12g serial_max_error=%.9g\n",global[0],global[1],global[2],maxerr);
        printf("RESULT,%s,%d,%lld,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.6f,%.6f,%.12g,%.12g,%.12g,%.9g,%s\n",
               argv[1],ranks,(long long)rows,cols,steps,out.value,phases[0],phases[1],phases[2],setup,download,write_sec,read_sec,
               write_sec>0?mib/write_sec:0,read_sec>0?mib/read_sec:0,global[0],global[1],global[2],maxerr,all_ok?"SUCCESS":"ERROR");
        puts(all_ok?"SUCCESS":"ERROR"); fflush(stdout);
    }
    if(gpu) { GPU_OK(gpu_destroy()); }
    free(a); free(b); free(send_top); free(send_bottom); free(recv_top); free(recv_bottom);
    MPI_OK(MPI_Finalize()); return all_ok?0:1;
}
