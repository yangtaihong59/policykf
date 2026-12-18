/*
 * bench.c -- Single-threaded, B=1, full-trajectory per-step timing benchmark
 *
 * Usage: bench <input.bin> <METHOD> [--par a,b,...] [--warmup W] [--warmup-ms ms] [--repeat R]
 *              [--traj i] [--header] [--tag text]
 *   METHOD: KF | GPB | AORKF | SSMKF-S | SWRKF | ASTF | RSTKF (for GPB use --par Kp,Kk,L for GPB1/R-prior)
 *           | PolicyKF (--weights file exported by tools/export_weights.py)
 * Per trajectory: workspace is allocated once outside timing; runs warmup (at least W runs and
 * >= warmup-ms elapsed, default 2 runs / 300 ms so CPU clocks stabilize even on short trajectories),
 * then R timed runs, each = init + T steps, recording monotonic durations separately for init and
 * T steps; outputs median of (T-step duration / T) in ns/step.
 * Input binary (little-endian): char magic[8]="PKFBIN01" (legacy "LRKFBIN1" accepted); int32 n; per track char name[64]; int32 T;
 * double model[64] (F16 H8 Q16 R4 P0 16 x0 4); double z[T][2].
 */
#define _XOPEN_SOURCE 600          /* clock_gettime, getrusage */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>
#include "policykf_dispatch.h"

#ifndef BENCH_BUILD
#define BENCH_BUILD "unknown"
#endif

#ifdef POLICYKF_MAC_COUNT
unsigned long long policykf_mac_counter = 0;
#endif

typedef struct {
    char name[65];
    int T;
    double model[FILT_MODEL_LEN];
    double *z;
} traj_t;

static real_t cap = 0;  /* bench CLI only; the library itself has no mutable global state */

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static traj_t *read_input(const char *path, int *n_out)
{
    FILE *fp = fopen(path, "rb");
    char magic[8];
    int n, i;
    traj_t *tr;
    if (fp == 0)
        return 0;
    if (fread(magic, 1, 8, fp) != 8 ||
        (memcmp(magic, "PKFBIN01", 8) != 0 && memcmp(magic, "LRKFBIN1", 8) != 0) ||
        fread(&n, sizeof(int), 1, fp) != 1 || n <= 0) {
        fclose(fp);
        return 0;
    }
    tr = (traj_t *)calloc((size_t)n, sizeof(traj_t));
    for (i = 0; i < n; i++) {
        if (fread(tr[i].name, 1, 64, fp) != 64 || fread(&tr[i].T, sizeof(int), 1, fp) != 1 ||
            fread(tr[i].model, sizeof(double), FILT_MODEL_LEN, fp) != FILT_MODEL_LEN) {
            fclose(fp);
            return 0;
        }
        tr[i].name[64] = 0;
        tr[i].z = (double *)malloc(sizeof(double) * 2 * (size_t)tr[i].T);
        if (fread(tr[i].z, sizeof(double), 2 * (size_t)tr[i].T, fp) != 2 * (size_t)tr[i].T) {
            fclose(fp);
            return 0;
        }
    }
    fclose(fp);
    *n_out = n;
    return tr;
}

/* Run one full trajectory: init + T steps; returns T-step time (ns), writes init time to *init_ns */
static double run_once(filt_t *f, const real_t (*z)[2], int T, double *init_ns)
{
    double t0, t1, t2;
    int t;
    t0 = now_ns();
    filt_init(f);
    t1 = now_ns();
    switch (f->method) {
    case M_KF:
        for (t = 0; t < T; t++)
            kf_step(&f->st.kf, z[t], f->work);
        break;
    case M_GPB:
        for (t = 0; t < T; t++)
            gpb_step(&f->st.gpb, z[t], f->work);
        break;
    case M_AORKF:
        for (t = 0; t < T; t++)
            aorkf_step(&f->st.aorkf, z[t], f->work);
        break;
    case M_SSMKF_S:
        for (t = 0; t < T; t++)
            ssmkf_s_step(&f->st.ssmkf, z[t], f->work);
        break;
    case M_SWRKF:
        for (t = 0; t < T; t++)
            swrkf_step(&f->st.swrkf, z[t], f->work);
        break;
    case M_ASTF:
        for (t = 0; t < T; t++)
            astf_step(&f->st.astf, z[t], f->work);
        break;
    case M_POLICYKF:
        if (cap > 0) {
            for (t = 0; t < T; t++)
                if (policykf_step_guard(&f->st.policykf, z[t], f->work, cap) != POLICYKF_OK)
                    exit(2);
        } else {
            for (t = 0; t < T; t++)
                policykf_step(&f->st.policykf, z[t], f->work);
        }
        break;
    default:
        for (t = 0; t < T; t++)
            rstkf_step(&f->st.rstkf, z[t], f->work);
        break;
    }
    t2 = now_ns();
    *init_ns = t1 - t0;
    return t2 - t1;
}

int main(int argc, char **argv)
{
    const char *path, *mname, *tag = "";
    unsigned char *wblob = 0;
    size_t wblob_n = 0;
    double par[16];
    int npar = 0, warm = 2, rep = 7, only = -1, header = 0, method, n, i, r, t;
    double warm_ms = 300;
    traj_t *tr;

    if (argc < 3) {
        fprintf(stderr, "usage: %s input.bin METHOD [--par a,b] [--weights f] [--warmup W] "
                        "[--repeat R] [--traj i] [--header] [--tag s] [--influence-cap c]\n", argv[0]);
        return 2;
    }
    path = argv[1];
    mname = argv[2];
    for (i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
            FILE *wf = fopen(argv[++i], "rb");
            long nb;
            if (wf == 0 || fseek(wf, 0, SEEK_END) != 0 || (nb = ftell(wf)) <= 0) {
                fprintf(stderr, "cannot read weights %s\n", argv[i]);
                return 2;
            }
            rewind(wf);
            wblob = (unsigned char *)malloc((size_t)nb);
            if (fread(wblob, 1, (size_t)nb, wf) != (size_t)nb) {
                fprintf(stderr, "short read %s\n", argv[i]);
                return 2;
            }
            wblob_n = (size_t)nb;
            fclose(wf);
        } else if (strcmp(argv[i], "--par") == 0 && i + 1 < argc) {
            char *s = argv[++i], *e;
            while (*s && npar < 16) {
                par[npar++] = strtod(s, &e);
                s = (*e == ',') ? e + 1 : e;
            }
        } else if (strcmp(argv[i], "--influence-cap") == 0 && i + 1 < argc) {
            char *end;
            double value = strtod(argv[++i], &end);
            cap = (real_t)value;
            if (*end != '\0' || !isfinite(cap) || cap <= 0 ||
                !isfinite(cap * cap) || cap * cap <= 0) {
                fprintf(stderr, "invalid --influence-cap\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warm = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--warmup-ms") == 0 && i + 1 < argc) {
            warm_ms = atof(argv[++i]);
        } else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            rep = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--traj") == 0 && i + 1 < argc) {
            only = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--header") == 0) {
            header = 1;
        } else if (strcmp(argv[i], "--tag") == 0 && i + 1 < argc) {
            tag = argv[++i];
        }
    }
    method = filt_method(mname);
    if (method < 0) {
        fprintf(stderr, "unknown method %s\n", mname);
        return 2;
    }
    if (cap > 0 && method != M_POLICYKF) {
        fprintf(stderr, "--influence-cap requires PolicyKF\n");
        return 2;
    }
    tr = read_input(path, &n);
    if (tr == 0) {
        fprintf(stderr, "cannot read %s\n", path);
        return 2;
    }
    if (header)
        printf("build,method,tag,par,traj,T,real_bytes,warmup,repeat,ns_per_step_median,"
               "ns_per_step_min,ns_per_step_max,init_ns_median,work_bytes,diag0_mean,diag1_mean,"
               "diag2_mean,diag3_last,macs_per_step,x_final0,nvcsw,nivcsw,warmup_runs_done,runs_ns_per_step\n");

    for (i = 0; i < n; i++) {
        filt_t f;
        real_t (*z)[2];
        double *steps, *inits, d[FILT_NDIAG], dsum[FILT_NDIAG] = {0, 0, 0, 0}, x[4], P[16];
        double macs = 0;
        int n_warm_done = 0;
        struct rusage ru0, ru1;
        char parstr[256] = "";
        int k;
        if (only >= 0 && i != only)
            continue;
        if ((method == M_POLICYKF ? filt_setup_policykf(&f, tr[i].model, wblob, wblob_n)
                              : filt_setup(&f, method, npar ? par : 0, npar, tr[i].model, 0, 0)) != 0) {
            fprintf(stderr, "setup failed\n");
            return 3;
        }
        z = (real_t (*)[2])malloc(sizeof(real_t) * 2 * (size_t)tr[i].T);
        for (t = 0; t < tr[i].T; t++) {
            z[t][0] = (real_t)tr[i].z[2 * t];
            z[t][1] = (real_t)tr[i].z[2 * t + 1];
        }
        for (k = 0; k < npar; k++) {
            char b[32];
            snprintf(b, sizeof b, "%s%.17g", k ? ";" : "", par[k]);
            strncat(parstr, b, sizeof parstr - strlen(parstr) - 1);
        }

        /* Diagnostics and instrumented MAC counting: run one separate pass outside timing */
        filt_init(&f);
#ifdef POLICYKF_MAC_COUNT
        policykf_mac_counter = 0;
#endif
        for (t = 0; t < tr[i].T; t++) {
            if (f.method == M_POLICYKF && cap > 0) {
                if (policykf_step_guard(&f.st.policykf, z[t], f.work, cap) != POLICYKF_OK)
                    exit(2);
            } else {
                filt_step(&f, z[t]);
            }
            filt_diag(&f, d);
            for (k = 0; k < 3; k++)
                dsum[k] += d[k];
        }
#ifdef POLICYKF_MAC_COUNT
        macs = (double)policykf_mac_counter / tr[i].T;
#endif
        dsum[3] = d[3];

        steps = (double *)malloc(sizeof(double) * (size_t)(warm + rep));
        inits = (double *)malloc(sizeof(double) * (size_t)(warm + rep));
        /* Warmup: at least warm runs and at least warm_ms milliseconds (stabilizes CPU clock on short tracks) */
        {
            double t_start = now_ns(), dummy;
            int nw = 0;
            while (nw < warm || now_ns() - t_start < warm_ms * 1e6) {
                double s = run_once(&f, (const real_t (*)[2])z, tr[i].T, &dummy) / tr[i].T;
                if (nw < warm)
                    steps[nw] = s, inits[nw] = dummy;
                nw++;
            }
            n_warm_done = nw;
        }
        getrusage(RUSAGE_SELF, &ru0);
        for (r = warm; r < warm + rep; r++)
            steps[r] = run_once(&f, (const real_t (*)[2])z, tr[i].T, &inits[r]) / tr[i].T;
        getrusage(RUSAGE_SELF, &ru1);
        filt_get(&f, x, P);

        printf("%s,%s,%s,%s,%s,%d,%d,%d,%d,", BENCH_BUILD, mname, tag, parstr, tr[i].name,
               tr[i].T, (int)sizeof(real_t), warm, rep);
        {
            double *s = (double *)malloc(sizeof(double) * (size_t)rep);
            double *q = (double *)malloc(sizeof(double) * (size_t)rep);
            memcpy(s, steps + warm, sizeof(double) * (size_t)rep);
            memcpy(q, inits + warm, sizeof(double) * (size_t)rep);
            qsort(s, (size_t)rep, sizeof(double), cmp_double);
            qsort(q, (size_t)rep, sizeof(double), cmp_double);
            printf("%.3f,%.3f,%.3f,%.1f,%zu,", (rep % 2) ? s[rep / 2] : 0.5 * (s[rep / 2 - 1] + s[rep / 2]),
                   s[0], s[rep - 1], (rep % 2) ? q[rep / 2] : 0.5 * (q[rep / 2 - 1] + q[rep / 2]),
                   f.work_bytes);
            free(s);
            free(q);
        }
        printf("%.6f,%.6f,%.6f,%.9g,%.1f,%.17g,%ld,%ld,%d,", dsum[0] / tr[i].T, dsum[1] / tr[i].T,
               dsum[2] / tr[i].T, dsum[3], macs, x[0], ru1.ru_nvcsw - ru0.ru_nvcsw,
               ru1.ru_nivcsw - ru0.ru_nivcsw, n_warm_done);
        for (r = 0; r < warm + rep; r++)
            printf("%s%.3f", r ? ";" : "", steps[r]);
        printf("\n");
        fflush(stdout);
        free(steps);
        free(inits);
        free(z);
        filt_free(&f);
    }
    return 0;
}
