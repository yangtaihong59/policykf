/*
 * policykf_real.h -- Floating-point precision and math helpers
 *
 * Default real_t = double (FP64, primary build); define -DPOLICYKF_REAL_FLOAT at compile time
 * to switch to float (FP32, reference build). Only depends on <math.h>. In FP32 builds all
 * literal constants are cast to (real_t), and Makefile enforces -Wdouble-promotion -Werror to
 * prevent implicit promotion to double.
 */
#ifndef POLICYKF_REAL_H
#define POLICYKF_REAL_H

#include <math.h>

#ifdef POLICYKF_REAL_FLOAT
typedef float real_t;
#define real_sqrt  sqrtf
#define real_exp   expf
#define real_log   logf
#define real_fabs  fabsf
#define real_pow   powf
#define real_log1p log1pf
#define real_asinh asinhf
#else
typedef double real_t;
#define real_sqrt  sqrt
#define real_exp   exp
#define real_log   log
#define real_fabs  fabs
#define real_pow   pow
#define real_log1p log1p
#define real_asinh asinh
#endif

/*
 * Network precision net_t (PolicyKF network only, C2): defaults to real_t; with -DPOLICYKF_NET_FLOAT
 * the network uses float while KF stays in real_t, matching the PyTorch reference (KF FP64, net FP32).
 */
#if defined(POLICYKF_REAL_FLOAT) || defined(POLICYKF_NET_FLOAT)
typedef float net_t;
#define net_exp    expf
#define net_expm1  expm1f
#define net_tanh   tanhf
#define net_sqrt   sqrtf
#else
typedef double net_t;
#define net_exp    exp
#define net_expm1  expm1
#define net_tanh   tanh
#define net_sqrt   sqrt
#endif

#define REAL_INF      ((real_t)INFINITY)
#define REAL_NEG_INF  (-(real_t)INFINITY)
#define REAL_NAN      ((real_t)NAN)

/* Return codes: 0 ok; 1 output contains non-finite values (state is kept and propagated
 * as in the reference); negative values indicate configuration errors (returned only by init). */
#define POLICYKF_OK        0
#define POLICYKF_NONFINITE 1
#define POLICYKF_ECONFIG  (-1)

#endif /* POLICYKF_REAL_H */
