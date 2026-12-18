/*
 * policykf_model.h -- Four-state constant-velocity (CV) tracking model
 *
 * State x = [px, py, vx, vy] (m, m, m/s, m/s), measurement z = [px, py] (m).
 * F/H/Q0/R0/P0 for in-family and out-of-family suites are supplied by input files;
 * cv_model_trackset matches policykf.datagen.model.trackset for direct C-side setup.
 */
#ifndef POLICYKF_MODEL_H
#define POLICYKF_MODEL_H

#include "policykf_real.h"

typedef struct {
    real_t F[4][4];     /* State transition matrix */
    real_t H[2][4];     /* Measurement matrix */
    real_t Q[4][4];     /* Nominal process noise covariance Q0 */
    real_t R[2][2];     /* Nominal measurement noise covariance R0 */
    real_t P0[4][4];    /* Initial estimation error covariance */
    real_t x0[4];       /* Initial estimate x0_hat */
} cv_model_t;

/* Matches policykf.datagen.model.trackset(q, r, T): Q0 = q*[T^3/3*I, T^2/2*I; T^2/2*I, T*I],
 * R0 = r*I, P0 = diag(1e4, 1e4, 100, 100); x0 (initial estimate) is zeroed for caller to fill. */
void cv_model_trackset(cv_model_t *m, real_t q, real_t r, real_t T);

#endif /* POLICYKF_MODEL_H */
