/*
 * policykf_model.c -- CV model constructor (matches policykf.datagen.model.trackset)
 */
#include "policykf_model.h"

void cv_model_trackset(cv_model_t *m, real_t q, real_t r, real_t T)
{
    int i, j;
    real_t q11 = T * T * T / 3, q12 = T * T / 2, q22 = T;

    for (i = 0; i < 4; i++) {
        for (j = 0; j < 4; j++) {
            m->F[i][j] = (i == j) ? (real_t)1 : (real_t)0;
            m->Q[i][j] = 0;
            m->P0[i][j] = 0;
        }
        m->x0[i] = 0;
    }
    /* F = [I T·I; 0 I] */
    m->F[0][2] = T;
    m->F[1][3] = T;

    /* H = [I 0] */
    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++)
            m->H[i][j] = (i == j) ? (real_t)1 : (real_t)0;

    /* Q0 = q·[T³/3·I, T²/2·I; T²/2·I, T·I] */
    for (i = 0; i < 2; i++) {
        m->Q[i][i] = q * q11;
        m->Q[i][i + 2] = q * q12;
        m->Q[i + 2][i] = q * q12;
        m->Q[i + 2][i + 2] = q * q22;
    }

    /* R0 = r·I */
    m->R[0][0] = r;
    m->R[0][1] = 0;
    m->R[1][0] = 0;
    m->R[1][1] = r;

    /* P0 = diag(1e4, 1e4, 100, 100) */
    m->P0[0][0] = (real_t)1e4;
    m->P0[1][1] = (real_t)1e4;
    m->P0[2][2] = (real_t)100;
    m->P0[3][3] = (real_t)100;
}
