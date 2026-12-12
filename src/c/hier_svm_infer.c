/* Portable C99 single-sample forward pass for Peter's Robust Hierarchical SVM.
 * Compile with portable flags (no -march=native):
 *   gcc -O3 -shared -fPIC src/c/hier_svm_infer.c -o src/c/hier_svm_infer.so -lm
 */
#include <math.h>
#include <stddef.h>

static inline double clip5(double v) {
    if (v < -5.0) return -5.0;
    if (v > 5.0) return 5.0;
    return v;
}

static inline double log_sig(double v, double eps) {
    double s = 1.0 + v;
    return log(s > eps ? s : eps);
}

int predict_hier_svm_one(
    const double *x561,
    const int *feat_idx,       /* length 310 */
    const int *gate_cols,      /* length 9 */
    double log_eps,
    /* gate stage: d=9, n_out=3 */
    const double *g_center, const double *g_scale, const double *g_weight,
    const double *g_sv, const double *g_coef, const double *g_bias,
    const int *g_labels, int g_nsv,
    /* movement stage: d=313 (310 + 3), n_out=3 */
    const double *m_center, const double *m_scale, const double *m_weight,
    const double *m_sv, const double *m_coef, const double *m_bias,
    const int *m_labels, int m_nsv,
    /* posture stage: d=313 (310 + 3), n_out=1 (binary) */
    const double *p_center, const double *p_scale, const double *p_weight,
    const double *p_sv, const double *p_coef, const double *p_bias,
    const int *p_labels, int p_nsv
) {
    double x310[310];
    for (int j = 0; j < 310; ++j) {
        x310[j] = x561[feat_idx[j]];
    }

    /* Stage 1: Gate (9 features -> 3 groups: 0=movement, 3=posture, 5=laying) */
    double zg[9];
    for (int j = 0; j < 9; ++j) {
        double ls = log_sig(x310[gate_cols[j]], log_eps);
        zg[j] = clip5((ls - g_center[j]) / g_scale[j]) * g_weight[j];
    }
    double g_scores[3] = {g_bias[0], g_bias[1], g_bias[2]};
    for (int i = 0; i < g_nsv; ++i) {
        const double *sv = g_sv + (size_t)i * 9;
        double d2 = 0.0;
        for (int j = 0; j < 9; ++j) {
            double diff = sv[j] - zg[j];
            d2 += diff * diff;
        }
        double k = exp(-d2);
        const double *c = g_coef + (size_t)i * 3;
        g_scores[0] += k * c[0];
        g_scores[1] += k * c[1];
        g_scores[2] += k * c[2];
    }
    int g_best = 0;
    if (g_scores[1] > g_scores[g_best]) g_best = 1;
    if (g_scores[2] > g_scores[g_best]) g_best = 2;
    int group = g_labels[g_best];

    if (group == 0) {
        /* Stage 2A: Movement (310 log-embedded + 3 orientation * 4.0) */
        double em[313];
        for (int j = 0; j < 310; ++j) {
            double ls = log_sig(x310[j], log_eps);
            em[j] = clip5((ls - m_center[j]) / m_scale[j]) * m_weight[j];
        }
        em[310] = 4.0 * x310[307];
        em[311] = 4.0 * x310[308];
        em[312] = 4.0 * x310[309];

        double m_scores[3] = {m_bias[0], m_bias[1], m_bias[2]};
        for (int i = 0; i < m_nsv; ++i) {
            const double *sv = m_sv + (size_t)i * 313;
            double d2 = 0.0;
            for (int j = 0; j < 313; ++j) {
                double diff = sv[j] - em[j];
                d2 += diff * diff;
            }
            double k = exp(-d2);
            const double *c = m_coef + (size_t)i * 3;
            m_scores[0] += k * c[0];
            m_scores[1] += k * c[1];
            m_scores[2] += k * c[2];
        }
        int m_best = 0;
        if (m_scores[1] > m_scores[m_best]) m_best = 1;
        if (m_scores[2] > m_scores[m_best]) m_best = 2;
        return m_labels[m_best];
    }

    if (group == 3) {
        /* Stage 2B: Posture (310 log-embedded + 3 orientation, multi-scale kernel) */
        double ep[313];
        for (int j = 0; j < 310; ++j) {
            double ls = log_sig(x310[j], log_eps);
            ep[j] = clip5((ls - p_center[j]) / p_scale[j]) * p_weight[j];
        }
        ep[310] = x310[307];
        ep[311] = x310[308];
        ep[312] = x310[309];

        const double inv_s1 = 1.0 / (0.025 * 0.025);
        const double inv_s2 = 1.0 / (0.08 * 0.08);
        double score = p_bias[0];
        for (int i = 0; i < p_nsv; ++i) {
            const double *sv = p_sv + (size_t)i * 313;
            double sig_d2 = 0.0;
            for (int j = 0; j < 310; ++j) {
                double diff = sv[j] - ep[j];
                sig_d2 += diff * diff;
            }
            double ang_d2 = 0.0;
            for (int j = 310; j < 313; ++j) {
                double diff = sv[j] - ep[j];
                ang_d2 += diff * diff;
            }
            double sig = exp(-sig_d2);
            double ori = 0.5 * (exp(-ang_d2 * inv_s1) + exp(-ang_d2 * inv_s2));
            double k = sig + 0.2 * ori * (1.0 + sig);
            score += k * p_coef[i];
        }
        return p_labels[score > 0.0 ? 1 : 0];
    }

    return group;
}
