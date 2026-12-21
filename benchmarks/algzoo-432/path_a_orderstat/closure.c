// The only recurrent objects are gap coefficient matrices and residual
// covariances.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

enum { MAP, COV, PROJ, NORMAL, PRICE, MARGIN, SUM };
typedef struct {
  const double (*cdf)[14], (*ex)[10], (*gl)[2];
  int q, mode;
  int64_t *cost;
} Rule;
typedef double Row[10];
typedef double Mat[16][16];

static inline void axpy(double *dst, const double *src, double w, int n) {
#if defined(__aarch64__) || defined(_M_ARM64)
  for (int j = 0; j < n; j += 2)
    vst1q_f64(dst + j, vfmaq_n_f64(vld1q_f64(dst + j), vld1q_f64(src + j), w));
#else
  for (int j = 0; j < n; j++)
    dst[j] = fma(src[j], w, dst[j]);
#endif
}
static inline double dot(const double *a, const double *b, int n) {
  double s = a[0] * b[0];
  for (int i = 1; i < n; i++)
    s += a[i] * b[i];
  return s;
}

// Same Phi grid and degree as the benchmark; differentiate for phi.
static double normal(Rule r, double a, double *pdf) {
  if (a <= -9 || a >= 9) {
    *pdf = 0;
    return a > 0;
  }
  const double *c = r.cdf[(int)(4 * a + 36.5)];
  double u = a - c[0], p = c[13], f = 0;
  for (int i = 12; i >= 1; i--) {
    f = f * u + p;
    p = p * u + c[i];
  }
  r.cost[NORMAL] += 51;
  *pdf = f;
  return p;
}
static double decay(Rule r, double z) {
  if (z >= 40)
    return 0;
  const double *c = r.ex[(int)(8 * z + .5)];
  double u = c[0] - z, v = c[9];
  for (int j = 8; j >= 1; j--)
    v = v * u + c[j];
  r.cost[PRICE] += 19;
  return v;
}

// Price twice integrated: remove the linear Hermite term. t=rho*u.
// Cov(innovation_i,innovation_j)/(sd_i sd_j) = integral_0^rho (rho-t)
// phi2(a,b;t) dt.
static double price(Rule r, double a, double b, double rho) {
  rho = fmax(-1, fmin(1, rho));
  double sum = 0, bb = b * b;
  for (int j = 0; j < r.q; j++) {
    double t = rho * r.gl[j][0], v = 1 - t * t, h = a - t * b;
    double e = decay(r, .5 * (h * h / v + bb));
    sum += r.gl[j][1] * e / sqrt(v);
  }
  r.cost[PRICE] += 3 + 13 * r.q;
  return rho * rho * sum;
}

// S = |g|.D (or sum D for the ablation). Under S^2-tilting,
// z/S has mean <z,S>/<S,S> and residual RMS sd/||S||.
// Keep p*g + phi*sd/||S||*|g|, propagate the orthogonal remainder separately.
static void rectify(Rule r, int d, Row *g, Mat R, const Row *G) {
  const Row *C = G + 1;
  Row e[16] = {0};
  double p[16], sd[16] = {0}, alpha[16];
  for (int i = 0; i < d; i++) {
    Row s = {0}, anchor;
    int pos = 0, neg = 0;
    for (int j = 0; j < 10; j++) {
      pos |= g[i][j] > 0;
      neg |= g[i][j] < 0;
    }
    // For a one-sign row, |E z| <= ||S||. A nine-sigma gate is saturated.
    int fixed = 0;
    if ((!neg || !pos) && r.mode != 1 && R[i][i] > 0) {
      double mu = dot(g[i], G[0], 10);
      fixed = mu * mu >= 81 * R[i][i];
      r.cost[PROJ] += 21;
    }
    if ((!neg || !pos) && (R[i][i] <= 0 || fixed)) {
      p[i] = pos;
      if (!pos)
        memset(g[i], 0, sizeof(Row));
      continue;
    }
    if (r.mode == 1 || (!pos && !neg)) {
      for (int j = 0; j < 10; j++) {
        anchor[j] = 1;
        axpy(e[i], C[j], g[i][j], 10);
        axpy(s, C[j], anchor[j], 10);
      }
      r.cost[PROJ] += 400;
    } else {
      // Accumulate positive and negative parts once, exploiting triangular C.
      for (int j = 0; j < 10; j++) {
        double w = g[i][j];
        anchor[j] = fabs(w);
        if (w == 0)
          continue;
        double *out = w > 0 ? e[i] : s;
        for (int l = 0; l <= j; l++)
          out[l] += w * C[j][l];
        r.cost[PROJ] += 2 * (j + 1);
      }
      for (int j = 0; j < 10; j++) {
        double a = e[i][j], b = s[j];
        e[i][j] = a + b;
        s[j] = a - b;
      }
      r.cost[PROJ] += 30;
    }
    double ss = dot(s, s, 10), a = dot(s, e[i], 10) / ss;
    for (int j = 0; j < 10; j++)
      e[i][j] -= a * s[j];
    sd[i] = sqrt(fmax(0, dot(e[i], e[i], 10) + R[i][i]));
    double scale = sqrt(ss);
    r.cost[PROJ] += 38 + 1 + 20 + 19 + 3;
    if (sd[i] == 0) {
      p[i] = a > 0;
      if (!p[i])
        memset(g[i], 0, sizeof(Row));
      continue;
    }
    alpha[i] = a * scale / sd[i];
    double f;
    p[i] = normal(r, alpha[i], &f);
    r.cost[PROJ] += 2;
    if (f == 0) {
      sd[i] = 0;
      if (!p[i])
        memset(g[i], 0, sizeof(Row));
      continue;
    }
    double shift = f * sd[i] / scale;
    for (int j = 0; j < 10; j++)
      g[i][j] = p[i] * g[i][j] + shift * anchor[j];
    r.cost[PROJ] += 32;
    // Var of standardized innovation, using the smaller tail for stability.
    double t = -fabs(alpha[i]), u = alpha[i] > 0 ? 1 - p[i] : p[i],
           m = t * u + f;
    double v = fmax(0, (1 + t * t) * u + t * f - m * m - u * u);
    R[i][i] = p[i] * p[i] * R[i][i] + sd[i] * sd[i] * v;
    r.cost[PROJ] += 2 + (alpha[i] > 0) + 2 + 9 + 5;
  }
  for (int i = 0; i < d; i++) {
    if (sd[i] == 0 && p[i] == 0)
      R[i][i] = 0;
    for (int j = 0; j < i; j++) {
      double v = p[i] * p[j] * R[i][j];
      r.cost[PROJ] += 2;
      if (sd[i] && sd[j]) {
        double b = sd[i] * sd[j], rho = (dot(e[i], e[j], 10) + R[i][j]) / b;
        v += b * price(r, alpha[i], alpha[j], rho);
        r.cost[PROJ] += 24;
      }
      R[i][j] = R[j][i] = v;
    }
  }
}

// Sequential moment matching of margin > 0 halfspaces, least likely first.
static double win(Rule r, int d, int target, Row *U, Mat R, const Row *G,
                  const double *wo) {
  Mat w = {0}, tmp = {0}, V;
  Row e[9] = {0}, m;
  int64_t *cost = r.cost + MARGIN;
  for (int i = 0; i < 9; i++) {
    Row g = {0}, s;
    for (int j = 0; j < d; j++) {
      w[i][j] = wo[target * d + j] - wo[(i + (i >= target)) * d + j];
      axpy(g, U[j], w[i][j], 10);
      axpy(tmp[i], R[j], w[i][j], d);
    }
    *cost += d * (1 + 20 + 2 * d);
    for (int j = 0; j < 10; j++)
      s[j] = fabs(g[j]);
    m[i] = dot(g, G[0], 10);
    double b = dot(s, G[0], 10);
    *cost += 48;
    if (r.mode == 2) {
      for (int j = 0; j < 10; j++)
        axpy(e[i], G[j + 1], g[j], 10);
      *cost += 200;
    } else {
      // Geometric balance of expected positive and negative margin parts.
      double P = sqrt(fmax(0, b + m[i])), N = sqrt(fmax(0, b - m[i]));
      double den = P + N;
      double a = (P - N) / (den > 0 ? den : 1);
      for (int j = 0; j < 10; j++)
        axpy(e[i], G[j + 1], g[j] - a * s[j], 10);
      *cost += 227;
    }
    for (int j = 0; j <= i; j++) {
      double v = dot(tmp[i], w[j], d) + dot(e[i], e[j], 10);
      if (r.mode == 2) {
        v -= m[i] * m[j];
        *cost += 2;
      }
      V[i][j] = V[j][i] = v;
      *cost += 2 * d + 19;
    }
  }
  double prob = 1;
  int used[9] = {0};
  for (int step = 0; step < 9; step++) {
    int k = -1;
    double z = INFINITY, sd = 0;
    for (int i = 0; i < 9; i++)
      if (!used[i]) {
        if (V[i][i] <= 0 && m[i] <= 0)
          return 0;
        double s = sqrt(fmax(V[i][i], 1e-28)), a = m[i] / s;
        *cost += 2;
        if (k < 0 || a < z) {
          z = a;
          k = i;
          sd = s;
        }
      }
    used[k] = 1;
    double pdf, p = normal(r, z, &pdf);
    if (p <= 0)
      return 0;
    if (z >= 9)
      break;
    prob *= p;
    double h = pdf / p, u = h / sd, v = u * (z + h) / sd;
    *cost += 6;
    for (int i = 0; i < 9; i++)
      if (!used[i]) {
        m[i] += u * V[i][k];
        *cost += 2;
        for (int j = 0; j <= i; j++)
          if (!used[j]) {
            V[j][i] = V[i][j] = V[i][j] - v * V[i][k] * V[j][k];
            *cost += 3;
          }
      }
  }
  return prob;
}

double estimate(int d, int n, int q, int mode, const int (*cells)[12],
                const double *mass, const Row (*tables)[11],
                const double (*cdf)[14], const double (*ex)[10],
                const double (*gl)[2], const double *wi, const double *wh,
                const double *wo, int64_t *cost) {
  Rule r = {cdf, ex, gl, q, mode, cost};
  double total = 0;
  for (uint32_t idx = 0; idx < (uint32_t)n; idx++) {
    int l = (int)idx, k = cells[l][0];
    const Row *G = tables[k];
    Row U[16] = {0};
    Mat R = {0};
    for (int t = 0; t < 10; t++) {
      Row g[16] = {0};
      Mat tmp = {0};
      if (t) {
        int active[16], nactive = 0;
        for (int j = 0; j < d; j++) {
          int uncertain = 0;
          for (int l = 0; l < 10; l += 2) {
            if (U[j][l] == 0 && U[j][l + 1] == 0)
              continue;
            for (int i = 0; i < d; i++)
              axpy(g[i] + l, U[j] + l, wh[i * d + j], 2);
            cost[MAP] += 4 * d;
          }
          for (int l = 0; l < d; l++)
            uncertain |= R[j][l] != 0;
          if (uncertain)
            active[nactive++] = j;
        }
        if (nactive) {
          for (int i = 0; i < d; i++) {
            for (int h = 0; h < nactive; h++) {
              int j = active[h];
              for (int l = 0; l < nactive; l++)
                tmp[i][l] += wh[i * d + j] * R[j][active[l]];
            }
          }
          for (int i = 0; i < d; i++)
            for (int j = 0; j <= i; j++) {
              double s = 0;
              for (int h = 0; h < nactive; h++)
                s += tmp[i][h] * wh[j * d + active[h]];
              R[i][j] = R[j][i] = s;
            }
          cost[COV] += 2 * d * nactive * nactive + d * (d + 1) * nactive;
        }
      }
      // Rank h represents a symbolic sum of ascending spacings, not a value.
      int h = cells[l][2 + t];
      for (int i = 0; i < d; i++) {
        if (h < k)
          for (int j = 0; j < k - h; j++)
            g[i][j] += wi[i];
        else
          for (int j = k; j <= h; j++)
            g[i][j] -= wi[i];
      }
      cost[MAP] += d * (h < k ? k - h : h - k + 1);
      rectify(r, d, g, R, G);
      memcpy(U, g, sizeof U);
    }
    total += mass[l] * win(r, d, cells[l][1], U, R, G, wo);
    cost[SUM] += 2;
  }
  return total;
}
