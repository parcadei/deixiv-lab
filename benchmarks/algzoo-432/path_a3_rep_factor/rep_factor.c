// Symbolic cone coefficients only. No input or prefix evaluator.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

enum {
  MAP,
  FACTOR,
  DIAG,
  PROJ,
  NORMAL,
  MARGIN,
  REFINE,
  SUM,
  NODES,
  MAPS,
  OPTIONS,
  SKIPS,
  FIXED
};
typedef double Row[5];
typedef struct {
  Row mu, C[5], incidence[10];
  double noise[10];
} Basis;
typedef struct {
  double U[5][16], L[6][16], v[16];
  int rank;
} State;
typedef struct {
  int d, m, rank, mode;
  double threshold;
  const double (*cdf)[5];
  int64_t *cost;
} Rule;
static void add(double *dst, const double *src, double w, int n) {
#if defined(__aarch64__) || defined(_M_ARM64)
  for (int i = 0; i < n; i += 2)
    vst1q_f64(dst + i, vfmaq_n_f64(vld1q_f64(dst + i), vld1q_f64(src + i), w));
#else
  for (int i = 0; i < n; i++)
    dst[i] = fma(src[i], w, dst[i]);
#endif
}
static double dot(const double *a, const double *b, int n) {
  double s = a[0] * b[0];
  for (int j = 1; j < n; j++)
    s += a[j] * b[j];
  return s;
}
static double normal(Rule r, double z, double *f, int stage) {
  // Cubic Taylor and its derivative at the nearest 1/128.
  if (z <= -5 || z >= 5) {
    *f = 0;
    return z > 0;
  }
  const double *c = r.cdf[(int)(128 * z + 1152.5)];
  double u = z - c[0];
  *f = c[2] + u * (2 * c[3] + u * (3 * c[4]));
  r.cost[stage] += 15;
  return c[1] + u * (c[2] + u * (c[3] + u * c[4]));
}
// Single common innovation before transport. Preserve the diagonal even when
// merging the two weakest columns; their off-diagonals are approximate.
static void compress(Rule r, State *a, int promote) {
  int d = r.d;
  int64_t *c = r.cost;
  if (promote) {
    for (int i = 0; i < d; i++) {
      a->L[a->rank][i] = 0;
      if (a->v[i]) {
        a->L[a->rank][i] = sqrt(a->v[i]);
        a->v[i] = 0;
        c[DIAG]++;
      }
    }
    a->rank++;
  }
  while (a->rank > r.rank) {
    int l = 0, h = 1;
    double energy[6];
    for (int j = 0; j < a->rank; j++) {
      energy[j] = 0;
      for (int i = 0; i < d; i++)
        if (a->L[j][i]) {
          energy[j] += a->L[j][i] * a->L[j][i];
          c[FACTOR] += 2;
        }
      if (energy[j] < energy[l])
        l = j;
    }
    if (l == 1)
      h = 0;
    for (int j = 0; j < a->rank; j++)
      if (j != l && energy[j] < energy[h])
        h = j;
    for (int i = 0; i < d; i++) {
      double u = a->L[h][i], v = a->L[l][i];
      if (!v)
        continue;
      if (!u) {
        a->L[h][i] = v;
        continue;
      }
      c[FACTOR] += 7;
      a->L[h][i] = copysign(sqrt(u * u + v * v), fabs(u) > fabs(v) ? u : v);
    }

    a->rank--;
    if (l != a->rank)
      memcpy(a->L[l], a->L[a->rank], sizeof a->L[0]);
  }
}
// W stored transposed. Skip structural zeros, including entire empty columns.
static void linear(Rule r, State *a, State *b, double W[][16]) {
  int d = r.d;
  int promote = 0;
  for (int j = 0; j < d; j++) {
    if (a->v[j])
      promote = 1;
    else
      r.cost[SKIPS]++;
  }
  if (promote)
    compress(r, a, 1);
  b->rank = a->rank;
  for (int j = 0; j < d; j++) {
    for (int l = 0; l < r.m; l++)
      if (a->U[l][j]) {
        add(b->U[l], W[j], a->U[l][j], d);
        r.cost[MAP] += 2 * d;
      }
    for (int l = 0; l < a->rank; l++)
      if (a->L[l][j]) {
        add(b->L[l], W[j], a->L[l][j], d);
        r.cost[FACTOR] += 2 * d;
      }
  }
  r.cost[MAPS]++;
}
static void transition(Rule r, State *a, const Basis *B, int h,
                       const double *wi) {
  int d = r.d, m = r.m;
  int64_t *c = r.cost;
  for (int j = 0; j < m; j++) {
    double w = B->incidence[h][j];
    if (!w)
      continue;
    if (w == 1 || w == -1) {
      if (w == 1) {
        for (int i = 0; i < d; i++)
          a->U[j][i] += wi[i];
      } else {
        for (int i = 0; i < d; i++)
          a->U[j][i] -= wi[i];
      }
      c[MAP] += d;
    } else {
      add(a->U[j], wi, w, d);
      c[MAP] += 2 * d;
    }
  }
  if (B->noise[h]) {
    for (int i = 0; i < d; i++)
      a->L[a->rank][i] = wi[i] * B->noise[h];
    c[FACTOR] += d;
    a->rank++;
  }

  for (int i = 0; i < d; i++) {
    int pos = 0, neg = 0;
    for (int j = 0; j < m; j++) {
      pos |= a->U[j][i] > 0;
      neg |= a->U[j][i] < 0;
    }
    if (!pos || !neg) {
      c[FIXED]++;
      if (pos)
        continue;
      goto zero;
    }
    // Regress the signed row on its absolute cone scale under raw L2.
    int active = m;
    while (!a->U[active - 1][i])
      active--;
    Row e = {0}, s = {0};
    for (int j = 0; j < active; j++) {
      double g = a->U[j][i];
      if (!g)
        continue;
      double *out = g > 0 ? e : s;
      for (int l = 0; l <= j; l++)
        out[l] += g * B->C[j][l];
      c[PROJ] += 2 * (j + 1);
    }
    for (int j = 0; j < active; j++) {
      double u = e[j], v = s[j];
      e[j] = u + v;
      s[j] = u - v;
    }
    double ss = dot(s, s, active), k = dot(s, e, active) / ss;
    for (int j = 0; j < active; j++)
      e[j] -= k * s[j];
    double var = dot(e, e, active);
    for (int j = 0; j < a->rank; j++)
      if (a->L[j][i]) {
        var += a->L[j][i] * a->L[j][i];
        c[PROJ] += 2;
      }
    c[PROJ] += 10 * active - 2;
    if (!var) {
      if (k > 0)
        continue;
      goto zero;
    }
    double b = sqrt(var / ss), z = k / b, f, p = normal(r, z, &f, NORMAL);
    c[PROJ] += 3;
    if (!f) {
      if (p)
        continue;
      goto zero;
    }
    double shift = f * b;
    double plus = p + shift, minus = p - shift;
    for (int j = 0; j < m; j++) {
      double g = a->U[j][i];
      if (g) {
        a->U[j][i] = g * (g > 0 ? plus : minus);
        c[PROJ]++;
      }
    }
    for (int j = 0; j < a->rank; j++)
      if (a->L[j][i]) {
        a->L[j][i] *= p;
        c[PROJ]++;
      }
    double v = p * (1 - p) * (1 + z * z) + z * f * (1 - 2 * p) - f * f;
    a->v[i] = var * fmax(0, v);
    c[PROJ] += 3 + 12;
    c[DIAG]++;

    continue;
  zero:
    for (int j = 0; j < m; j++)
      a->U[j][i] = 0;
    for (int j = 0; j < a->rank; j++)
      a->L[j][i] = 0;
    a->v[i] = 0;
  }
  if (a->rank > r.rank)
    compress(r, a, 0);
  c[NODES]++;
}
static double sparse(const double *w, const double *x, int d, int64_t *c) {
  double s = 0;
  for (int j = 0; j < d; j++)
    if (x[j]) {
      s += x[j] * w[j];
      *c += 2;
    }
  return s;
}
static double win(Rule r, const State *a, const Basis *B, int target,
                  const double *wo, double *cheap) {
  int m = r.m, d = r.d, n = m + a->rank;
  double w[9][16], e[9][10] = {0}, mu[9], V[9][9], wv[9][16] = {0}, prob = 1;
  int64_t *c = r.cost + MARGIN;
  for (int i = 0; i < 9; i++) {
    Row g, s;
    for (int j = 0; j < d; j++)
      w[i][j] = wo[target * d + j] - wo[(i + (i >= target)) * d + j];
    *c += d;
    for (int j = 0; j < m; j++) {
      g[j] = sparse(w[i], a->U[j], d, c);
      s[j] = fabs(g[j]);
    }
    mu[i] = dot(g, B->mu, m);
    double b = dot(s, B->mu, m);
    // Geometric balance cancels a shared positive radial component.
    double P = sqrt(fmax(0, b + mu[i])), N = sqrt(fmax(0, b - mu[i]));
    double den = P + N, k = (P - N) / (den ? den : 1);
    *c += m + 4 * m - 2 + 7;
    if (r.mode == 1)
      k = mu[i] / (b ? b : 1), (*c)++;
    for (int j = 0; j < m; j++) {
      double u = g[j] - k * s[j];
      for (int l = 0; l <= j; l++)
        e[i][l] += u * B->C[j][l];
    }
    for (int j = 0; j < a->rank; j++)
      e[i][m + j] = sparse(w[i], a->L[j], d, c);
    V[i][i] = dot(e[i], e[i], n);
    *c += 2 * m + m * (m + 1) + 2 * n - 1;
    for (int j = 0; j < d; j++)
      if (a->v[j]) {
        wv[i][j] = w[i][j] * a->v[j];
        V[i][i] += wv[i][j] * w[i][j];
        *c += 3;
      }
    if (V[i][i] <= 0) {
      if (mu[i] <= 0)
        return 0;
      continue;
    }
    double f;
    prob *= normal(r, mu[i] / sqrt(V[i][i]), &f, NORMAL);
    *c += 3;
    if (prob == 0)
      return 0;
  }
  // Only ambiguous cheap wins buy the joint margin update.
  *cheap = prob;
  if (prob <= 0.02 || prob >= r.threshold)
    return prob;
  r.cost[OPTIONS]++;
  c = r.cost + REFINE;
  for (int i = 0; i < 9; i++)
    for (int j = 0; j < i; j++) {
      double b = dot(e[i], e[j], n);
      *c += 2 * n - 1;
      for (int l = 0; l < d; l++)
        if (wv[i][l]) {
          b += wv[i][l] * w[j][l];
          *c += 2;
        }
      V[i][j] = V[j][i] = b;
    }
  prob = 1;
  int used[9] = {0};
  for (int step = 0; step < 9; step++) {
    int k = -1;
    double z = INFINITY, sd = 0;
    for (int i = 0; i < 9; i++)
      if (!used[i]) {
        if (V[i][i] <= 0 && mu[i] <= 0)
          return 0;
        double v = sqrt(fmax(0, V[i][i]));
        if (!v) {
          (*c)++;
          continue;
        }
        double u = mu[i] / v;
        *c += 2;
        if (k < 0 || u < z) {
          z = u;
          k = i;
          sd = v;
        }
      }
    if (z >= 5)
      break;
    double f, p = normal(r, z, &f, REFINE);
    if (p <= 0)
      return 0;
    used[k] = 1;
    prob *= p;
    double h = f / p, u = h / sd, v = u * (z + h) / sd;
    *c += 6;
    for (int i = 0; i < 9; i++)
      if (!used[i]) {
        mu[i] += u * V[i][k];
        *c += 2;
        for (int j = 0; j <= i; j++)
          if (!used[j]) {
            V[j][i] = V[i][j] = V[i][j] - v * V[i][k] * V[j][k];
            *c += 3;
          }
      }
  }
  return prob;
}
// Edges are grouped by parent. Each symbolic prefix is computed once.
double estimate(int d, int m, int rank, int mode, double threshold, int count,
                const int (*edges)[3], const Basis *basis,
                const double (*cdf)[5], const double *wi, const double *wh,
                const double *wo, int64_t *cost, double *leaves) {
  Rule r = {d, m, rank, mode, threshold, cdf, cost};
  assert((d == 8 || d == 16) && m >= 3 && m <= 5 && rank >= 2 && rank <= 4 &&
         count > 0 && count <= 900);
  State *states = calloc(count + 1, sizeof(State)), mapped = {0};
  assert(states);
  double W[16][16];
  for (int i = 0; i < d; i++)
    for (int j = 0; j < d; j++) {
      W[j][i] = wh[i * d + j];
    }

  int last = 0, n = 0;
  memset(leaves, 0, 200 * sizeof(double));
  for (uint32_t idx = 0; idx < (uint32_t)count; idx++) {
    int l = (int)idx, p = edges[l][0], t = edges[l][2];
    assert(p <= l && p >= last && edges[l][1] >= 0 && edges[l][1] < 10 &&
           t >= -1 && t < 100);
    if (p != last) {
      mapped = (State){0};
      linear(r, states + p, &mapped, W);
      last = p;
    }
    const Basis *B = basis;
    State *a = states + l + 1;
    *a = mapped;
    transition(r, a, B, edges[l][1], wi);
    if (t >= 0) {
      leaves[t] = win(r, a, B, t % 10, wo, leaves + 100 + t);
      n++;
    }
  }
  free(states);
  assert(n == 90);
  double sum = 0;
  for (int i = 0; i < 100; i++)
    if (i % 11)
      sum += leaves[i];
  cost[SUM] += 91;
  return sum / 90;
}
