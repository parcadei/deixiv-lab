// Independent reference: rotated Gauss-Hermite product, n=10, d=8 or 16.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
typedef float32x4_t vec;
#endif

#define ROWS(i) for (int i = 0; i < 10; i++)
#define COLS(j) for (int j = 0; j < 4; j++)

double reference(int q, int d, const double *node, const double *weight,
                 const double *rot, const double *wi, const double *wh,
                 const double *wo) {
  int total = 1;
  ROWS(i) total *= q;
#if defined(__aarch64__) || defined(_M_ARM64)
  vec win[4] = {0}, a[16][4] = {0}, out[16][3] = {0};
  for (int j = 0; j < d; j++) {
    win[j / 4][j % 4] = (float)wi[j];
    for (int k = 0; k < d; k++)
      a[j][k / 4][k % 4] = (float)wh[k * d + j];
    ROWS(i) out[j][i / 4][i % 4] = (float)wo[i * d + j];
  }
#else
  float win[16] = {0}, a[16][16] = {0}, out[16][10] = {0};
  for (int j = 0; j < d; j++) {
    win[j] = (float)wi[j];
    for (int k = 0; k < d; k++)
      a[j][k] = (float)wh[k * d + j];
    ROWS(i) out[j][i] = (float)wo[i * d + j];
  }
#endif
  double mass = 0;
  // Mixed-radix index; antipodes share rotation. Skip odd-order origin.
  for (uint32_t count = 0; count < (uint32_t)(total / 2); count++) {
    uint32_t code = count;
    double x[10] = {0}, w = 1.;
    ROWS(j) {
      int k = (int)(code % (uint32_t)q);
      code /= (uint32_t)q;
      w *= weight[k];
      ROWS(i) x[i] += rot[10 * j + i] * node[k];
    }
    for (int sign = -1; sign <= 1; sign += 2) {
      int first = -1, second = -1;
#if defined(__aarch64__) || defined(_M_ARM64)
      vec h[4] = {0};
      ROWS(i) {
        double xi = sign * x[i];
        if (first < 0 || xi > sign * x[first]) {
          second = first;
          first = i;
        } else if (second < 0 || xi > sign * x[second])
          second = i;
        vec z[4];
        COLS(j) z[j] = vmulq_n_f32(win[j], (float)xi);
        for (int k = 0; k < d; k++) {
          float v = h[k / 4][k % 4];
          COLS(j) z[j] = vfmaq_n_f32(z[j], a[k][j], v);
        }
        COLS(j) h[j] = vmaxq_f32(z[j], vdupq_n_f32(0));
      }
      vec y[3] = {0};
      for (int k = 0; k < d; k++)
        for (int j = 0; j < 3; j++)
          y[j] = vfmaq_n_f32(y[j], out[k][j], h[k / 4][k % 4]);
      int pred = 0;
      ROWS(i) if (y[i / 4][i % 4] > y[pred / 4][pred % 4]) pred = i;
#else
      float h[16] = {0};
      ROWS(i) {
        double xi = sign * x[i];
        if (first < 0 || xi > sign * x[first]) {
          second = first;
          first = i;
        } else if (second < 0 || xi > sign * x[second])
          second = i;
        float z[16];
        for (int j = 0; j < d; j++)
          z[j] = win[j] * (float)xi;
        for (int k = 0; k < d; k++) {
          float v = h[k];
          for (int j = 0; j < d; j++)
            z[j] = fmaf(a[k][j], v, z[j]);
        }
        for (int j = 0; j < d; j++)
          h[j] = z[j] > 0.0f ? z[j] : 0.0f;
      }
      float y[10] = {0};
      for (int k = 0; k < d; k++)
        ROWS(i) y[i] = fmaf(out[k][i], h[k], y[i]);
      int pred = 0;
      ROWS(i) if (y[i] > y[pred]) pred = i;
#endif
      if (pred == second)
        mass += w;
    }
  }
  return mass / (1. - (q % 2 ? pow(weight[q / 2], 10) : 0));
}

// Intersect the target half-spaces in a single activation chamber.
static int clip(double *lo, double *hi, int t, const double *m, const double *b,
                int64_t *cost) {
  ROWS(j) if (j != t) {
    double slope = m[t] - m[j], gap = b[j] - b[t];
    *cost += 2;
    if (slope == 0) {
      if (gap > 0 || (gap == 0 && j < t))
        return 0;
    } else {
      double root = gap / slope;
      ++*cost;
      if (slope > 0) {
        if (root > *lo)
          *lo = root;
      } else if (root < *hi)
        *hi = root;
      if (*lo >= *hi)
        return 0;
    }
  }
  return 1;
}

// Taylor at nearest quarter. |Phi^(13)| <= 11!!/sqrt(2 pi) by Fourier
// inversion.
static double cdf(double x, const double *table, int64_t *cost) {
  if (x <= -9)
    return 0;
  if (x >= 9)
    return 1;
  int j = (int)(4 * x + 36.5);
  const double *row = table + 14 * j;
  double u = x - row[0], v = row[13];
  for (int i = 12; i >= 1; i--)
    v = v * u + row[i];
  *cost += 27;
  return v;
}

double estimate(int N, int d, const double *X, const int *pairs,
                const double *scales, const double *table, const double *wi,
                const double *wh, const double *wo, int64_t *cost) {
  double sum = 0, init[2][16] = {{0}}, delta[16][10];
  for (int k = 0; k < d; k++) {
    for (int j = 0; j < d; j++)
      init[wi[j] > 0][k] += wh[k * d + j] * fabs(wi[j]);
    ROWS(i) delta[k][i] = wo[i * d + k] * fabs(wi[k]);
  }
  cost[0] = 3 * d * d + 20 * d;
  for (int r = 0; r < N; r++) {
    const double *x = X + 9 * r;
    int a = pairs[2 * r], b = pairs[2 * r + 1];
    double z[16] = {0};
    for (int j = 0; j < d; j++)
      z[j] = init[x[0] > 0][j] * fabs(x[0]) + wi[j] * x[1];
    cost[1] += 4 * d;
    for (int i = 2; i <= 9; i++) {
      double next[16] = {0};
      if (i < 9) {
        for (int k = 0; k < d; k++)
          next[k] = wi[k] * x[i];
        cost[1] += d;
      }
      for (int j = 0; j < d; j++)
        if (z[j] > 0) {
          for (int k = 0; k < d; k++)
            next[k] += wh[k * d + j] * z[j];
          cost[1] += 2 * d;
        }
      memcpy(z, next, sizeof z);
    }
    // At -infinity negative input weights are on; sweep d hinges and two rank
    // knots.
    double m[10] = {0}, c[10] = {0}, knot[19], left[19], right[19];
    int gate[19], len = 0;
    for (int k = 0; k < d + 2; k++) {
      double v;
      if (k < d) {
        if (wi[k] < 0 || (wi[k] == 0 && z[k] > 0)) {
          ROWS(j) {
            m[j] += wo[j * d + k] * wi[k];
            c[j] += wo[j * d + k] * z[k];
          }
          cost[2] += 40;
        }
        if (wi[k] == 0)
          continue;
        v = -z[k] / wi[k];
        cost[2] += 2;
      } else
        v = x[k == d ? b : a];
      int l = len++;
      while (l && knot[l - 1] > v) {
        gate[l] = gate[l - 1];
        knot[l] = knot[l - 1];
        l--;
      }
      gate[l] = k;
      knot[l] = v;
    }
    int target = b, nwin = 0;
    knot[len] = INFINITY;
    for (int l = 0; l <= len; l++) {
      double lo = l ? knot[l - 1] : -INFINITY, hi = knot[l];
      if (hi > lo && clip(&lo, &hi, target, m, c, &cost[3])) {
        if (nwin && right[nwin - 1] == lo)
          right[nwin - 1] = hi;
        else {
          left[nwin] = lo;
          right[nwin++] = hi;
        }
      }
      if (l == len)
        break;
      int k = gate[l];
      if (k == d)
        target = 9;
      else if (k == d + 1)
        target = a;
      else {
        ROWS(j) {
          m[j] += delta[k][j];
          c[j] -= delta[k][j] * knot[l];
        }
        cost[2] += 30;
      }
    }
    for (int i = 0; i < nwin; i++) {
      sum += cdf(right[i] * scales[r], table, &cost[4]) -
             cdf(left[i] * scales[r], table, &cost[4]);
      cost[4] += 4;
    }
  }
  cost[4]++;
  return sum / N;
}
