// clang -std=c99 -O3 -march=native -ffp-model=strict -I/opt/homebrew/include -L/opt/homebrew/lib -lmpfr
#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <mpfr.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NDEBUG
#error Assertions required for certificate
#endif
#pragma STDC FENV_ACCESS ON

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
typedef float64x2_t Pair; // (-lower, upper), both lanes rounded upward
static inline double pair_max(Pair a) { return vmaxvq_f64(a); }
static inline Pair pair_add(Pair a, Pair b) { return vaddq_f64(a, b); }
static inline Pair pair_dup(double x) { return vdupq_n_f64(x); }
static inline Pair pair_fma_n(Pair acc, Pair a, double w) {
  return vfmaq_n_f64(acc, a, w);
}
static inline Pair pair_swap(Pair a) { return vextq_f64(a, a, 1); }
static inline Pair pair_mul_n(Pair a, double w) { return vmulq_n_f64(a, w); }
static inline Pair pair_mul(Pair a, Pair b) { return vmulq_f64(a, b); }
#else
typedef double Pair __attribute__((vector_size(16)));
static inline double pair_max(Pair a) { return fmax(a[0], a[1]); }
static inline Pair pair_add(Pair a, Pair b) {
  return (Pair){a[0] + b[0], a[1] + b[1]};
}
static inline Pair pair_dup(double x) { return (Pair){x, x}; }
static inline Pair pair_fma_n(Pair acc, Pair a, double w) {
  return (Pair){fma(a[0], w, acc[0]), fma(a[1], w, acc[1])};
}
static inline Pair pair_swap(Pair a) { return (Pair){a[1], a[0]}; }
static inline Pair pair_mul_n(Pair a, double w) {
  return (Pair){a[0] * w, a[1] * w};
}
static inline Pair pair_mul(Pair a, Pair b) {
  return (Pair){a[0] * b[0], a[1] * b[1]};
}
#endif

enum { T = 10, D = 16, G = 1 + T + T * D, Q = 1 << 22, DEPTH = 64 };
// Conditional Gaussian integral, composite Simpson at t=j/64.
// Cache both directed endpoints of Phi(t*x)-1/2. All t*x exact.
enum { N = 384, BUCKETS = 4096 };
typedef struct Row {
  uint32_t key;
  Pair v[N];
  struct Row *next;
} Row;
typedef struct {
  Row *table[BUCKETS];
  Pair weight[N];
  uint64_t rows;
} Rule;
typedef struct {
  Pair a[G];
} Form;
typedef struct {
  uint32_t lo[T], hi[T];
} Box; // unsigned grid with origin at -2
typedef struct {
  int d, first, second;
  Rule *rule;
  double upper[3];
  double wi[D], wh[D][D], wo[T][D];
  Box box;
  uint64_t nodes, flops, mass_flops, leaves[3], gates[3][3], splits[T],
      sign_splits;
  uint64_t status[T * D][3];
  double negmass[3], largest[3], gap[3];
  Box witness[3];
  int depth;
} Run;
typedef struct {
  int outcome, axis;
  double quality, gap;
  unsigned char gate[T * D];
} Node;

static inline Pair point(double a) { return (Pair){-a, a}; }
static inline double mag(Pair a) { return pair_max(a); }
static inline double coord(uint32_t i) { return (double)i * (1.0 / Q) - 2; }
static inline Pair hull(Form *f, int n) {
  double r = 0;
  for (int i = 1; i < n; i++)
    r += mag(f->a[i]);
  return pair_add(f->a[0], pair_dup(r));
}
static inline void axpy(Form *f, const Form *x, int n, double w) {
  if (w < 0) {
    for (int i = 0; i < n; i++)
      f->a[i] = pair_fma_n(f->a[i], pair_swap(x->a[i]), -w);
  } else {
    for (int i = 0; i < n; i++)
      f->a[i] = pair_fma_n(f->a[i], x->a[i], w);
  }
}

// All mass arithmetic encloses from below, including accumulation.
// E[1+|r|^2] = sum(mid^2+halfwidth^2/3) including fixed second.
static double lower_mass(Run *p) {
  double a = 1, v = 1;
  for (int i = 0; i < T; i++)
    if (i != p->second) {
      double l = coord(p->box.lo[i]), h = coord(p->box.hi[i]);
      double m = (l + h) * .5, w = (h - l) * .5;
      a += m * m + (w * w) / 3;
      v = -((-v) * (h - l));
    }
  double pi_a = 3.141592653589794 * a, sq = pi_a * pi_a;
  p->flops += 9 * 15 + 6;
  return -(((-12 * v) / (sq * sq * pi_a)));
}

static Row *cdf(Rule *rule, uint32_t key) {
  unsigned index = (key * 2654435761u) >> 20;
  for (Row *r = rule->table[index]; r; r = r->next)
    if (r->key == key)
      return r;
  Row *r = malloc(sizeof *r);
  assert(r);
  r->key = key;
  r->next = rule->table[index];
  rule->table[index] = r;
  rule->rows++;
  mpfr_t root, y;
  mpfr_inits2(96, root, y, (mpfr_ptr)0);
  double x = coord(key);
  for (int i = 0; i < 2; i++) {
    mpfr_rnd_t rnd = i ? MPFR_RNDU : MPFR_RNDD;
    mpfr_sqrt_ui(root, 2, ((x >= 0) == i) ? MPFR_RNDD : MPFR_RNDU);
    for (int j = 1; j <= N; j++) {
      mpfr_set_d(y, x * (j / 64.), rnd);
      mpfr_div(y, y, root, rnd);
      mpfr_erf(y, y, rnd);
      r->v[j - 1][i] = mpfr_get_d(y, rnd) * (i ? .5 : -.5);
    }
  }
  mpfr_clears(root, y, (mpfr_ptr)0);
  return r;
}

static void weights(Rule *rule) {
  mpfr_t c, y;
  mpfr_inits2(96, c, y, (mpfr_ptr)0);
  for (int i = 0; i < 2; i++) {
    mpfr_rnd_t rnd = i ? MPFR_RNDU : MPFR_RNDD, rev = i ? MPFR_RNDD : MPFR_RNDU;
    mpfr_const_pi(c, rev);
    mpfr_mul_ui(c, c, 2, rev);
    mpfr_sqrt(c, c, rev);
    for (int j = 1; j <= N; j++) {
      mpfr_set_d(y, -j * j / 8192., rnd);
      mpfr_exp(y, y, rnd);
      mpfr_div(y, y, c, rnd);
      mpfr_mul_ui(y, y, j == N ? 1 : j % 2 ? 4 : 2, rnd);
      mpfr_div_ui(y, y, 192, rnd);
      rule->weight[j - 1][i] = mpfr_get_d(y, rnd) * (i ? 1 : -1);
    }
  }
  mpfr_clears(c, y, (mpfr_ptr)0);
}

static double mass(Run *p, int o) {
  Pair terms[N];
  memcpy(terms, p->rule->weight, sizeof terms);
  for (int k = 0; k < T; k++)
    if (k != p->second) {
      Row *a = cdf(p->rule, p->box.lo[k]), *b = cdf(p->rule, p->box.hi[k]);
      for (int j = 0; j < N; j++) {
        Pair width = pair_add(b->v[j], pair_swap(a->v[j]));
        width[0] = fmax(0, -width[0]);
        terms[j] = pair_mul(terms[j], width);
      }
    }
  Pair sum = {0, 0};
  for (int j = 0; j < N; j++)
    sum = pair_add(sum, terms[j]);
  // Relative quadrature error < 1/800 (including the t>6 tail).
  double lower = -((sum[0] * 800) / 801), upper = (sum[1] * 800) / 799;
  double jensen = lower_mass(p);
  assert(upper >= jensen && upper >= lower);
  p->upper[o] += upper;
  p->flops += N * (9 * 4 + 2) + 5;
  return fmax(lower, jensen);
}

static Node evaluate(Run *p) {
  Form state[2][D], y[T], diff;
  double slope[T][D], impact[T][D][T] = {0}, score[T] = {0};
  Node z = {0};
  int d = p->d, n = 1 + T;
  p->nodes++;
  for (int t = 0; t < T; t++) {
    Form *h = state[t % 2], *prev = state[1 - t % 2];
    double l = coord(p->box.lo[t]), u = coord(p->box.hi[t]);
    double mid = (l + u) * .5, rad = (u - l) * .5;
    int added = 0;
    p->flops += 8;
    for (int i = 0; i < d; i++) {
      Form *f = h + i;
      memset(f, 0, sizeof *f);
      f->a[0] = pair_mul_n(point(mid), p->wi[i]);
      f->a[t + 1] = pair_mul_n(point(rad), p->wi[i]);
      // The input products are exact: binary32 x <=26-bit dyadic.
      if (t)
        for (int j = 0; j < d; j++)
          axpy(f, prev + j, n, p->wh[i][j]);
      Pair b = hull(f, n);
      p->flops += 4 + (t ? 4 * d * n : 0) + n + 1;
      assert(isfinite(b[0]) && isfinite(b[1]));
      int g = t * d + i;
      if (b[0] <= 0) {
        z.gate[g] = 0;
        slope[t][i] = 1;
      } else if (b[1] <= 0) {
        z.gate[g] = 1;
        slope[t][i] = 0;
        memset(f, 0, n * sizeof(Pair));
      } else {
        z.gate[g] = 2;
        double s = fmin(1, b[1] / (b[0] + b[1]));
        double e = .5 * fmax(s * b[0], (1 - s) * b[1]);
        slope[t][i] = s;
        for (int k = 0; k <= t; k++)
          impact[t][i][k] = mag(f->a[k + 1]) * e / (b[0] + b[1]);
        for (int k = 0; k < n; k++)
          f->a[k] = pair_mul_n(f->a[k], s);
        f->a[0] = pair_add(f->a[0], point(e));
        f->a[n + added++] = point(e);
        p->flops += 6 + 3 * (t + 1) + 2 * n + 2;
      }
    }
    n += added;
  }
  for (int k = 0; k < T; k++) {
    memset(&y[k], 0, sizeof(Form));
    for (int j = 0; j < d; j++)
      axpy(y + k, state[1] + j, n, p->wo[k][j]);
  }
  p->flops += 4 * T * d * n;
  int win = 1, loss = 0, worst = -1, best = -1;
  double wgap = INFINITY, lgap = -INFINITY, low = INFINITY, high = -INFINITY;
  for (int k = 0; k < T; k++)
    if (k != p->second) {
      for (int i = 0; i < n; i++) {
        Pair a = y[k].a[i];
        diff.a[i] = pair_add(y[p->second].a[i], pair_swap(a));
      }
      Pair b = hull(&diff, n);
      assert(isfinite(b[0]) && isfinite(b[1]));
      if (b[0] >= 0)
        win = 0;
      if (b[1] < 0)
        loss = 1;
      wgap = fmin(wgap, -b[0]);
      lgap = fmax(lgap, -b[1]);
      double q = (b[1] - b[0]) / (fabs(b[0]) + fabs(b[1]) + 1e-100);
      if (q < low) {
        low = q;
        worst = k;
      }
      if (-q > high) {
        high = -q;
        best = k;
      }
      p->flops += 3 * n + 1 + 6;
    }
  if (win || loss) {
    assert(!(win && loss));
    z.outcome = win ? 1 : 2;
    z.gap = win ? wgap : lgap;
    return z;
  }
  // Search heuristic only: push the critical margin back through the slopes.
  z.quality = fmax(low, high);
  int rival = low >= high ? worst : best;
  double adj[2][D];
  for (int i = 0; i < d; i++)
    adj[1][i] = p->wo[p->second][i] - p->wo[rival][i];
  p->flops += d;
  for (int t = T - 1; t >= 0; t--) {
    double *a = adj[t % 2], *prev = adj[1 - t % 2];
    memset(prev, 0, D * sizeof(double));
    double input = 0;
    for (int i = 0; i < d; i++) {
      if (z.gate[t * d + i] == 2) {
        for (int k = 0; k <= t; k++)
          score[k] += fabs(a[i]) * impact[t][i][k];
        p->flops += 3 * (t + 1);
      }
      double c = a[i] * slope[t][i];
      input += c * p->wi[i];
      if (t)
        for (int j = 0; j < d; j++)
          prev[j] += c * p->wh[i][j];
    }
    score[t] += fabs(input) * (coord(p->box.hi[t]) - coord(p->box.lo[t]));
    p->flops += d * (3 + (t ? 2 * d : 0)) + 8;
  }
  double max = -1;
  z.axis = -1;
  for (int k = 0; k < T; k++)
    if (p->box.hi[k] - p->box.lo[k] > 1 && score[k] > max) {
      max = score[k];
      z.axis = k;
    }
  if (p->box.lo[0] < 2 * Q && p->box.hi[0] > 2 * Q)
    z.axis = 0;
  return z;
}

static void visit(Run *p, Node z, int budget, int depth) {
  if (depth > p->depth)
    p->depth = depth;
  if (z.outcome || !budget || depth == DEPTH || z.axis < 0) {
    int o = z.outcome;
    p->leaves[o]++;
    for (int i = 0; i < T * p->d; i++) {
      p->status[i][z.gate[i]]++;
      p->gates[o][z.gate[i]]++;
    }
    if (o) {
      uint64_t start = p->flops;
      double m = mass(p, o);
      assert(m > 0 && z.gap > 0);
      p->negmass[o] -= m;
      p->flops++;
      p->mass_flops += p->flops - start;
      if (m > p->largest[o]) {
        p->largest[o] = m;
        p->witness[o] = p->box;
        p->gap[o] = z.gap;
      }
    }
    return;
  }
  int k = z.axis;
  uint32_t a = p->box.lo[k], b = p->box.hi[k], mid = (a + b) / 2;
  if (!k && a < 2 * Q && b > 2 * Q) {
    mid = 2 * Q;
    p->sign_splits++;
  }
  p->splits[k]++;
  uint32_t delta[2] = {mid - b, mid - a};
  uint32_t *side[2] = {p->box.hi, p->box.lo};
  Node child[2];
  for (int i = 0; i < 2; i++) {
    side[i][k] += delta[i];
    child[i] = evaluate(p);
    side[i][k] -= delta[i];
  }
  int fav = child[1].quality > child[0].quality;
  int share = budget <= 50 ? budget - 1 : (budget - 1) * 4 / 5;
  if (child[fav].outcome)
    share = 0;
  if (child[1 - fav].outcome)
    share = budget - 1;
  for (int i = 0; i < 2; i++) {
    side[i][k] += delta[i];
    visit(p, child[i], i == fav ? share : budget - 1 - share, depth + 1);
    side[i][k] -= delta[i];
  }
}

static void root(Run *p, int lo, int hi, int third, int budget) {
  Box box;
  for (int i = 0; i < T; i++) {
    box.lo[i] = Q / 2;
    box.hi[i] = 5 * Q / 2;
  }
  box.lo[p->first] = 2 * Q + lo;
  box.hi[p->first] = 2 * Q + hi;
  box.lo[p->second] = box.hi[p->second] = 3 * Q;
  if (third >= 0) {
    box.lo[third] = 3 * Q - Q / 64;
    box.hi[third] = 3 * Q;
  }
  p->box = box;
  if (p->first == 0 && p->second == 1) {
    uint64_t start = p->flops;
    p->negmass[0] -= mass(p, 0);
    p->flops++;
    p->mass_flops += p->flops - start;
  }
  visit(p, evaluate(p), budget, 0);
  assert(!memcmp(&p->box, &box, sizeof box));
}

int solve(int d, const double *wi, const double *wh, const double *wo,
          int budget, const char *path) {
  fenv_t env;
  assert(!feholdexcept(&env) && !fesetround(FE_UPWARD));
  volatile double one = 1, tiny = 0x1p-54;
  Pair check = pair_add(point(one), point(tiny));
  assert(check[0] == -1 && check[1] == 0x1.0000000000001p0);
  Rule rule = {0};
  weights(&rule);
  Run r = {.d = d, .rule = &rule};
  assert((d == 8 || d == 16) && budget >= 0 && budget <= 1000000);
  for (int i = 0; i < d; i++)
    assert(isfinite(wi[i]) && (float)wi[i] == wi[i] && wi[i] != 0);
  memcpy(r.wi, wi, d * sizeof(double));
  for (int i = 0; i < d; i++)
    memcpy(r.wh[i], wh + d * i, d * sizeof(double));
  for (int i = 0; i < T; i++)
    memcpy(r.wo[i], wo + d * i, d * sizeof(double));
  for (int i = 0; i < T; i++)
    for (int j = 0; j < T; j++)
      if (i != j) {
        r.first = i;
        r.second = j;
        root(&r, Q, Q + Q / 64, -1, budget / 4);
        root(&r, Q + Q / 64, Q + Q / 4, -1, budget / 2);
        root(&r, Q + Q / 4, 2 * Q, -1, budget);
        root(&r, 2 * Q, 7 * Q / 2, -1, budget / 4);
        for (int k = 0; k < T; k++)
          if (k != i && k != j)
            root(&r, Q + Q / 4, 2 * Q, k, budget / 16);
      }
  r.negmass[0] *= 90;
  r.upper[0] *= 90;
  uint64_t table = (2 + 6 * N) * rule.rows + 4 * N;
  for (int i = 0; i < BUCKETS; i++) {
    Row *a = rule.table[i];
    while (a) {
      Row *next = a->next;
      free(a);
      a = next;
    }
  }
  int bad =
      fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
  assert(!fesetenv(&env));
  if (bad)
    return -1;
  FILE *out = fopen(path, "w");
  if (!out)
    return -2;
  fprintf(out, "%llu %llu %d %llu %llu %llu %llu\n", (unsigned long long)r.nodes,
          (unsigned long long)(r.flops + table + 3), r.depth,
          (unsigned long long)r.sign_splits, (unsigned long long)rule.rows,
          (unsigned long long)(r.mass_flops + 2), (unsigned long long)table);
  for (int i = 0; i < T; i++)
    fprintf(out, "%llu ", (unsigned long long)r.splits[i]);
  for (int o = 0; o < 3; o++) {
    fprintf(out, "\n%llu %llu %llu %llu %a %a %a %a\n",
            (unsigned long long)r.leaves[o],
            (unsigned long long)r.gates[o][0],
            (unsigned long long)r.gates[o][1],
            (unsigned long long)r.gates[o][2], -r.negmass[o], r.largest[o],
            r.gap[o], r.upper[o]);
    for (int i = 0; i < T; i++)
      fprintf(out, "%u %u ", r.witness[o].lo[i], r.witness[o].hi[i]);
  }
  for (int i = 0; i < T * d; i++)
    fprintf(out, "\n%llu %llu %llu", (unsigned long long)r.status[i][0],
            (unsigned long long)r.status[i][1],
            (unsigned long long)r.status[i][2]);
  return fclose(out);
}
