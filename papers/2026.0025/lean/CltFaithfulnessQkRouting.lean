/-!
# Cross-Layer Transcoder Causal Faithfulness & Bilinear Q-K Attention Routing

Zero-dependency Lean 4.37.1 formalization proving:
1. **CLT 1-Hop Shortcut Non-Identifiability & L1 Sparsity Shortcut Dominance**:
   Two cross-layer transcoders can agree identically on all observational forward-pass
   outputs (zero output error) while strictly disagreeing on intermediate causal
   interventions (nonzero path-patching defect), and L1 sparsity strictly favors
   reusing already-active early features via a 1-hop skip shortcut over mediated
   multi-hop pathways.
2. **Path-Functoriality Faithfulness & Kernel Factorization**:
   Necessary and sufficient commutation and kernel-refinement conditions for a
   cross-layer surrogate to preserve multi-hop causal interventions, together with
   exact 2-hop functorial composition.
3. **Bilinear Q-K Low-Rank Pullback & Attention-Intervention Error Bounds**:
   Exact arbitrary-dimension algebraic factorization of `u^T (W_Q D)^T (W_K D) v`,
   equivalence of O(F * r) factored evaluation to O(F^2) dense bilinear forms,
   exact joint query-key intervention decomposition (exposing the bilinear cross-term
   missed by frozen-attention surrogates), Frobenius/Cauchy-Schwarz approximation
   and attention-logit intervention error bounds, and strict storage separation.
-/

namespace CltFaithfulnessQkRouting

/-! ## Section 1: Exact Finite-Dimensional Linear Algebra over Int -/

/-- Exact finite sum over `Fin n`. -/
def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f (Fin.last n)

/-- Inner product of two exact integer vectors in `Z^n`. -/
def dot {n : Nat} (u v : Fin n → Int) : Int :=
  finSum n (fun i => u i * v i)

/-- Squared Euclidean norm in `Z^n`. -/
def normSq {n : Nat} (u : Fin n → Int) : Int :=
  dot u u

/-- Vector addition in `Z^n`. -/
def vecAdd {n : Nat} (u v : Fin n → Int) : Fin n → Int :=
  fun i => u i + v i

/-- Vector subtraction in `Z^n`. -/
def vecSub {n : Nat} (u v : Fin n → Int) : Fin n → Int :=
  fun i => u i - v i

/-- Matrix-vector product `(A * x)_i = sum_j A_{i,j} * x_j`. -/
def matVec {m n : Nat} (A : Fin m → Fin n → Int) (x : Fin n → Int) : Fin m → Int :=
  fun i => dot (A i) x

/-- Matrix transpose `(A^T)_{j,i} = A_{i,j}`. -/
def matTranspose {m n : Nat} (A : Fin m → Fin n → Int) : Fin n → Fin m → Int :=
  fun j i => A i j

/-- Matrix multiplication `(A * B)_{i,j} = sum_k A_{i,k} * B_{k,j}`. -/
def matMul {m k n : Nat} (A : Fin m → Fin k → Int) (B : Fin k → Fin n → Int) :
    Fin m → Fin n → Int :=
  fun i j => finSum k (fun t => A i t * B t j)

/-- Entrywise matrix subtraction. -/
def matSub {m n : Nat} (A B : Fin m → Fin n → Int) : Fin m → Fin n → Int :=
  fun i j => A i j - B i j

/-- Exact bilinear form `u^T M v`. -/
def bilinear {m n : Nat} (M : Fin m → Fin n → Int) (u : Fin m → Int) (v : Fin n → Int) : Int :=
  dot u (matVec M v)

/-- Squared Frobenius norm `sum_{i,j} A_{i,j}^2`. -/
def frobNormSq {m n : Nat} (A : Fin m → Fin n → Int) : Int :=
  finSum m (fun i => normSq (A i))

theorem sq_nonneg_int (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    simpa [Int.neg_mul_neg] using hmul

theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

theorem finSum_nonneg {n : Nat} {f : Fin n → Int} (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    exact Int.add_nonneg (ih (fun i => h i.castSucc)) (h (Fin.last k))

theorem finSum_le_finSum {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i ≤ g i) :
    finSum n f ≤ finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    exact Int.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last k))

theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_sub {n : Nat} (f g : Fin n → Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Int.mul_add]

theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Int.add_mul]

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
      finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    induction n with
    | zero => rfl
    | succ k ihk =>
      have hsub := ihk (fun i j => f i j.castSucc)
      simp only [finSum] at hsub ⊢
      omega
  | succ r ihr =>
    simp only [finSum]
    rw [ihr (fun i j => f i.castSucc j)]
    rw [← finSum_add]

theorem normSq_nonneg {n : Nat} (u : Fin n → Int) : 0 ≤ normSq u :=
  finSum_nonneg (fun i => sq_nonneg_int (u i))

theorem frobNormSq_nonneg {m n : Nat} (A : Fin m → Fin n → Int) : 0 ≤ frobNormSq A :=
  finSum_nonneg (fun i => normSq_nonneg (A i))

/-- Exact quadratic discriminant step used in the inductive proof of Cauchy-Schwarz. -/
private theorem cs_step_aux {U V S a b : Int}
    (hU : 0 ≤ U) (hV : 0 ≤ V) (hCS : S * S ≤ U * V) :
    (S + a * b) * (S + a * b) ≤ (U + a * a) * (V + b * b) := by
  have hUVS : 0 ≤ U * V - S * S := by omega
  have hDiff : (U + a * a) * (V + b * b) - (S + a * b) * (S + a * b) =
      (U * V - S * S) + (U * (b * b) + V * (a * a) - 2 * S * a * b) := by
    have e1 : (U + a * a) * (V + b * b) = U * V + U * (b * b) + (a * a) * V + (a * a) * (b * b) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      omega
    have e2 : (S + a * b) * (S + a * b) = S * S + 2 * S * a * b + (a * a) * (b * b) := by
      have h1 : (S + a * b) * (S + a * b) = S * S + S * (a * b) + (a * b) * S + (a * b) * (a * b) := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        omega
      have h2 : (a * b) * (a * b) = (a * a) * (b * b) := by
        calc (a * b) * (a * b)
            = a * (b * (a * b)) := by rw [Int.mul_assoc]
          _ = a * ((b * a) * b) := by rw [Int.mul_assoc]
          _ = a * ((a * b) * b) := by rw [Int.mul_comm b a]
          _ = a * (a * (b * b)) := by rw [Int.mul_assoc]
          _ = (a * a) * (b * b) := by rw [Int.mul_assoc]
      have h3 : S * (a * b) + (a * b) * S = 2 * S * a * b := by
        have hm1 : (a * b) * S = S * (a * b) := Int.mul_comm (a * b) S
        have hm2 : 2 * S * a * b = (S + S) * (a * b) := by
          rw [Int.mul_assoc (2 * S) a b]
          have h2s : 2 * S = S + S := by omega
          rw [h2s]
        rw [hm1, hm2, Int.add_mul]
      omega
    have e3 : (a * a) * V = V * (a * a) := Int.mul_comm (a * a) V
    omega
  have hQuad : 0 ≤ U * (b * b) + V * (a * a) - 2 * S * a * b := by
    by_cases hU0 : U = 0
    · subst hU0
      have hSsq : S * S ≤ 0 := by simpa using hCS
      have hSnn : 0 ≤ S * S := sq_nonneg_int S
      have hSzero : S * S = 0 := by omega
      have hS : S = 0 := by
        by_cases hs0 : S = 0
        · exact hs0
        · have hpos : 0 < S * S := by
            by_cases hgt : 0 < S
            · exact Int.mul_pos hgt hgt
            · have hlt : 0 < -S := by omega
              have hp : 0 < (-S) * (-S) := Int.mul_pos hlt hlt
              simpa [Int.neg_mul_neg] using hp
          omega
      subst hS
      have hVa : 0 ≤ V * (a * a) := Int.mul_nonneg hV (sq_nonneg_int a)
      simpa using hVa
    · have hUpos : 0 < U := by omega
      have hId : U * (U * (b * b) + V * (a * a) - 2 * S * a * b) =
          (U * b - S * a) * (U * b - S * a) + (U * V - S * S) * (a * a) := by
        have hLHS : U * (U * (b * b) + V * (a * a) - 2 * S * a * b) =
            U * U * (b * b) + U * V * (a * a) - 2 * U * S * a * b := by
          rw [Int.mul_sub, Int.mul_add]
          have t1 : U * (U * (b * b)) = U * U * (b * b) := (Int.mul_assoc U U (b * b)).symm
          have t2 : U * (V * (a * a)) = U * V * (a * a) := (Int.mul_assoc U V (a * a)).symm
          have t3 : U * (2 * S * a * b) = 2 * U * S * a * b := by
            calc U * (2 * S * a * b)
                = U * (2 * (S * (a * b))) := by rw [Int.mul_assoc, Int.mul_assoc]
              _ = (U * 2) * (S * (a * b)) := by rw [← Int.mul_assoc]
              _ = (2 * U) * (S * (a * b)) := by rw [Int.mul_comm U 2]
              _ = ((2 * U) * S) * (a * b) := by rw [← Int.mul_assoc]
              _ = 2 * U * S * a * b := by rw [← Int.mul_assoc]
          omega
        have hRHS : (U * b - S * a) * (U * b - S * a) + (U * V - S * S) * (a * a) =
            U * U * (b * b) + U * V * (a * a) - 2 * U * S * a * b := by
          have sq1 : (U * b - S * a) * (U * b - S * a) =
              (U * b) * (U * b) - (U * b) * (S * a) - (S * a) * (U * b) + (S * a) * (S * a) := by
            rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
            omega
          have p1 : (U * b) * (U * b) = U * U * (b * b) := by
            calc (U * b) * (U * b)
                = U * (b * (U * b)) := by rw [Int.mul_assoc]
              _ = U * ((b * U) * b) := by rw [Int.mul_assoc]
              _ = U * ((U * b) * b) := by rw [Int.mul_comm b U]
              _ = U * (U * (b * b)) := by rw [Int.mul_assoc]
              _ = U * U * (b * b) := by rw [Int.mul_assoc]
          have p2 : (S * a) * (S * a) = S * S * (a * a) := by
            calc (S * a) * (S * a)
                = S * (a * (S * a)) := by rw [Int.mul_assoc]
              _ = S * ((a * S) * a) := by rw [Int.mul_assoc]
              _ = S * ((S * a) * a) := by rw [Int.mul_comm a S]
              _ = S * (S * (a * a)) := by rw [Int.mul_assoc]
              _ = S * S * (a * a) := by rw [Int.mul_assoc]
          have p3 : (U * b) * (S * a) = U * S * a * b := by
            calc (U * b) * (S * a)
                = U * (b * (S * a)) := by rw [Int.mul_assoc]
              _ = U * ((S * a) * b) := by rw [Int.mul_comm b (S * a)]
              _ = U * (S * (a * b)) := by rw [Int.mul_assoc]
              _ = (U * S) * (a * b) := by rw [← Int.mul_assoc]
              _ = U * S * a * b := by rw [← Int.mul_assoc]
          have p4 : (S * a) * (U * b) = U * S * a * b := by
            rw [Int.mul_comm (S * a) (U * b), p3]
          have p5 : (U * V - S * S) * (a * a) = U * V * (a * a) - S * S * (a * a) :=
            Int.sub_mul (U * V) (S * S) (a * a)
          have p6 : 2 * U * S * a * b = U * S * a * b + U * S * a * b := by
            have h2 : 2 * U = U + U := by omega
            rw [h2, Int.add_mul, Int.add_mul, Int.add_mul]
          omega
        omega
      have hProdNN : 0 ≤ U * (U * (b * b) + V * (a * a) - 2 * S * a * b) := by
        rw [hId]
        exact Int.add_nonneg (sq_nonneg_int (U * b - S * a))
          (Int.mul_nonneg hUVS (sq_nonneg_int a))
      by_cases hq : 0 ≤ U * (b * b) + V * (a * a) - 2 * S * a * b
      · exact hq
      · have hneg : 0 < -(U * (b * b) + V * (a * a) - 2 * S * a * b) := by omega
        have hpos : 0 < U * -(U * (b * b) + V * (a * a) - 2 * S * a * b) :=
          Int.mul_pos hUpos hneg
        rw [Int.mul_neg] at hpos
        omega
  omega

/-- Exact Cauchy-Schwarz inequality in arbitrary finite dimension `n`. -/
theorem cauchy_schwarz_sq {n : Nat} (u v : Fin n → Int) :
    dot u v * dot u v ≤ normSq u * normSq v := by
  induction n with
  | zero =>
    simp [dot, normSq, finSum]
  | succ k ih =>
    simp only [dot, normSq, finSum]
    exact cs_step_aux
      (normSq_nonneg (fun i : Fin k => u i.castSucc))
      (normSq_nonneg (fun i : Fin k => v i.castSucc))
      (ih (fun i => u i.castSucc) (fun i => v i.castSucc))

/-- Exact Frobenius operator bound `||A v||_2^2 <= ||A||_F^2 * ||v||_2^2`. -/
theorem matVec_normSq_le_frob {m n : Nat} (A : Fin m → Fin n → Int) (v : Fin n → Int) :
    normSq (matVec A v) ≤ frobNormSq A * normSq v := by
  unfold normSq dot frobNormSq
  rw [← finSum_mul_right]
  exact finSum_le_finSum (fun i => cauchy_schwarz_sq (A i) v)

/-- Exact bilinear form Frobenius bound `(u^T M v)^2 <= ||M||_F^2 * ||u||_2^2 * ||v||_2^2`. -/
theorem bilinear_sq_le_frob {m n : Nat} (M : Fin m → Fin n → Int)
    (u : Fin m → Int) (v : Fin n → Int) :
    bilinear M u v * bilinear M u v ≤ frobNormSq M * normSq u * normSq v := by
  have h1 : bilinear M u v * bilinear M u v ≤ normSq u * normSq (matVec M v) :=
    cauchy_schwarz_sq u (matVec M v)
  have h2 : normSq (matVec M v) ≤ frobNormSq M * normSq v :=
    matVec_normSq_le_frob M v
  have h3 : normSq u * normSq (matVec M v) ≤ normSq u * (frobNormSq M * normSq v) :=
    Int.mul_le_mul_of_nonneg_left h2 (normSq_nonneg u)
  have h4 : normSq u * (frobNormSq M * normSq v) = frobNormSq M * normSq u * normSq v := by
    calc normSq u * (frobNormSq M * normSq v)
        = (normSq u * frobNormSq M) * normSq v := (Int.mul_assoc _ _ _).symm
      _ = (frobNormSq M * normSq u) * normSq v := by rw [Int.mul_comm (normSq u) (frobNormSq M)]
  omega

/-! ## Section 2: CLT 1-Hop Shortcut Non-Identifiability & L1 Sparsity Dominance -/

/-- A 2-hop cross-layer transcoder surrogate splits target output into an early skip term
    `skip x_s` and a mediated intermediate-layer term `med x_m`. -/
structure CltTwoHopSurrogate (Xs Xm : Type) where
  skip : Xs → Int
  med : Xm → Int

/-- Evaluate a CLT surrogate on early state `x_s` and intermediate state `x_m`. -/
def CltTwoHopSurrogate.eval {Xs Xm : Type} (g : CltTwoHopSurrogate Xs Xm)
    (x_s : Xs) (x_m : Xm) : Int :=
  g.skip x_s + g.med x_m

/-- Observational output agreement along the deterministic forward-pass manifold `(x_s, f1 x_s)`. -/
def ObsMatches {Xs Xm : Type} (f1 : Xs → Xm) (f2 : Xm → Int)
    (g : CltTwoHopSurrogate Xs Xm) : Prop :=
  ∀ x_s : Xs, g.eval x_s (f1 x_s) = f2 (f1 x_s)

/-- Causal intervention effect of patching the intermediate state `x_m -> x_m'` at fixed `x_s`. -/
def CltTwoHopSurrogate.causalEffect {Xs Xm : Type} (g : CltTwoHopSurrogate Xs Xm)
    (x_s : Xs) (x_m x_m' : Xm) : Int :=
  g.eval x_s x_m' - g.eval x_s x_m

/-- True model causal intervention effect at intermediate layer `m`. -/
def trueCausalEffect {Xm : Type} (f2 : Xm → Int) (x_m x_m' : Xm) : Int :=
  f2 x_m' - f2 x_m

/-- **Exact Skip Cancellation Law**: Under any intermediate-layer intervention `x_m -> x_m'`
    holding early layer `x_s` fixed, the 1-hop skip shortcut `skip x_s` cancels identically. -/
theorem clt_skip_cancels_under_intermediate_patch {Xs Xm : Type}
    (g : CltTwoHopSurrogate Xs Xm) (x_s : Xs) (x_m x_m' : Xm) :
    g.causalEffect x_s x_m x_m' = g.med x_m' - g.med x_m := by
  simp only [CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval]
  omega

/-- **Theorem 1 (CLT 1-Hop Shortcut Non-Identifiability)**:
    For ANY 2-hop computation `f2 ∘ f1` that admits a non-trivial intermediate intervention
    (`f2 x_m' ≠ f2 (f1 x_s)`), there exist two CLT surrogates `gMed` and `gSkip` that:
    (a) both match the true model with zero observational error on every forward-pass input,
    (b) produce identical observational outputs everywhere, yet
    (c) strictly disagree on the causal intermediate-layer intervention (`gSkip` has zero
        mediated response and strictly positive path-patching defect). -/
theorem clt_shortcut_non_identifiability_general {Xs Xm : Type}
    (f1 : Xs → Xm) (f2 : Xm → Int) (x_s : Xs) (x_m' : Xm)
    (hwit : f2 x_m' ≠ f2 (f1 x_s)) :
    ∃ gMed gSkip : CltTwoHopSurrogate Xs Xm,
      ObsMatches f1 f2 gMed ∧
      ObsMatches f1 f2 gSkip ∧
      (∀ x : Xs, gMed.eval x (f1 x) = gSkip.eval x (f1 x)) ∧
      gMed.causalEffect x_s (f1 x_s) x_m' = trueCausalEffect f2 (f1 x_s) x_m' ∧
      gSkip.causalEffect x_s (f1 x_s) x_m' = 0 ∧
      gMed.causalEffect x_s (f1 x_s) x_m' ≠ gSkip.causalEffect x_s (f1 x_s) x_m' ∧
      0 < Int.natAbs (trueCausalEffect f2 (f1 x_s) x_m' - gSkip.causalEffect x_s (f1 x_s) x_m') := by
  refine ⟨⟨fun _ => 0, f2⟩, ⟨fun x => f2 (f1 x), fun _ => 0⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x; simp [CltTwoHopSurrogate.eval]
  · intro x; simp [CltTwoHopSurrogate.eval]
  · intro x; simp [CltTwoHopSurrogate.eval]
  · simp [CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval, trueCausalEffect]
  · simp [CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval]
  · simp only [CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval]
    omega
  · simp only [CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval, trueCausalEffect]
    omega

/-- Concrete hop-1 transition for the inhabited non-identifiability witness. -/
def witnessHop1 (x : Int) : Int := 2 * x + 1

/-- Concrete hop-2 readout for the inhabited non-identifiability witness. -/
def witnessHop2 (m : Int) : Int := 3 * m - 4

/-- Constructive concrete witness demonstrating that the hypotheses of
    `clt_shortcut_non_identifiability_general` are inhabited on a concrete 2-hop circuit. -/
theorem clt_shortcut_non_identifiability_concrete_witness :
    ∃ gMed gSkip : CltTwoHopSurrogate Int Int,
      ObsMatches witnessHop1 witnessHop2 gMed ∧
      ObsMatches witnessHop1 witnessHop2 gSkip ∧
      gSkip.causalEffect 2 (witnessHop1 2) 10 = 0 ∧
      trueCausalEffect witnessHop2 (witnessHop1 2) 10 = 15 ∧
      Int.natAbs
        (trueCausalEffect witnessHop2 (witnessHop1 2) 10 -
          gSkip.causalEffect 2 (witnessHop1 2) 10) = 15 := by
  refine ⟨⟨fun _ => 0, witnessHop2⟩, ⟨fun x => witnessHop2 (witnessHop1 x), fun _ => 0⟩,
    ?_, ?_, ?_, ?_, ?_⟩
  · intro x; simp [CltTwoHopSurrogate.eval]
  · intro x; simp [CltTwoHopSurrogate.eval]
  · simp [CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval]
  · simp [witnessHop1, witnessHop2, trueCausalEffect]
  · simp [witnessHop1, witnessHop2, CltTwoHopSurrogate.causalEffect,
      CltTwoHopSurrogate.eval, trueCausalEffect]

/-- **L1 Sparsity Shortcut Dominance Theorem**:
    When early feature activity `z_s >= 0` is already required to reconstruct layer `s`
    with zero MSE, reusing `z_s` via a 1-hop skip edge (`z_m = 0`) achieves strictly
    lower regularized CLT objective `mse + lam * (z_s + z_m)` than activating an
    intermediate feature `z_m > 0` for any positive sparsity penalty `lam > 0`. -/
theorem clt_l1_sparsity_shortcut_dominance (lam z_s z_m : Int)
    (hlam : 0 < lam) (hzm : 0 < z_m) :
    lam * (z_s + 0) < lam * (z_s + z_m) := by
  have h1 : lam * (z_s + z_m) - lam * (z_s + 0) = lam * z_m := by
    rw [Int.add_zero, Int.mul_add]
    omega
  have hpos : 0 < lam * z_m := Int.mul_pos hlam hzm
  omega

/-! ## Section 3: Path-Functoriality Faithfulness & Quotient-Kernel Factorization -/

/-- Exact commutation of a single-hop abstraction square `f2 ∘ phi1 = phi2 ∘ g1`. -/
def PathCommutes {X1 X2 Z1 Z2 : Type}
    (g1 : X1 → X2) (f2 : Z1 → Z2) (phi1 : X1 → Z1) (phi2 : X2 → Z2) : Prop :=
  ∀ x : X1, f2 (phi1 x) = phi2 (g1 x)

/-- Kernel refinement condition `ker(phi1) ⊆ ker(phi2 ∘ g1)`. -/
def KernelRefines {X1 X2 Z1 Z2 : Type}
    (g1 : X1 → X2) (phi1 : X1 → Z1) (phi2 : X2 → Z2) : Prop :=
  ∀ x x' : X1, phi1 x = phi1 x' → phi2 (g1 x) = phi2 (g1 x')

/-- **Quotient-Kernel Factorization (Forward & Backward)**:
    For a surjective encoder `phi1 : X1 -> Z1`, a commuting surrogate `f2 : Z1 -> Z2`
    satisfying `f2 ∘ phi1 = phi2 ∘ g1` exists if and only if `ker(phi1) ⊆ ker(phi2 ∘ g1)`. -/
theorem kernel_refines_iff_exists_factor {X1 X2 Z1 Z2 : Type}
    (g1 : X1 → X2) (phi1 : X1 → Z1) (phi2 : X2 → Z2)
    (hsurj : ∀ z : Z1, ∃ x : X1, phi1 x = z) :
    KernelRefines g1 phi1 phi2 ↔ ∃ f2 : Z1 → Z2, PathCommutes g1 f2 phi1 phi2 := by
  constructor
  · intro href
    let sec : Z1 → X1 := fun z => Classical.choose (hsurj z)
    have hsec : ∀ z : Z1, phi1 (sec z) = z := fun z => Classical.choose_spec (hsurj z)
    refine ⟨fun z => phi2 (g1 (sec z)), ?_⟩
    intro x
    exact href (sec (phi1 x)) x (hsec (phi1 x))
  · rintro ⟨f2, hcomm⟩ x x' heq
    rw [← hcomm x, ← hcomm x', heq]

/-- Uniqueness of the commuting factor when `phi1` is surjective. -/
theorem factor_unique_of_surjective {X1 X2 Z1 Z2 : Type}
    (g1 : X1 → X2) (phi1 : X1 → Z1) (phi2 : X2 → Z2)
    (hsurj : ∀ z : Z1, ∃ x : X1, phi1 x = z)
    (f2 f2' : Z1 → Z2)
    (h1 : PathCommutes g1 f2 phi1 phi2) (h2 : PathCommutes g1 f2' phi1 phi2) :
    ∀ z : Z1, f2 z = f2' z := by
  intro z
  rcases hsurj z with ⟨x, rfl⟩
  rw [h1 x, h2 x]

/-- **Two-Hop Functorial Composition**:
    If both single-hop squares commute, their multi-hop composition commutes identically. -/
theorem two_hop_functorial_composition {X0 X1 X2 Z0 Z1 Z2 : Type}
    (g1 : X0 → X1) (g2 : X1 → X2)
    (f1 : Z0 → Z1) (f2 : Z1 → Z2)
    (phi0 : X0 → Z0) (phi1 : X1 → Z1) (phi2 : X2 → Z2)
    (h1 : PathCommutes g1 f1 phi0 phi1) (h2 : PathCommutes g2 f2 phi1 phi2) :
    PathCommutes (fun x => g2 (g1 x)) (fun z => f2 (f1 z)) phi0 phi2 := by
  intro x
  dsimp only
  rw [h1 x, h2 (g1 x)]

/-- **Theorem 2 (Exact Path-Functoriality Faithfulness Condition)**:
    A cross-layer surrogate `g(x_s, x_m) = skip(x_s) + med(phi_m(x_m))` preserves EVERY
    intermediate-layer causal intervention (`x_m -> x_m'`) against `g_mt : Xm -> Int`
    if and only if `med ∘ phi_m` commutes with `g_mt` up to an additive constant gauge `c`. -/
theorem path_functoriality_iff_causal_preservation {Xs Xm Zm : Type}
    (x_s0 : Xs) (x_m0 : Xm)
    (g_mt : Xm → Int) (phi_m : Xm → Zm) (skip : Xs → Int) (med : Zm → Int) :
    let surr : CltTwoHopSurrogate Xs Xm := ⟨skip, fun xm => med (phi_m xm)⟩
    (∀ x_s : Xs, ∀ x_m x_m' : Xm,
        surr.causalEffect x_s x_m x_m' = trueCausalEffect g_mt x_m x_m') ↔
      ∃ c : Int, ∀ x_m : Xm, med (phi_m x_m) = g_mt x_m + c := by
  intro surr
  constructor
  · intro hall
    refine ⟨med (phi_m x_m0) - g_mt x_m0, ?_⟩
    intro x_m
    have h := hall x_s0 x_m0 x_m
    simp only [surr, CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval,
      trueCausalEffect] at h
    omega
  · rintro ⟨c, hgauge⟩ x_s x_m x_m'
    simp only [surr, CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval,
      trueCausalEffect]
    have h1 := hgauge x_m
    have h2 := hgauge x_m'
    omega

/-- **Corollary (Faithfulness Forces Constant 1-Hop Skip Shortcut)**:
    If a CLT surrogate BOTH matches observational outputs along `(x_s, f1 x_s)` AND
    preserves all intermediate-layer causal interventions, then its direct 1-hop skip
    shortcut `skip(x_s)` MUST be constant across all inputs `x_s` (zero shortcut variance). -/
theorem faithful_clt_forces_constant_skip {Xs Xm Zm : Type}
    (x_s0 : Xs) (x_m0 : Xm)
    (f1 : Xs → Xm) (g_mt : Xm → Int) (phi_m : Xm → Zm) (skip : Xs → Int) (med : Zm → Int)
    (hobs : ObsMatches f1 g_mt ⟨skip, fun xm => med (phi_m xm)⟩)
    (hcausal : ∀ x_s : Xs, ∀ x_m x_m' : Xm,
      (CltTwoHopSurrogate.mk skip (fun xm => med (phi_m xm))).causalEffect x_s x_m x_m' =
        trueCausalEffect g_mt x_m x_m') :
    ∀ x_s x_s' : Xs, skip x_s = skip x_s' := by
  have hiff :=
    (path_functoriality_iff_causal_preservation x_s0 x_m0 g_mt phi_m skip med).mp hcausal
  rcases hiff with ⟨c, hgauge⟩
  intro x_s x_s'
  have ho1 := hobs x_s
  have ho2 := hobs x_s'
  have hg1 := hgauge (f1 x_s)
  have hg2 := hgauge (f1 x_s')
  simp only [CltTwoHopSurrogate.eval] at ho1 ho2
  omega

/-- **Exact Path-Commutator Defect Bound**:
    If the single-hop path-commutator defect `|med(phi_m(x)) - g_mt(x)| <= eps` for all `x`,
    then every intermediate causal intervention defect is bounded by `2 * eps`. -/
theorem path_commutator_bounds_causal_defect {Xs Xm Zm : Type}
    (g_mt : Xm → Int) (phi_m : Xm → Zm) (skip : Xs → Int) (med : Zm → Int) (eps : Nat)
    (hcomm : ∀ x : Xm, Int.natAbs (med (phi_m x) - g_mt x) ≤ eps)
    (x_s : Xs) (x_m x_m' : Xm) :
    Int.natAbs
      ((CltTwoHopSurrogate.mk skip (fun xm => med (phi_m xm))).causalEffect x_s x_m x_m' -
        trueCausalEffect g_mt x_m x_m') ≤ 2 * eps := by
  have h1 := hcomm x_m'
  have h2 := hcomm x_m
  simp only [CltTwoHopSurrogate.causalEffect, CltTwoHopSurrogate.eval, trueCausalEffect]
  omega

/-! ## Section 4: Bilinear Q-K Low-Rank Pullback & Attention-Intervention Bounds -/

theorem dot_vecAdd_left {n : Nat} (u1 u2 v : Fin n → Int) :
    dot (vecAdd u1 u2) v = dot u1 v + dot u2 v := by
  unfold dot vecAdd
  rw [← finSum_add]
  exact finSum_congr (fun i => Int.add_mul (u1 i) (u2 i) (v i))

theorem dot_vecAdd_right {n : Nat} (u v1 v2 : Fin n → Int) :
    dot u (vecAdd v1 v2) = dot u v1 + dot u v2 := by
  unfold dot vecAdd
  rw [← finSum_add]
  exact finSum_congr (fun i => Int.mul_add (u i) (v1 i) (v2 i))

theorem dot_vecSub_right {n : Nat} (u v1 v2 : Fin n → Int) :
    dot u (vecSub v1 v2) = dot u v1 - dot u v2 := by
  unfold dot vecSub
  rw [← finSum_sub]
  exact finSum_congr (fun i => Int.mul_sub (u i) (v1 i) (v2 i))

theorem matVec_vecAdd {m n : Nat} (A : Fin m → Fin n → Int) (v1 v2 : Fin n → Int) :
    matVec A (vecAdd v1 v2) = vecAdd (matVec A v1) (matVec A v2) := by
  funext i
  exact dot_vecAdd_right (A i) v1 v2

theorem matVec_matSub {m n : Nat} (A B : Fin m → Fin n → Int) (v : Fin n → Int) :
    matVec (matSub A B) v = vecSub (matVec A v) (matVec B v) := by
  funext i
  unfold matVec matSub vecSub dot
  rw [← finSum_sub]
  exact finSum_congr (fun j => Int.sub_mul (A i j) (B i j) (v j))

theorem matVec_matMul {m k n : Nat} (A : Fin m → Fin k → Int) (B : Fin k → Fin n → Int)
    (v : Fin n → Int) :
    matVec (matMul A B) v = matVec A (matVec B v) := by
  funext i
  unfold matVec matMul dot
  calc finSum n (fun j => finSum k (fun t => A i t * B t j) * v j)
      = finSum n (fun j => finSum k (fun t => A i t * B t j * v j)) :=
        finSum_congr (fun j => (finSum_mul_right (fun t => A i t * B t j) (v j)).symm)
    _ = finSum k (fun t => finSum n (fun j => A i t * B t j * v j)) :=
        finSum_swap (fun j t => A i t * B t j * v j)
    _ = finSum k (fun t => finSum n (fun j => A i t * (B t j * v j))) :=
        finSum_congr (fun t => finSum_congr (fun j => Int.mul_assoc (A i t) (B t j) (v j)))
    _ = finSum k (fun t => A i t * finSum n (fun j => B t j * v j)) :=
        finSum_congr (fun t => finSum_mul_left (A i t) (fun j => B t j * v j))

/-- Adjoint identity `dot (A u) w = dot u (A^T w)`. -/
theorem dot_matVec_transpose {m n : Nat} (A : Fin m → Fin n → Int)
    (u : Fin n → Int) (w : Fin m → Int) :
    dot (matVec A u) w = dot u (matVec (matTranspose A) w) := by
  unfold dot matVec matTranspose
  calc finSum m (fun i => finSum n (fun j => A i j * u j) * w i)
      = finSum m (fun i => finSum n (fun j => A i j * u j * w i)) :=
        finSum_congr (fun i => (finSum_mul_right (fun j => A i j * u j) (w i)).symm)
    _ = finSum n (fun j => finSum m (fun i => A i j * u j * w i)) :=
        finSum_swap (fun i j => A i j * u j * w i)
    _ = finSum n (fun j => finSum m (fun i => u j * (A i j * w i))) :=
        finSum_congr (fun j => finSum_congr (fun i => by
          calc A i j * u j * w i
              = u j * A i j * w i := by rw [Int.mul_comm (A i j) (u j)]
            _ = u j * (A i j * w i) := by rw [Int.mul_assoc]))
    _ = finSum n (fun j => u j * finSum m (fun i => A i j * w i)) :=
        finSum_congr (fun j => finSum_mul_left (u j) (fun i => A i j * w i))

/-- **Exact Bilinear Q-K Pullback Identity**:
    Evaluating `(W_Q (D u))^T (W_K (D v))` in residual space equals the factored feature-space
    bilinear form `u^T (A^T C) v` with `A = W_Q D` and `C = W_K D`, without ever forming the
    ambient `d x d` operator `W_Q^T W_K` or the dense `F x F` matrix. -/
theorem bilinear_qk_pullback_exact {dh d F : Nat}
    (W_Q W_K : Fin dh → Fin d → Int) (D : Fin d → Fin F → Int)
    (u v : Fin F → Int) :
    dot (matVec W_Q (matVec D u)) (matVec W_K (matVec D v)) =
      bilinear (matMul (matTranspose (matMul W_Q D)) (matMul W_K D)) u v := by
  unfold bilinear
  rw [← matVec_matMul W_Q D u, ← matVec_matMul W_K D v]
  rw [dot_matVec_transpose (matMul W_Q D) u (matVec (matMul W_K D) v)]
  rw [← matVec_matMul (matTranspose (matMul W_Q D)) (matMul W_K D) v]

/-- **Exact Low-Rank O(F * r) Evaluation Identity**:
    For rank-`r` factors `P, Q : Fin F -> Fin r -> Int`, the `O(F * r)` inner product
    `dot (P^T u) (Q^T v)` equals the dense `O(F^2)` bilinear form `u^T (P Q^T) v`. -/
theorem low_rank_factor_eval_eq {F r : Nat}
    (P Q : Fin F → Fin r → Int) (u v : Fin F → Int) :
    dot (matVec (matTranspose P) u) (matVec (matTranspose Q) v) =
      bilinear (matMul P (matTranspose Q)) u v := by
  unfold bilinear
  have htr : matTranspose (matTranspose P) = P := by rfl
  rw [dot_matVec_transpose (matTranspose P) u (matVec (matTranspose Q) v)]
  rw [htr, ← matVec_matMul P (matTranspose Q) v]

/-- **Theorem 3a (Low-Rank Bilinear Q-K Pullback Approximation Bound)**:
    For any exact bilinear interaction matrix `G` and rank-`r` factorization `(P, Q)`,
    the squared error between `u^T G v` and the O(F * r) factored evaluation
    `dot (P^T u) (Q^T v)` is bounded by `||G - P Q^T||_F^2 * ||u||_2^2 * ||v||_2^2`. -/
theorem low_rank_bilinear_error_bound {F r : Nat}
    (G : Fin F → Fin F → Int) (P Q : Fin F → Fin r → Int)
    (u v : Fin F → Int) :
    let err := bilinear G u v - dot (matVec (matTranspose P) u) (matVec (matTranspose Q) v)
    err * err ≤ frobNormSq (matSub G (matMul P (matTranspose Q))) * normSq u * normSq v := by
  intro err
  have hEq : err = bilinear (matSub G (matMul P (matTranspose Q))) u v := by
    dsimp [err]
    rw [low_rank_factor_eval_eq P Q u v]
    unfold bilinear
    rw [matVec_matSub, dot_vecSub_right]
  rw [hEq]
  exact bilinear_sq_le_frob (matSub G (matMul P (matTranspose Q))) u v

/-- **Exact Joint Query-Key Causal Intervention Decomposition**:
    Under a simultaneous query-feature patch `u -> u + du` and key-feature patch `v -> v + dv`,
    the exact attention-logit shift splits into query-only, key-only, and a genuine
    second-order bilinear cross-term `du^T G dv` invisible to frozen-attention surrogates. -/
theorem bilinear_intervention_exact_decomp {F : Nat}
    (G : Fin F → Fin F → Int) (u du v dv : Fin F → Int) :
    bilinear G (vecAdd u du) (vecAdd v dv) - bilinear G u v =
      bilinear G du v + bilinear G u dv + bilinear G du dv := by
  unfold bilinear
  rw [matVec_vecAdd G v dv]
  rw [dot_vecAdd_left u du (vecAdd (matVec G v) (matVec G dv))]
  rw [dot_vecAdd_right u (matVec G v) (matVec G dv)]
  rw [dot_vecAdd_right du (matVec G v) (matVec G dv)]
  omega

/-- **Theorem 3b (Low-Rank Query-Feature Attention-Logit Intervention Bound)**:
    When intervening on a query feature `u -> u + du` at fixed key `v`, the exact attention-logit
    intervention shift error of the O(F * r) factored pullback is bounded by
    `||G - P Q^T||_F^2 * ||du||_2^2 * ||v||_2^2`. -/
theorem low_rank_query_intervention_error_bound {F r : Nat}
    (G : Fin F → Fin F → Int) (P Q : Fin F → Fin r → Int)
    (u du v : Fin F → Int) :
    let dTrue := bilinear G (vecAdd u du) v - bilinear G u v
    let dApprox :=
      dot (matVec (matTranspose P) (vecAdd u du)) (matVec (matTranspose Q) v) -
      dot (matVec (matTranspose P) u) (matVec (matTranspose Q) v)
    (dTrue - dApprox) * (dTrue - dApprox) ≤
      frobNormSq (matSub G (matMul P (matTranspose Q))) * normSq du * normSq v := by
  intro dTrue dApprox
  have hT : dTrue = bilinear G du v := by
    dsimp [dTrue]
    unfold bilinear
    rw [dot_vecAdd_left u du (matVec G v)]
    omega
  have hA : dApprox = dot (matVec (matTranspose P) du) (matVec (matTranspose Q) v) := by
    dsimp [dApprox]
    rw [matVec_vecAdd (matTranspose P) u du, dot_vecAdd_left]
    omega
  rw [hT, hA]
  exact low_rank_bilinear_error_bound G P Q du v

/-- **Theorem 3c (Low-Rank Key-Feature Attention-Logit Intervention Bound)**:
    Symmetrically, when intervening on a key feature `v -> v + dv` at fixed query `u`,
    the attention-logit shift error is bounded by `||G - P Q^T||_F^2 * ||u||_2^2 * ||dv||_2^2`. -/
theorem low_rank_key_intervention_error_bound {F r : Nat}
    (G : Fin F → Fin F → Int) (P Q : Fin F → Fin r → Int)
    (u v dv : Fin F → Int) :
    let dTrue := bilinear G u (vecAdd v dv) - bilinear G u v
    let dApprox :=
      dot (matVec (matTranspose P) u) (matVec (matTranspose Q) (vecAdd v dv)) -
      dot (matVec (matTranspose P) u) (matVec (matTranspose Q) v)
    (dTrue - dApprox) * (dTrue - dApprox) ≤
      frobNormSq (matSub G (matMul P (matTranspose Q))) * normSq u * normSq dv := by
  intro dTrue dApprox
  have hT : dTrue = bilinear G u dv := by
    dsimp [dTrue]
    unfold bilinear
    rw [matVec_vecAdd G v dv, dot_vecAdd_right]
    omega
  have hA : dApprox = dot (matVec (matTranspose P) u) (matVec (matTranspose Q) dv) := by
    dsimp [dApprox]
    rw [matVec_vecAdd (matTranspose Q) v dv, dot_vecAdd_right]
    omega
  rw [hT, hA]
  exact low_rank_bilinear_error_bound G P Q u dv

/-- **Storage Complexity Separation**:
    Whenever `2 * r < F` and `0 < F`, factored rank-`r` bilinear storage `2 * F * r`
    is strictly smaller than naive dense pairwise storage `F * F`. -/
theorem low_rank_storage_strictly_smaller (F r : Nat) (hF : 0 < F) (hr : 2 * r < F) :
    2 * F * r < F * F := by
  have h1 : 2 * F * r = F * (2 * r) := by
    calc 2 * F * r
        = (F * 2) * r := by rw [Nat.mul_comm 2 F]
      _ = F * (2 * r) := by rw [Nat.mul_assoc]
  rw [h1]
  exact Nat.mul_lt_mul_of_pos_left hr hF

end CltFaithfulnessQkRouting
