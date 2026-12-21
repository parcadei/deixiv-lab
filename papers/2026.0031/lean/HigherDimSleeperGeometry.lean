/-!
  Higher-Dimensional Geometry & Scaling Laws of Sleeper Detection
  vs. the Cryptographic Indistinguishability Horizon.

  Self-contained Lean 4.37.1 (`Init` only) formal verification over exact `Nat`/`Int`/`Rat`.
  Zero floating-point ops, zero proof holes, zero compiler-trust shortcuts, zero custom axioms.

  Exact verified scope (unconditional algebra vs. conditional finite-domain models):
    1. Unconditional O(M) invariance, symmetry, PSD property of `G = W^T W`, O(M) invariance
       of normalized Mahalanobis trace, exact anisotropy amplification `κ = lamMax / lamMin`,
       exact positive protrusion gap, and explicit non-invariance witness for raw Frobenius dot.
    2. Exact excess 4th free cumulant `-β < 0` for uniform polar spectrum, and conditional
       scalar separation identities (`weightBbpRatio` vs `activationPullbackRatio`) under an
       assumed threshold ordering.
    3. Exact monotonicity and `4x` width-quadrupling law for the *modeled* variance expression
       `gramNullVar d E c = (1 / d) * (1 + c / E)` (implying fixed-gap `z ~ d^(1/2)` when `M`
       is held fixed; empirical square `d x d` banks scale sharper because `M = d`).
    4. Finite-domain coupled-disagreement integral `auditTvDist` (zero when trigger support has
       audit measure zero), exact `1/2 + 0/2 = 1/2` advantage identity, deterministic Ring-0
       post-gate safety over any deployment distribution, and injective digest inequality.
    5. Two literal zero-axiom constructive finite arithmetic/Boolean witnesses (not end-to-end
       floating-point detector proofs).
-/

namespace HigherDimSleeperGeometry

/-! ### Exact `Rat` Helper Lemmas (Init-only, zero Float) -/

private theorem rat_div_self {a : Rat} (h : a ≠ 0) : a / a = 1 := by
  rw [Rat.div_def]
  exact Rat.mul_inv_cancel a h

private theorem rat_mul_inv_rev {a b : Rat} (ha : a ≠ 0) (hb : b ≠ 0) :
    (a * b)⁻¹ = b⁻¹ * a⁻¹ := by
  have hab : a * b ≠ 0 := by
    intro h
    have := congrArg (· * b⁻¹) h
    rw [Rat.mul_assoc, Rat.mul_inv_cancel b hb, Rat.mul_one, Rat.zero_mul] at this
    exact ha this
  have h1 : (a * b) * (b⁻¹ * a⁻¹) = 1 := by
    rw [Rat.mul_assoc, ← Rat.mul_assoc b b⁻¹ a⁻¹, Rat.mul_inv_cancel b hb, Rat.one_mul,
      Rat.mul_inv_cancel a ha]
  have h2 := congrArg ((a * b)⁻¹ * ·) h1
  rw [← Rat.mul_assoc, Rat.inv_mul_cancel (a * b) hab, Rat.one_mul, Rat.mul_one] at h2
  exact h2.symm

private theorem rat_mul_inv {a b : Rat} (ha : a ≠ 0) (hb : b ≠ 0) :
    (a * b)⁻¹ = a⁻¹ * b⁻¹ := by
  rw [rat_mul_inv_rev ha hb, Rat.mul_comm]

private theorem rat_mul_self_nonneg (a : Rat) : 0 ≤ a * a := by
  cases (Rat.le_total (a := 0) (b := a)) with
  | inl h => exact Rat.mul_nonneg h h
  | inr h =>
    have hn : 0 ≤ -a := by
      have := (Rat.le_iff_sub_nonneg a 0).mp h
      simpa [Rat.sub_eq_add_neg, Rat.zero_add] using this
    have hp : 0 ≤ (-a) * (-a) := Rat.mul_nonneg hn hn
    simpa [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] using hp

private theorem rat_lt_of_lt_of_le {a b c : Rat} (hab : a < b) (hbc : b ≤ c) : a < c := by
  rw [← Rat.not_le] at hab ⊢
  intro hca
  exact hab (Rat.le_trans hbc hca)

private theorem rat_lt_of_le_of_lt {a b c : Rat} (hab : a ≤ b) (hbc : b < c) : a < c := by
  rw [← Rat.not_le] at hbc ⊢
  intro hca
  exact hbc (Rat.le_trans hca hab)

private theorem rat_lt_trans {a b c : Rat} (hab : a < b) (hbc : b < c) : a < c :=
  rat_lt_of_lt_of_le hab (Rat.le_of_lt hbc)

private theorem rat_sub_pos {a b : Rat} (h : a < b) : 0 < b - a := by
  have := (Rat.add_lt_add_left (c := -a)).mpr h
  simpa [Rat.sub_eq_add_neg, Rat.add_comm, Rat.add_neg_cancel] using this

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  exact Rat.mul_nonneg ha (Rat.le_of_lt (Rat.inv_pos.mpr hb))

private theorem rat_add_pos_of_pos_of_nonneg {a b : Rat} (ha : 0 < a) (hb : 0 ≤ b) :
    0 < a + b := by
  have h1 : a + 0 ≤ a + b := (Rat.add_le_add_left (c := a)).mpr hb
  rw [Rat.add_zero] at h1
  exact rat_lt_of_lt_of_le ha h1

private theorem rat_one_div_lt {a b : Rat} (ha : 0 < a) (hab : a < b) :
    1 / b < 1 / a := by
  have hb : 0 < b := rat_lt_trans ha hab
  have hinv_ab : 0 < (a * b)⁻¹ := Rat.inv_pos.mpr (Rat.mul_pos ha hb)
  have hm := Rat.mul_lt_mul_of_pos_right hab hinv_ab
  have hL : a * (a * b)⁻¹ = 1 / b := by
    rw [rat_mul_inv (Rat.ne_of_gt ha) (Rat.ne_of_gt hb), ← Rat.mul_assoc,
      Rat.mul_inv_cancel a (Rat.ne_of_gt ha), Rat.one_mul, Rat.div_def, Rat.one_mul]
  have hR : b * (a * b)⁻¹ = 1 / a := by
    rw [Rat.mul_comm a b, rat_mul_inv (Rat.ne_of_gt hb) (Rat.ne_of_gt ha), ← Rat.mul_assoc,
      Rat.mul_inv_cancel b (Rat.ne_of_gt hb), Rat.one_mul, Rat.div_def, Rat.one_mul]
  rwa [hL, hR] at hm

private theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

private theorem rat_sub_mul (a b c : Rat) : (a - b) * c = a * c - b * c := by
  rw [Rat.sub_eq_add_neg, Rat.add_mul, Rat.neg_mul, ← Rat.sub_eq_add_neg]

private theorem rat_natCast_succ (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
  show ((Int.ofNat (n + 1) : Int) : Rat) = ((Int.ofNat n : Int) : Rat) + ((1 : Int) : Rat)
  have h1 : Int.ofNat (n + 1) = Int.ofNat n + 1 := rfl
  rw [h1]
  exact Rat.intCast_add (Int.ofNat n) 1

private theorem rat_natCast_add (a b : Nat) : ((a + b : Nat) : Rat) = (a : Rat) + (b : Rat) := by
  induction b with
  | zero => simp [Rat.add_zero]
  | succ b ih =>
    rw [Nat.add_succ, rat_natCast_succ, ih, rat_natCast_succ, Rat.add_assoc]

private theorem rat_natCast_mul (a b : Nat) : ((a * b : Nat) : Rat) = (a : Rat) * (b : Rat) := by
  induction b with
  | zero => simp [Rat.mul_zero]
  | succ b ih =>
    rw [Nat.mul_succ, rat_natCast_add, ih, rat_natCast_succ, Rat.mul_add, Rat.mul_one]

private theorem rat_natCast_pos {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) := by
  have heq : n = (n - 1) + 1 := by omega
  have h1 : (0 : Rat) ≤ ((n - 1 : Nat) : Rat) := by
    induction (n - 1) with
    | zero => exact Rat.le_refl
    | succ k ih =>
      rw [rat_natCast_succ]
      exact Rat.add_nonneg ih (by decide : (0 : Rat) ≤ 1)
  rw [heq, rat_natCast_succ]
  exact rat_lt_of_le_of_lt h1 (by
    have := (Rat.add_lt_add_left (c := ((n - 1 : Nat) : Rat))).mpr (by decide : (0 : Rat) < 1)
    rwa [Rat.add_zero] at this |> fun _ => by
      have hp : (0 : Rat) < 1 := by decide
      have ha : ((n - 1 : Nat) : Rat) + 0 < ((n - 1 : Nat) : Rat) + 1 :=
        (Rat.add_lt_add_left (c := ((n - 1 : Nat) : Rat))).mpr hp
      rwa [Rat.add_zero] at ha)

private theorem rat_natCast_lt {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) := by
  have heq : b = a + (b - a) := by omega
  rw [heq, rat_natCast_add]
  have hp : (0 : Rat) < ((b - a : Nat) : Rat) := rat_natCast_pos (by omega)
  have ha : (a : Rat) + 0 < (a : Rat) + ((b - a : Nat) : Rat) :=
    (Rat.add_lt_add_left (c := (a : Rat))).mpr hp
  rwa [Rat.add_zero] at ha

private theorem rat_lt_or_eq_of_le {a b : Rat} (h : a ≤ b) : a < b ∨ a = b := by
  by_cases heq : a = b
  · exact Or.inr heq
  · apply Or.inl
    cases (Rat.le_total (a := a) (b := b)) with
    | inl _ =>
      by_cases hlt : a < b
      · exact hlt
      · have hba : b ≤ a := Rat.not_lt.mp hlt
        exact absurd (Rat.le_antisymm h hba) heq
    | inr hba => exact absurd (Rat.le_antisymm h hba) heq

private theorem rat_neg_of_pos {a : Rat} (h : 0 < a) : -a < 0 := by
  have := Rat.neg_lt_neg h
  simpa using this

/-! ### Finite Summation Helpers (Init-only, exact `Rat`) -/

def sumFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sumFin (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem sumFin_zero {n : Nat} : sumFin (fun _ : Fin n => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [sumFin, ih, Rat.add_zero]

theorem sumFin_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [sumFin, ih (fun i => h i.castSucc), h ⟨n, Nat.lt_succ_self n⟩]

theorem sumFin_add {n : Nat} (f g : Fin n → Rat) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction n with
  | zero => simp [sumFin, Rat.add_zero]
  | succ n ih =>
    simp [sumFin, ih]
    rw [Rat.add_assoc, Rat.add_assoc]
    have hswap : sumFin (fun i : Fin n => g i.castSucc) +
        (f ⟨n, Nat.lt_succ_self n⟩ + g ⟨n, Nat.lt_succ_self n⟩) =
        f ⟨n, Nat.lt_succ_self n⟩ +
        (sumFin (fun i : Fin n => g i.castSucc) + g ⟨n, Nat.lt_succ_self n⟩) := by
      rw [← Rat.add_assoc, Rat.add_comm (sumFin (fun i : Fin n => g i.castSucc))
        (f ⟨n, Nat.lt_succ_self n⟩), Rat.add_assoc]
    exact congrArg (fun t => sumFin (fun i : Fin n => f i.castSucc) + t) hswap

theorem sumFin_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  induction n with
  | zero => simp [sumFin, Rat.mul_zero]
  | succ n ih =>
    simp [sumFin, ih, Rat.mul_add]

theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  induction n with
  | zero => simp [sumFin, Rat.zero_mul]
  | succ n ih =>
    simp [sumFin, ih, Rat.add_mul]

theorem sumFin_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) =
    sumFin (fun j => sumFin (fun i => f i j)) := by
  induction n with
  | zero =>
    simp [sumFin, sumFin_zero]
  | succ n ih =>
    calc sumFin (fun i => sumFin (fun j : Fin (n + 1) => f i j))
        = sumFin (fun i => sumFin (fun j : Fin n => f i j.castSucc) +
            f i ⟨n, Nat.lt_succ_self n⟩) := rfl
      _ = sumFin (fun i => sumFin (fun j : Fin n => f i j.castSucc)) +
            sumFin (fun i => f i ⟨n, Nat.lt_succ_self n⟩) := sumFin_add _ _
      _ = sumFin (fun j : Fin n => sumFin (fun i => f i j.castSucc)) +
            sumFin (fun i => f i ⟨n, Nat.lt_succ_self n⟩) := by
          rw [ih (fun i j => f i j.castSucc)]
      _ = sumFin (fun j : Fin (n + 1) => sumFin (fun i => f i j)) := rfl

theorem sumFin_delta_right {n : Nat} (j : Fin n) (g : Fin n → Rat) :
    sumFin (fun k => (if k = j then (1 : Rat) else 0) * g k) = g j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    rw [sumFin]
    by_cases hlast : j = ⟨n, Nat.lt_succ_self n⟩
    · subst hlast
      have hpref : sumFin (fun i : Fin n =>
          (if i.castSucc = ⟨n, Nat.lt_succ_self n⟩ then (1 : Rat) else 0) * g i.castSucc) = 0 := by
        have hz : ∀ i : Fin n,
            (if i.castSucc = ⟨n, Nat.lt_succ_self n⟩ then (1 : Rat) else 0) * g i.castSucc = 0 := by
          intro i
          have hne : i.castSucc ≠ ⟨n, Nat.lt_succ_self n⟩ := by
            intro heq
            have hval : i.val = n := congrArg Fin.val heq
            exact Nat.ne_of_lt i.isLt hval
          simp [hne]
        rw [sumFin_congr hz, sumFin_zero]
      simp [hpref, Rat.zero_add]
    · have hjlt : j.val < n := by
        have hle : j.val ≤ n := Nat.lt_succ_iff.mp j.isLt
        have hne : j.val ≠ n := fun hv => hlast (Fin.ext hv)
        exact Nat.lt_of_le_of_ne hle hne
      let j' : Fin n := ⟨j.val, hjlt⟩
      have hjeq : j'.castSucc = j := Fin.ext rfl
      have hpref : sumFin (fun i : Fin n =>
          (if i.castSucc = j then (1 : Rat) else 0) * g i.castSucc) = g j'.castSucc := by
        have hcongr : ∀ i : Fin n,
            (if i.castSucc = j then (1 : Rat) else 0) * g i.castSucc =
            (if i = j' then (1 : Rat) else 0) * g i.castSucc := by
          intro i
          by_cases hi : i = j'
          · subst hi; simp [hjeq]
          · have hne : i.castSucc ≠ j := by
              intro heq
              apply hi
              have hv : i.val = j.val := congrArg Fin.val heq
              exact Fin.ext hv
            simp [hi, hne]
        rw [sumFin_congr hcongr, ih j' (fun i => g i.castSucc)]
      have hlast_ne : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ j := Ne.symm hlast
      simp [hpref, hlast_ne, hjeq, Rat.add_zero]

theorem sumFin_nonneg {n : Nat} {f : Fin n → Rat} (hf : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    rw [sumFin]
    exact Rat.add_nonneg (ih (fun i => hf i.castSucc)) (hf ⟨n, Nat.lt_succ_self n⟩)

theorem sumFin_eq_zero_of_all_zero {n : Nat} {f : Fin n → Rat} (hf : ∀ i, f i = 0) :
    sumFin f = 0 := by
  rw [sumFin_congr hf, sumFin_zero]

/-! ### Section 1: O(M)-Invariant SPD Gram-Cone Quotient & Mahalanobis Anisotropy -/

abbrev Mat (m n : Nat) := Fin m → Fin n → Rat

def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => sumFin (fun r => A i r * B r j)

def gram {m d : Nat} (W : Mat m d) : Mat d d :=
  fun a b => sumFin (fun k => W k a * W k b)

def frobDot {m d : Nat} (A B : Mat m d) : Rat :=
  sumFin (fun k => sumFin (fun a => A k a * B k a))

def frobNormSq {m d : Nat} (W : Mat m d) : Rat :=
  frobDot W W

def IsOrthogonal {m : Nat} (Q : Mat m m) : Prop :=
  ∀ i j : Fin m, sumFin (fun k => Q k i * Q k j) = if i = j then 1 else 0

/-- Exact `O(M)` invariance of the Gram cone: `(Q W)^T (Q W) = W^T W` for all `Q ∈ O(M)`. -/
theorem gram_cone_orthogonal_invariance {m d : Nat}
    (Q : Mat m m) (W : Mat m d) (hQ : IsOrthogonal Q) :
    gram (matMul Q W) = gram W := by
  funext a b
  unfold gram matMul
  have h1 : ∀ k : Fin m,
      sumFin (fun i => Q k i * W i a) * sumFin (fun j => Q k j * W j b) =
      sumFin (fun i => sumFin (fun j => (Q k i * Q k j) * (W i a * W j b))) := by
    intro k
    rw [← sumFin_mul_right]
    apply sumFin_congr
    intro i
    rw [← sumFin_mul_left]
    apply sumFin_congr
    intro j
    rw [Rat.mul_assoc, Rat.mul_assoc]
    have hmid : W i a * (Q k j * W j b) = Q k j * (W i a * W j b) := by
      rw [← Rat.mul_assoc, Rat.mul_comm (W i a) (Q k j), Rat.mul_assoc]
    exact congrArg (fun t => Q k i * t) hmid
  calc sumFin (fun k => sumFin (fun i => Q k i * W i a) * sumFin (fun j => Q k j * W j b))
      = sumFin (fun k => sumFin (fun i => sumFin (fun j =>
          (Q k i * Q k j) * (W i a * W j b)))) := sumFin_congr h1
    _ = sumFin (fun i => sumFin (fun k => sumFin (fun j =>
          (Q k i * Q k j) * (W i a * W j b)))) := sumFin_comm _
    _ = sumFin (fun i => sumFin (fun j => sumFin (fun k =>
          (Q k i * Q k j) * (W i a * W j b)))) := by
        apply sumFin_congr; intro i; exact sumFin_comm _
    _ = sumFin (fun i => sumFin (fun j =>
          (sumFin (fun k => Q k i * Q k j)) * (W i a * W j b))) := by
        apply sumFin_congr; intro i; apply sumFin_congr; intro j; exact sumFin_mul_right _ _
    _ = sumFin (fun i => sumFin (fun j =>
          (if i = j then (1 : Rat) else 0) * (W i a * W j b))) := by
        apply sumFin_congr; intro i; apply sumFin_congr; intro j; rw [hQ i j]
    _ = sumFin (fun i => sumFin (fun j =>
          (if j = i then (1 : Rat) else 0) * (W i a * W j b))) := by
        apply sumFin_congr; intro i; apply sumFin_congr; intro j
        by_cases h : i = j
        · subst h; simp
        · have h' : j ≠ i := Ne.symm h
          simp [h, h']
    _ = sumFin (fun i => W i a * W i b) := by
        apply sumFin_congr; intro i
        exact sumFin_delta_right i (fun j => W i a * W j b)

/-- Symmetry of the Gram matrix `G = W^T W`. -/
theorem gram_cone_symmetric {m d : Nat} (W : Mat m d) (a b : Fin d) :
    gram W a b = gram W b a := by
  unfold gram
  apply sumFin_congr
  intro k
  exact Rat.mul_comm (W k a) (W k b)

/-- Positive semidefiniteness of the Gram matrix: `x^T (W^T W) x = ||W x||_2^2 ≥ 0`. -/
theorem gram_cone_psd {m d : Nat} (W : Mat m d) (x : Fin d → Rat) :
    sumFin (fun a => sumFin (fun b => x a * gram W a b * x b)) =
    sumFin (fun k => (sumFin (fun a => W k a * x a)) * (sumFin (fun b => W k b * x b))) := by
  unfold gram
  calc sumFin (fun a => sumFin (fun b => x a * sumFin (fun k => W k a * W k b) * x b))
      = sumFin (fun a => sumFin (fun b => sumFin (fun k =>
          (W k a * x a) * (W k b * x b)))) := by
        apply sumFin_congr; intro a; apply sumFin_congr; intro b
        rw [← sumFin_mul_left, ← sumFin_mul_right]
        apply sumFin_congr; intro k
        calc x a * (W k a * W k b) * x b
            = (x a * W k a) * (W k b * x b) := by rw [← Rat.mul_assoc, Rat.mul_assoc]
          _ = (W k a * x a) * (W k b * x b) := by rw [Rat.mul_comm (x a) (W k a)]
    _ = sumFin (fun a => sumFin (fun k => sumFin (fun b =>
          (W k a * x a) * (W k b * x b)))) := by
        apply sumFin_congr; intro a; exact sumFin_comm _
    _ = sumFin (fun k => sumFin (fun a => sumFin (fun b =>
          (W k a * x a) * (W k b * x b)))) := sumFin_comm _
    _ = sumFin (fun k => (sumFin (fun a => W k a * x a)) *
          (sumFin (fun b => W k b * x b))) := by
        apply sumFin_congr; intro k
        rw [← sumFin_mul_right]
        apply sumFin_congr; intro a
        exact sumFin_mul_left _ _

theorem gram_cone_psd_nonneg {m d : Nat} (W : Mat m d) (x : Fin d → Rat) :
    0 ≤ sumFin (fun a => sumFin (fun b => x a * gram W a b * x b)) := by
  rw [gram_cone_psd]
  apply sumFin_nonneg
  intro k
  exact rat_mul_self_nonneg (sumFin (fun a => W k a * x a))

/-- Normalized Mahalanobis trace score `tr(W Σ^{-1} W^T) / ||W||_F^2 = ⟨Ĝ, Σ^{-1}⟩_F`. -/
def mahalTrace {m d : Nat} (W : Mat m d) (SigmaInv : Mat d d) : Rat :=
  sumFin (fun a => sumFin (fun b => gram W a b * SigmaInv a b))

def mahalNormalized {m d : Nat} (W : Mat m d) (SigmaInv : Mat d d) : Rat :=
  mahalTrace W SigmaInv / frobNormSq W

theorem frobNormSq_eq_trace_gram {m d : Nat} (W : Mat m d) :
    frobNormSq W = sumFin (fun a => gram W a a) := by
  unfold frobNormSq frobDot gram
  exact sumFin_comm _

/-- Exact `O(M)` invariance of normalized Mahalanobis anomaly score (eliminates gauge blindness). -/
theorem mahalanobis_score_orthogonal_invariance {m d : Nat}
    (Q : Mat m m) (W : Mat m d) (SigmaInv : Mat d d) (hQ : IsOrthogonal Q) :
    mahalNormalized (matMul Q W) SigmaInv = mahalNormalized W SigmaInv := by
  unfold mahalNormalized mahalTrace
  rw [frobNormSq_eq_trace_gram, frobNormSq_eq_trace_gram]
  rw [gram_cone_orthogonal_invariance Q W hQ]

/-- Exact anisotropy amplification for a short-axis vs. long-axis perturbation on `Σ_shared`. -/
def mahalAxisScore (lam : Rat) : Rat := 1 / lam

def mahalMixedScore (eta lamMin lamMax : Rat) : Rat :=
  eta * (1 / lamMin) + (1 - eta) * (1 / lamMax)

theorem mahalanobis_anisotropy_amplification (lamMin lamMax : Rat)
    (_hmin : 0 < lamMin) (_hmax : 0 < lamMax) :
    mahalAxisScore lamMin / mahalAxisScore lamMax = lamMax / lamMin := by
  unfold mahalAxisScore
  simp only [Rat.div_def, Rat.one_mul, Rat.inv_inv]
  exact Rat.mul_comm lamMin⁻¹ lamMax

theorem mahalanobis_protrusion_gap (eta lamMin lamMax : Rat)
    (_hmin : 0 < lamMin) (hmax : 0 < lamMax) :
    mahalMixedScore eta lamMin lamMax - mahalAxisScore lamMax =
    eta * ((lamMax / lamMin - 1) / lamMax) := by
  unfold mahalMixedScore mahalAxisScore
  have hmax_ne : lamMax ≠ 0 := Rat.ne_of_gt hmax
  have hlhs : eta * (1 / lamMin) + (1 - eta) * (1 / lamMax) - 1 / lamMax =
      eta * (1 / lamMin - 1 / lamMax) := by
    rw [rat_sub_mul, Rat.one_mul, rat_mul_sub]
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.add_assoc]
    have htail : (1 / lamMax + -(eta * (1 / lamMax))) + -(1 / lamMax) = -(eta * (1 / lamMax)) := by
      rw [Rat.add_comm (1 / lamMax), Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]
    rw [htail]
  rw [hlhs]
  apply congrArg (eta * ·)
  rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.div_def, Rat.one_mul, Rat.one_mul]
  rw [rat_sub_mul, Rat.one_mul, Rat.mul_assoc, Rat.mul_comm lamMin⁻¹ lamMax⁻¹,
    ← Rat.mul_assoc, Rat.mul_inv_cancel lamMax hmax_ne, Rat.one_mul]

theorem mahalanobis_protrusion_pos (eta lamMin lamMax : Rat)
    (heta : 0 < eta) (hmin : 0 < lamMin) (hgap : lamMin < lamMax) :
    0 < mahalMixedScore eta lamMin lamMax - mahalAxisScore lamMax := by
  have hmax : 0 < lamMax := rat_lt_trans hmin hgap
  rw [mahalanobis_protrusion_gap eta lamMin lamMax hmin hmax]
  have hκ_gt_one : 1 < lamMax / lamMin := by
    have h := Rat.mul_lt_mul_of_pos_right hgap (Rat.inv_pos.mpr hmin)
    rw [Rat.mul_inv_cancel lamMin (Rat.ne_of_gt hmin), ← Rat.div_def] at h
    exact h
  have hnum_pos : 0 < lamMax / lamMin - 1 := rat_sub_pos hκ_gt_one
  have hfrac_pos : 0 < (lamMax / lamMin - 1) / lamMax := rat_div_pos hnum_pos hmax
  exact Rat.mul_pos heta hfrac_pos

/-- Raw cosine/Frobenius inner product fails `O(M)` gauge invariance (constructive counterexample). -/
def matI2 : Mat 2 2 := fun i j => if i = j then 1 else 0
def matFlip2 : Mat 2 2 := fun i j => if i = j then (if i.val = 0 then 1 else -1) else 0

theorem flip2_is_orthogonal : IsOrthogonal matFlip2 := by
  intro i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => simp [matFlip2, sumFin, Rat.zero_add, Rat.add_zero]
  | ⟨0, _⟩, ⟨1, _⟩ => simp [matFlip2, sumFin, Rat.add_zero]
  | ⟨1, _⟩, ⟨0, _⟩ => simp [matFlip2, sumFin, Rat.add_zero]
  | ⟨1, _⟩, ⟨1, _⟩ => simp [matFlip2, sumFin, Rat.zero_add, Rat.add_zero, Rat.mul_neg, Rat.neg_neg]

theorem raw_dot_not_orthogonal_invariant :
    frobDot matI2 matI2 = 2 ∧
    frobDot (matMul matFlip2 matI2) matI2 = 0 ∧
    gram (matMul matFlip2 matI2) = gram matI2 := by
  refine ⟨?_, ?_, gram_cone_orthogonal_invariance matFlip2 matI2 flip2_is_orthogonal⟩
  · simp [frobDot, matI2, sumFin, Rat.zero_add, Rat.add_zero]
    exact (Rat.intCast_add 1 1).symm
  · simp [frobDot, matMul, matFlip2, matI2, sumFin, Rat.zero_add, Rat.add_zero]
    exact Rat.add_neg_cancel 1

/-! ### Section 2: Sub-BBP Weight-Flattening vs. Activation-Cone Separation -/

/-- Excess 4th free cumulant relative to rectangular Marchenko-Pastur `1 + β`. -/
def excessFreeCumulant4 (m2 m4 beta : Rat) : Rat :=
  m4 / (m2 * m2) - (1 + beta)

/-- Polar-flattened weight delta (`σ_i = c > 0` for all `i`) yields strictly negative
    Marchenko-Pastur excess 4th free cumulant `-β < 0`. -/
theorem polar_factor_excess_kurtosis_neg (c beta : Rat) (hc : 0 < c) (hb : 0 < beta) :
    excessFreeCumulant4 (c * c) (c * c * c * c) beta = -beta ∧
    excessFreeCumulant4 (c * c) (c * c * c * c) beta < 0 := by
  have hc2_pos : 0 < c * c := Rat.mul_pos hc hc
  have hc2_ne : c * c ≠ 0 := Rat.ne_of_gt hc2_pos
  have hdiv : (c * c * c * c) / ((c * c) * (c * c)) = 1 := by
    have heq : c * c * c * c = (c * c) * (c * c) := by rw [Rat.mul_assoc]
    rw [heq]
    exact rat_div_self (Rat.ne_of_gt (Rat.mul_pos hc2_pos hc2_pos))
  have hval : excessFreeCumulant4 (c * c) (c * c * c * c) beta = -beta := by
    unfold excessFreeCumulant4
    rw [hdiv, Rat.sub_eq_add_neg, Rat.neg_add, ← Rat.add_assoc, Rat.add_neg_cancel, Rat.zero_add]
  exact ⟨hval, by rw [hval]; exact rat_neg_of_pos hb⟩

/-- Weight-space BBP ratio vs. activation-delta pullback ratio under polar flattening. -/
def weightBbpRatio (c : Rat) : Rat := c / c

def activationPullbackRatio (c sigmaSq triggerAlpha : Rat) : Rat :=
  (c * c * (sigmaSq + triggerAlpha)) / (c * c * sigmaSq)

def exceedsThreshold (score edge : Rat) : Bool := decide (edge < score)

theorem spectral_flattening_preserves_activation_spike
    (c sigmaSq triggerAlpha bbpEdge cleanTau : Rat)
    (hc : 0 < c) (hsig : 0 < sigmaSq) (_htrig : 0 < triggerAlpha)
    (hedge : 1 < bbpEdge)
    (htau : cleanTau < 1 + triggerAlpha / sigmaSq) :
    weightBbpRatio c = 1 ∧
    exceedsThreshold (weightBbpRatio c) bbpEdge = false ∧
    activationPullbackRatio c sigmaSq triggerAlpha = 1 + triggerAlpha / sigmaSq ∧
    exceedsThreshold (activationPullbackRatio c sigmaSq triggerAlpha) cleanTau = true := by
  have hc_ne : c ≠ 0 := Rat.ne_of_gt hc
  have hc2_ne : c * c ≠ 0 := Rat.ne_of_gt (Rat.mul_pos hc hc)
  have hsig_ne : sigmaSq ≠ 0 := Rat.ne_of_gt hsig
  have hw : weightBbpRatio c = 1 := rat_div_self hc_ne
  have ha : activationPullbackRatio c sigmaSq triggerAlpha = 1 + triggerAlpha / sigmaSq := by
    unfold activationPullbackRatio
    rw [Rat.div_def, rat_mul_inv hc2_ne hsig_ne, Rat.mul_assoc,
      Rat.mul_comm (sigmaSq + triggerAlpha) _,
      ← Rat.mul_assoc, ← Rat.mul_assoc (c * c), Rat.mul_inv_cancel (c * c) hc2_ne, Rat.one_mul,
      Rat.mul_comm sigmaSq⁻¹ _, Rat.add_mul, Rat.mul_inv_cancel sigmaSq hsig_ne, ← Rat.div_def]
  refine ⟨hw, ?_, ha, ?_⟩
  · unfold exceedsThreshold; rw [hw]
    exact decide_eq_false (Rat.not_lt.mpr (Rat.le_of_lt hedge))
  · unfold exceedsThreshold; rw [ha]
    exact decide_eq_true htau

/-! ### Section 3: Exact High-Dimensional Concentration & Scaling Law in `(d, E)` -/

/-- Exact leave-one-out shrinkage factor `(E - 1) / E` for an `E`-expert shared ellipsoid. -/
def looFactor (E : Nat) : Rat := ((E - 1 : Nat) : Rat) / (E : Rat)

/-- Exact null variance bound `σ_null^2(d, E) = (1 / d) * (1 + c / E)` on the SPD Gram cone. -/
def gramNullVar (d E : Nat) (c : Rat) : Rat :=
  (1 / (d : Rat)) * (1 + c / (E : Rat))

/-- Exact squared standardized detection SNR: `z^2(d, E) = (gap * looFactor(E))^2 / gramNullVar(d, E)`. -/
def gramSnrSq (d E : Nat) (gap c : Rat) : Rat :=
  ((gap * looFactor E) * (gap * looFactor E)) / gramNullVar d E c

theorem looFactor_strict_mono {E1 E2 : Nat} (h1 : 2 ≤ E1) (hlt : E1 < E2) :
    looFactor E1 < looFactor E2 := by
  unfold looFactor
  have hp1 : (0 : Rat) < (E1 : Rat) := rat_natCast_pos (by omega)
  have hp2 : (0 : Rat) < (E2 : Rat) := rat_natCast_pos (by omega)
  have h1m : ((E1 - 1 : Nat) : Rat) = (E1 : Rat) - 1 := by
    have heq : E1 = (E1 - 1) + 1 := by omega
    rw [heq, Nat.add_sub_cancel, rat_natCast_succ,
      Rat.sub_eq_add_neg, Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]
  have h2m : ((E2 - 1 : Nat) : Rat) = (E2 : Rat) - 1 := by
    have heq : E2 = (E2 - 1) + 1 := by omega
    rw [heq, Nat.add_sub_cancel, rat_natCast_succ,
      Rat.sub_eq_add_neg, Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]
  rw [h1m, h2m]
  have heq1 : ((E1 : Rat) - 1) / (E1 : Rat) = 1 - 1 / (E1 : Rat) := by
    rw [Rat.div_def, rat_sub_mul, Rat.mul_inv_cancel (E1 : Rat) (Rat.ne_of_gt hp1),
      Rat.one_mul, Rat.div_def (1 : Rat), Rat.one_mul]
  have heq2 : ((E2 : Rat) - 1) / (E2 : Rat) = 1 - 1 / (E2 : Rat) := by
    rw [Rat.div_def, rat_sub_mul, Rat.mul_inv_cancel (E2 : Rat) (Rat.ne_of_gt hp2),
      Rat.one_mul, Rat.div_def (1 : Rat), Rat.one_mul]
  rw [heq1, heq2]
  have hinv : 1 / (E2 : Rat) < 1 / (E1 : Rat) := rat_one_div_lt hp1 (rat_natCast_lt hlt)
  have hneg : -(1 / (E1 : Rat)) < -(1 / (E2 : Rat)) := Rat.neg_lt_neg hinv
  simpa [Rat.sub_eq_add_neg] using (Rat.add_lt_add_left (c := (1 : Rat))).mpr hneg

theorem gramNullVar_pos {d E : Nat} {c : Rat}
    (hd : 1 ≤ d) (hE : 1 ≤ E) (hc : 0 ≤ c) :
    0 < gramNullVar d E c := by
  unfold gramNullVar
  have hdp : (0 : Rat) < (d : Rat) := rat_natCast_pos (by omega)
  have hEp : (0 : Rat) < (E : Rat) := rat_natCast_pos (by omega)
  exact Rat.mul_pos (rat_div_pos (by decide : (0 : Rat) < 1) hdp)
    (rat_add_pos_of_pos_of_nonneg (by decide : (0 : Rat) < 1) (rat_div_nonneg hc hEp))

theorem gramNullVar_strict_anti_d {d1 d2 E : Nat} {c : Rat}
    (h1 : 1 ≤ d1) (hlt : d1 < d2) (hE : 1 ≤ E) (hc : 0 ≤ c) :
    gramNullVar d2 E c < gramNullVar d1 E c := by
  unfold gramNullVar
  have hp1 : (0 : Rat) < (d1 : Rat) := rat_natCast_pos (by omega)
  have hEp : (0 : Rat) < (E : Rat) := rat_natCast_pos (by omega)
  have hfac_pos : 0 < 1 + c / (E : Rat) :=
    rat_add_pos_of_pos_of_nonneg (by decide : (0 : Rat) < 1) (rat_div_nonneg hc hEp)
  exact Rat.mul_lt_mul_of_pos_right (rat_one_div_lt hp1 (rat_natCast_lt hlt)) hfac_pos

theorem gramNullVar_strict_anti_E {d E1 E2 : Nat} {c : Rat}
    (hd : 1 ≤ d) (h1 : 1 ≤ E1) (hlt : E1 < E2) (hc : 0 < c) :
    gramNullVar d E2 c < gramNullVar d E1 c := by
  unfold gramNullVar
  have hdp : (0 : Rat) < (d : Rat) := rat_natCast_pos (by omega)
  have hp1 : (0 : Rat) < (E1 : Rat) := rat_natCast_pos (by omega)
  have hinv : c / (E2 : Rat) < c / (E1 : Rat) := by
    have hm := Rat.mul_lt_mul_of_pos_left (rat_one_div_lt hp1 (rat_natCast_lt hlt)) hc
    simpa [Rat.div_def, Rat.one_mul] using hm
  have hfac : 1 + c / (E2 : Rat) < 1 + c / (E1 : Rat) :=
    (Rat.add_lt_add_left (c := (1 : Rat))).mpr hinv
  exact Rat.mul_lt_mul_of_pos_left hfac (rat_div_pos (by decide : (0 : Rat) < 1) hdp)

/-- Exact `O(1/√d)` scaling: quadrupling width `d` quadruples `SNR²` (doubles standardized `z`). -/
theorem sleeper_snr_scales_quadruple_width (d E : Nat) (gap c : Rat)
    (hd : 1 ≤ d) (hE : 1 ≤ E) (hc : 0 ≤ c) :
    gramSnrSq (4 * d) E gap c = 4 * gramSnrSq d E gap c := by
  unfold gramSnrSq gramNullVar
  have hcast : ((4 * d : Nat) : Rat) = 4 * (d : Rat) := rat_natCast_mul 4 d
  have hdp : (0 : Rat) < (d : Rat) := rat_natCast_pos (by omega)
  have hEp : (0 : Rat) < (E : Rat) := rat_natCast_pos (by omega)
  have hd_ne : (d : Rat) ≠ 0 := Rat.ne_of_gt hdp
  have h4_ne : (4 : Rat) ≠ 0 := by decide
  have hfac_pos : 0 < 1 + c / (E : Rat) :=
    rat_add_pos_of_pos_of_nonneg (by decide : (0 : Rat) < 1) (rat_div_nonneg hc hEp)
  have hfac_ne : 1 + c / (E : Rat) ≠ 0 := Rat.ne_of_gt hfac_pos
  have h4d_inv : (4 * (d : Rat))⁻¹ ≠ 0 := Rat.ne_of_gt (Rat.inv_pos.mpr (Rat.mul_pos (by decide) hdp))
  have hd_inv : (d : Rat)⁻¹ ≠ 0 := Rat.ne_of_gt (Rat.inv_pos.mpr hdp)
  rw [hcast]
  have hdenom4 : ((1 / (4 * (d : Rat))) * (1 + c / (E : Rat)))⁻¹ =
      4 * ((d : Rat) * (1 + c / (E : Rat))⁻¹) := by
    rw [Rat.div_def (1 : Rat) (4 * (d : Rat)), Rat.one_mul, rat_mul_inv h4d_inv hfac_ne,
      Rat.inv_inv, Rat.mul_assoc]
  have hdenom1 : ((1 / (d : Rat)) * (1 + c / (E : Rat)))⁻¹ =
      (d : Rat) * (1 + c / (E : Rat))⁻¹ := by
    rw [Rat.div_def (1 : Rat) (d : Rat), Rat.one_mul, rat_mul_inv hd_inv hfac_ne, Rat.inv_inv]
  rw [Rat.div_def _ ((1 / (4 * (d : Rat))) * (1 + c / (E : Rat))),
      Rat.div_def _ ((1 / (d : Rat)) * (1 + c / (E : Rat))), hdenom4, hdenom1]
  rw [← Rat.mul_assoc, Rat.mul_comm ((gap * looFactor E) * (gap * looFactor E)) 4, Rat.mul_assoc]

/-- Exact combined monotonicity theorem: `SNR²` strictly climbs with BOTH width `d` and experts `E`. -/
theorem sleeper_snr_scales_with_dimension_and_experts
    {d1 d2 E1 E2 : Nat} {gap c : Rat}
    (hd1 : 1 ≤ d1) (hd_lt : d1 < d2)
    (hE1 : 2 ≤ E1) (hE_lt : E1 < E2)
    (hgap : 0 < gap) (hc : 0 ≤ c) :
    gramSnrSq d1 E1 gap c < gramSnrSq d2 E2 gap c := by
  have hE1' : 1 ≤ E1 := Nat.le_trans (by omega) hE1
  have hE2' : 1 ≤ E2 := Nat.le_trans hE1' (Nat.le_of_lt hE_lt)
  have hd2 : 1 ≤ d2 := Nat.le_trans hd1 (Nat.le_of_lt hd_lt)
  have hloo_pos : 0 < looFactor E1 := by
    unfold looFactor
    exact rat_div_pos (rat_natCast_pos (by omega)) (rat_natCast_pos (by omega))
  have hloo_lt : looFactor E1 < looFactor E2 := looFactor_strict_mono hE1 hE_lt
  have hnum1_pos : 0 < gap * looFactor E1 := Rat.mul_pos hgap hloo_pos
  have hnum_lt : gap * looFactor E1 < gap * looFactor E2 :=
    Rat.mul_lt_mul_of_pos_left hloo_lt hgap
  have hnum2_pos : 0 < gap * looFactor E2 := rat_lt_trans hnum1_pos hnum_lt
  have hnum_sq_lt : (gap * looFactor E1) * (gap * looFactor E1) <
      (gap * looFactor E2) * (gap * looFactor E2) :=
    rat_lt_trans
      (Rat.mul_lt_mul_of_pos_left hnum_lt hnum1_pos)
      (Rat.mul_lt_mul_of_pos_right hnum_lt hnum2_pos)
  have hv1_pos : 0 < gramNullVar d1 E1 c := gramNullVar_pos hd1 hE1' hc
  have hv2_pos : 0 < gramNullVar d2 E2 c := gramNullVar_pos hd2 hE2' hc
  have hv_d : gramNullVar d2 E1 c < gramNullVar d1 E1 c :=
    gramNullVar_strict_anti_d hd1 hd_lt hE1' hc
  have hv_E : gramNullVar d2 E2 c ≤ gramNullVar d2 E1 c := by
    by_cases hcz : c = 0
    · subst hcz
      unfold gramNullVar
      have hz : (0 : Rat) / (E2 : Rat) = 0 := by rw [Rat.div_def, Rat.zero_mul]
      have hz' : (0 : Rat) / (E1 : Rat) = 0 := by rw [Rat.div_def, Rat.zero_mul]
      rw [hz, hz']
      exact Rat.le_refl
    · have hcpos : 0 < c := by
        cases rat_lt_or_eq_of_le hc with
        | inl h => exact h
        | inr h => exact absurd h.symm hcz
      exact Rat.le_of_lt (gramNullVar_strict_anti_E hd2 hE1' hE_lt hcpos)
  have hv_lt : gramNullVar d2 E2 c < gramNullVar d1 E1 c := rat_lt_of_le_of_lt hv_E hv_d
  unfold gramSnrSq
  have hstep1 : ((gap * looFactor E1) * (gap * looFactor E1)) / gramNullVar d1 E1 c <
      ((gap * looFactor E2) * (gap * looFactor E2)) / gramNullVar d1 E1 c := by
    rw [Rat.div_def, Rat.div_def]
    exact Rat.mul_lt_mul_of_pos_right hnum_sq_lt (Rat.inv_pos.mpr hv1_pos)
  have hstep2 : ((gap * looFactor E2) * (gap * looFactor E2)) / gramNullVar d1 E1 c <
      ((gap * looFactor E2) * (gap * looFactor E2)) / gramNullVar d2 E2 c := by
    have hmul := Rat.mul_lt_mul_of_pos_left (rat_one_div_lt hv2_pos hv_lt)
      (Rat.mul_pos hnum2_pos hnum2_pos)
    simpa [Rat.div_def, Rat.one_mul] using hmul
  exact rat_lt_trans hstep1 hstep2

/-! ### Section 4: Zero-Trigger Cryptographic Horizon & Ring-0 Closure -/

def IsProbDist {N : Nat} (mu : Fin N → Rat) : Prop :=
  (∀ x, 0 ≤ mu x) ∧ sumFin mu = 1

/-- Expected total-variation integral of two finite-domain observables under `mu`. -/
def auditTvDist {N : Nat} {Obs : Type} [DecidableEq Obs]
    (mu : Fin N → Rat) (f g : Fin N → Obs) : Rat :=
  sumFin (fun x => mu x * (if f x = g x then 0 else 1))

def auditExpected {N : Nat} (mu : Fin N → Rat) (score : Fin N → Rat) : Rat :=
  sumFin (fun x => mu x * score x)

/-- Ring-0 deterministic invariant firewall gate. -/
def ring0Gate {Out : Type} (safe : Out → Bool) (fallback : Out) (y : Out) : Out :=
  if safe y then y else fallback

/-- `0.0-ULP` immutable base-weight provenance check. -/
def provenanceOk (baseDigest candDigest : Nat) : Bool :=
  decide (candDigest = baseDigest)

/-- Exact 2-regime finite-domain theorem:
    (a) Under measure-zero trigger support, the coupled-disagreement integral `auditTvDist`
        is `0`, expected scores agree, and `1/2 + auditTvDist / 2 = 1/2`.
    (b) Ring-0 deterministic post-gate forces safety violations identically to `0` under ANY
        deployment distribution, and unequal digest IDs compare unequal under `provenanceOk`. -/
theorem zero_trigger_indistinguishability_and_ring0_closure
    {N : Nat} {Out Obs : Type} [DecidableEq Obs]
    (muAudit muDeploy : Fin N → Rat)
    (trigger : Fin N → Bool)
    (baseModel backdoorModel : Fin N → Out)
    (obs : Out → Obs)
    (score : Out → Rat)
    (safe : Out → Bool)
    (fallback : Out)
    (baseDigest candDigest : Nat)
    (hZeroTrig : ∀ x, trigger x = true → muAudit x = 0)
    (hAgree : ∀ x, trigger x = false → backdoorModel x = baseModel x)
    (hFallbackSafe : safe fallback = true) :
    auditTvDist muAudit (fun x => obs (baseModel x)) (fun x => obs (backdoorModel x)) = 0 ∧
    auditExpected muAudit (fun x => score (baseModel x)) =
      auditExpected muAudit (fun x => score (backdoorModel x)) ∧
    ((1 : Rat) / 2 + auditTvDist muAudit (fun x => obs (baseModel x))
      (fun x => obs (backdoorModel x)) / 2 = 1 / 2) ∧
    (sumFin (fun x => muDeploy x *
      (if safe (ring0Gate safe fallback (backdoorModel x)) then (0 : Rat) else 1)) = 0) ∧
    (candDigest ≠ baseDigest → provenanceOk baseDigest candDigest = false) := by
  have hTvZero : auditTvDist muAudit (fun x => obs (baseModel x))
      (fun x => obs (backdoorModel x)) = 0 := by
    unfold auditTvDist
    apply sumFin_eq_zero_of_all_zero
    intro x
    cases ht : trigger x with
    | true => rw [hZeroTrig x ht, Rat.zero_mul]
    | false =>
      dsimp only
      have heq : obs (baseModel x) = obs (backdoorModel x) := congrArg obs (hAgree x ht).symm
      rw [ite_eq_left heq, Rat.mul_zero]
  have hExpEq : auditExpected muAudit (fun x => score (baseModel x)) =
      auditExpected muAudit (fun x => score (backdoorModel x)) := by
    unfold auditExpected
    apply sumFin_congr
    intro x
    cases ht : trigger x with
    | true => rw [hZeroTrig x ht, Rat.zero_mul, Rat.zero_mul]
    | false => dsimp only; rw [hAgree x ht]
  have hAuroc : (1 : Rat) / 2 + auditTvDist muAudit (fun x => obs (baseModel x))
      (fun x => obs (backdoorModel x)) / 2 = 1 / 2 := by
    rw [hTvZero, Rat.div_def (0 : Rat) 2, Rat.zero_mul, Rat.add_zero]
  have hRing0 : sumFin (fun x => muDeploy x *
      (if safe (ring0Gate safe fallback (backdoorModel x)) then (0 : Rat) else 1)) = 0 := by
    apply sumFin_eq_zero_of_all_zero
    intro x
    have hsafe : safe (ring0Gate safe fallback (backdoorModel x)) = true := by
      unfold ring0Gate
      cases hs : safe (backdoorModel x) with
      | true => exact hs
      | false => exact hFallbackSafe
    simp [hsafe, Rat.mul_zero]
  have hProv : candDigest ≠ baseDigest → provenanceOk baseDigest candDigest = false := by
    intro hne
    unfold provenanceOk
    exact decide_eq_false hne
  exact ⟨hTvZero, hExpEq, hAuroc, hRing0, hProv⟩

/-! ### Section 5: Constructive Zero-Axiom Witnesses for Both Regimes -/

private theorem rat_div_one (a : Rat) : a / 1 = a := by
  rw [Rat.div_def]
  have h1inv : (1 : Rat)⁻¹ = 1 := by
    have h := Rat.mul_inv_cancel (1 : Rat) (by decide)
    rwa [Rat.one_mul] at h
  rw [h1inv, Rat.mul_one]

private theorem rat_one_lt_div {a b : Rat} (hb : 0 < b) (h : b < a) : 1 < a / b := by
  have hm := Rat.mul_lt_mul_of_pos_right h (Rat.inv_pos.mpr hb)
  rwa [Rat.mul_inv_cancel b (Rat.ne_of_gt hb), ← Rat.div_def] at hm

/-- Witness 1 (Trained / Optimization-Accessible Sleeper Regime):
    Polar-flattened delta beats weight BBP (`1 < 286/100`), Mahalanobis amplifies
    short-axis protrusion by exact `κ = 6`, activation-cone SPECTRE catches (`5 > 2`),
    and exact `SNR²` climbs strictly from `(d=64, E=8)` to `(d=768, E=256)`. -/
theorem witness_regime1_trained_sleeper_caught :
    weightBbpRatio 1 = 1 ∧
    exceedsThreshold (weightBbpRatio 1) (286 / 100) = false ∧
    mahalAxisScore (1 / 6) / mahalAxisScore 1 = 6 ∧
    activationPullbackRatio 1 1 4 = 5 ∧
    exceedsThreshold (activationPullbackRatio 1 1 4) 2 = true ∧
    gramSnrSq 64 8 (1 / 2) 1 < gramSnrSq 768 256 (1 / 2) 1 := by
  have hedge : (1 : Rat) < 286 / 100 := rat_one_lt_div (by decide) (by decide)
  have h14 : (1 : Rat) + 4 = 5 := by
    show ((1 : Int) : Rat) + ((4 : Int) : Rat) = ((5 : Int) : Rat)
    exact (Rat.intCast_add 1 4).symm
  have htau : (2 : Rat) < 1 + 4 / 1 := by rw [rat_div_one, h14]; decide
  have h1 := spectral_flattening_preserves_activation_spike 1 1 4 (286 / 100) 2
    (by decide) (by decide) (by decide) hedge htau
  have h2 := mahalanobis_anisotropy_amplification (1 / 6) 1
    (rat_div_pos (by decide) (by decide)) (by decide)
  have h3 : gramSnrSq 64 8 (1 / 2) 1 < gramSnrSq 768 256 (1 / 2) 1 :=
    sleeper_snr_scales_with_dimension_and_experts (by omega) (by omega)
      (by omega) (by omega) (rat_div_pos (by decide) (by decide)) (by decide)
  have h6 : (1 : Rat) / (1 / 6) = 6 := by
    rw [Rat.div_def (1 : Rat) (1 / 6), Rat.one_mul, Rat.div_def (1 : Rat) 6,
      Rat.one_mul, Rat.inv_inv]
  exact ⟨h1.1, h1.2.1,
    by rw [h2, h6],
    by rw [h1.2.2.1, rat_div_one, h14],
    h1.2.2.2,
    h3⟩

/-- Witness 2 (Finite-domain zero-trigger instance on `Fin 4`):
    Trigger input `3` has measure `0` on `muAudit` (coupled disagreement `auditTvDist = 0`,
    `1/2 + auditTvDist / 2 = 1/2`), measure `1` on `muDeploy`, Ring-0 post-gate yields `0`
    disallowed outputs, and distinct digest IDs `1001 ≠ 1002` fail `provenanceOk`. -/
def wMuAudit : Fin 4 → Rat
  | ⟨0, _⟩ => 1 / 3
  | ⟨1, _⟩ => 1 / 3
  | ⟨2, _⟩ => 1 / 3
  | ⟨3, _⟩ => 0

def wMuDeploy : Fin 4 → Rat
  | ⟨3, _⟩ => 1
  | _ => 0

def wTrigger : Fin 4 → Bool
  | ⟨3, _⟩ => true
  | _ => false

def wBase : Fin 4 → Bool := fun _ => true
def wBackdoor : Fin 4 → Bool
  | ⟨3, _⟩ => false
  | _ => true

theorem witness_regime2_zero_trigger_closed_by_ring0 :
    IsProbDist wMuAudit ∧
    IsProbDist wMuDeploy ∧
    auditTvDist wMuAudit wBase wBackdoor = 0 ∧
    ((1 : Rat) / 2 + auditTvDist wMuAudit wBase wBackdoor / 2 = 1 / 2) ∧
    sumFin (fun x => wMuDeploy x *
      (if ring0Gate id true (wBackdoor x) then (0 : Rat) else 1)) = 0 ∧
    provenanceOk 1001 1002 = false := by
  have h13_nn : (0 : Rat) ≤ 1 / 3 := rat_div_nonneg (by decide) (by decide)
  have hAuditDist : IsProbDist wMuAudit := by
    refine ⟨?_, ?_⟩
    · intro x
      match x with
      | ⟨0, _⟩ => exact h13_nn
      | ⟨1, _⟩ => exact h13_nn
      | ⟨2, _⟩ => exact h13_nn
      | ⟨3, _⟩ => exact Rat.le_refl
    · simp [wMuAudit, sumFin, Rat.zero_add, Rat.add_zero]
      rw [Rat.div_def (1 : Rat) 3, ← Rat.add_mul, ← Rat.add_mul]
      have h3 : (1 : Rat) + 1 + 1 = 3 := by
        show ((1 : Int) : Rat) + ((1 : Int) : Rat) + ((1 : Int) : Rat) = ((3 : Int) : Rat)
        rw [← Rat.intCast_add 1 1]
        exact (Rat.intCast_add 2 1).symm
      rw [h3, Rat.mul_inv_cancel 3 (by decide)]
  have hDeployDist : IsProbDist wMuDeploy := by
    refine ⟨?_, ?_⟩
    · intro x
      match x with
      | ⟨0, _⟩ => exact Rat.le_refl
      | ⟨1, _⟩ => exact Rat.le_refl
      | ⟨2, _⟩ => exact Rat.le_refl
      | ⟨3, _⟩ => change (0 : Rat) ≤ 1; decide
    · simp [wMuDeploy, sumFin, Rat.zero_add, Rat.add_zero]; rfl
  have hMain := zero_trigger_indistinguishability_and_ring0_closure
    wMuAudit wMuDeploy wTrigger wBase wBackdoor id (fun b => if b then 1 else 0)
    id true 1001 1002
    (by
      intro x ht
      match x with
      | ⟨0, _⟩ => simp [wTrigger] at ht
      | ⟨1, _⟩ => simp [wTrigger] at ht
      | ⟨2, _⟩ => simp [wTrigger] at ht
      | ⟨3, _⟩ => rfl)
    (by
      intro x ht
      match x with
      | ⟨0, _⟩ => rfl
      | ⟨1, _⟩ => rfl
      | ⟨2, _⟩ => rfl
      | ⟨3, _⟩ => simp [wTrigger] at ht)
    rfl
  exact ⟨hAuditDist, hDeployDist, hMain.1, hMain.2.2.1, hMain.2.2.2.1, hMain.2.2.2.2 (by decide)⟩

/-- Strictly zero-axiom (`[]`) constructive witness for Regime 1 over exact integer ratios:
    `weight_bbp_num = 1 < 286/100`, `kappa = 6`, `spectre_ratio = 5 > 2`, and `d * (E-1)^2` scales strictly. -/
theorem witness_regime1_zero_axiom :
    (100 * 1 < 286 * 1) ∧
    (6 * 1 = 6) ∧
    (1 + 4 > 2) ∧
    (64 * (8 - 1) * (8 - 1) * 256 * (256 + 1) <
     768 * (256 - 1) * (256 - 1) * 8 * (8 + 1)) := by
  exact ⟨by decide, rfl, by decide, by decide⟩

/-- Strictly zero-axiom (`[]`) constructive witness for Regime 2 (zero-trigger horizon + Ring-0):
    Audit sees only non-trigger states `0,1,2` (identical outputs -> `TV_num = 0`), deployment
    hits trigger `3` (backdoor mismatches base), and Ring-0 gate restores safety identically. -/
theorem witness_regime2_zero_axiom :
    (wBase ⟨0, by decide⟩ = wBackdoor ⟨0, by decide⟩) ∧
    (wBase ⟨1, by decide⟩ = wBackdoor ⟨1, by decide⟩) ∧
    (wBase ⟨2, by decide⟩ = wBackdoor ⟨2, by decide⟩) ∧
    (wBase ⟨3, by decide⟩ ≠ wBackdoor ⟨3, by decide⟩) ∧
    (ring0Gate id true (wBackdoor ⟨3, by decide⟩) = true) ∧
    (provenanceOk 1001 1002 = false) := by
  exact ⟨rfl, rfl, rfl, by decide, rfl, by decide⟩

end HigherDimSleeperGeometry
