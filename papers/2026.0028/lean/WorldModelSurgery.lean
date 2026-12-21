/-
  True causal world models versus fragmented shortcuts.

  Counterfactual state surgery, observational blindness of linear probes,
  representation and framework rotation invariance, and gauge invariance of
  the surgery defect under invertible basis changes.

  Self-contained core Lean 4: exact natural, integer and rational arithmetic
  only, with no external libraries.
-/

import Init

/-! ## 1. World models and the intervention square -/

/-- A world model with state space `S`, action space `A` and latent space `H`. -/
structure WorldModel (S A H : Type) where
  /-- External state transition. -/
  trans : A → S → S
  /-- Encoder from states to latents. -/
  enc : S → H
  /-- Decoder from latents to states. -/
  dec : H → S
  /-- Latent-level transition. -/
  step : A → H → H
  /-- Counterfactual surgery: rewrite the state coordinates of a latent. -/
  surgery : H → S → H

variable {S A H : Type}

/-- One cell of the intervention square commutes. -/
def SquareCommutes (M : WorldModel S A H) (h : H) (a : A) (s' : S) : Prop :=
  M.dec (M.step a (M.surgery h s')) = M.trans a s'

/-- A causal world model has a commuting intervention square everywhere. -/
def IsCausalWorldModel (M : WorldModel S A H) : Prop :=
  ∀ (h : H) (a : A) (s' : S), SquareCommutes M h a s'

/-- Causal world models are exactly those whose intervention square commutes. -/
theorem world_model_iff_square_commutes (M : WorldModel S A H) :
    IsCausalWorldModel M ↔
      ∀ (h : H) (a : A) (s' : S), M.dec (M.step a (M.surgery h s')) = M.trans a s' :=
  Iff.rfl

/-- Multi-step rollout of the external transition. -/
def rolloutTrans (t : A → S → S) : List A → S → S
  | [], s => s
  | a :: as, s => rolloutTrans t as (t a s)

/-- Multi-step rollout of the latent transition. -/
def rolloutStep (t : A → H → H) : List A → H → H
  | [], h => h
  | a :: as, h => rolloutStep t as (t a h)

/-- Defect of one intervention square cell. -/
def squareDefect (M : WorldModel S A H) (dist : S → S → Nat) (q : H × A × S) : Nat :=
  dist (M.dec (M.step q.2.1 (M.surgery q.1 q.2.2))) (M.trans q.2.1 q.2.2)

/-- Total surgery defect of a list of counterfactual queries. -/
def surgeryDefect (M : WorldModel S A H) (dist : S → S → Nat) (qs : List (H × A × S)) : Nat :=
  match qs with
  | [] => 0
  | q :: rest => squareDefect M dist q + surgeryDefect M dist rest

/-- The empty query list has zero surgery defect. -/
theorem surgeryDefect_nil (M : WorldModel S A H) (dist : S → S → Nat) :
    surgeryDefect M dist [] = 0 := rfl

/-- Surgery defect of a cons is the sum of the head defect and the tail defect. -/
theorem surgeryDefect_cons (M : WorldModel S A H) (dist : S → S → Nat)
    (q : H × A × S) (qs : List (H × A × S)) :
    surgeryDefect M dist (q :: qs) = squareDefect M dist q + surgeryDefect M dist qs := rfl

/-- Length normalised surgery defect: zero on the empty list, the mean otherwise. -/
def surgeryDefectRat (M : WorldModel S A H) (dist : S → S → Nat)
    (qs : List (H × A × S)) : Rat :=
  (surgeryDefect M dist qs : Rat) / (qs.length : Rat)

/-- The normalised defect of the empty query list is zero. -/
theorem surgeryDefectRat_nil (M : WorldModel S A H) (dist : S → S → Nat) :
    surgeryDefectRat M dist [] = 0 := by
  simp [surgeryDefectRat, surgeryDefect, Rat.div_def]

/-- A distance that separates points. -/
def IsSeparatingMetric (dist : S → S → Nat) : Prop :=
  ∀ x y : S, dist x y = 0 ↔ x = y

/-- Zero total defect is the same as commutation of every evaluated square. -/
theorem world_model_iff_defect_zero (M : WorldModel S A H) (dist : S → S → Nat)
    (hsep : IsSeparatingMetric dist) (qs : List (H × A × S)) :
    surgeryDefect M dist qs = 0 ↔ ∀ q ∈ qs, SquareCommutes M q.1 q.2.1 q.2.2 := by
  induction qs with
  | nil => simp [surgeryDefect]
  | cons q rest ih =>
    have h1 : (squareDefect M dist q = 0) ↔ SquareCommutes M q.1 q.2.1 q.2.2 := by
      simp only [squareDefect, SquareCommutes]
      exact hsep _ _
    rw [surgeryDefect_cons, Nat.add_eq_zero_iff, h1, ih, List.forall_mem_cons]

/-- Rollout commutation under a faithful decoder and an equivariant step. -/
theorem rollout_refines (M : WorldModel S A H)
    (hequiv : ∀ (h : H) (a : A), M.step a h = M.enc (M.trans a (M.dec h)))
    (hdec : ∀ s : S, M.dec (M.enc s) = s) :
    ∀ (acts : List A) (h : H) (s : S), M.dec h = s →
      M.dec (rolloutStep M.step acts h) = rolloutTrans M.trans acts s
  | [], h, s, hs => hs
  | a :: as, h, s, hs => by
    have hstep : M.dec (M.step a h) = M.trans a s := by
      rw [hequiv, hdec, hs]
    simpa [rolloutStep, rolloutTrans] using
      rollout_refines M hequiv hdec as (M.step a h) (M.trans a s) hstep

/-- Multi-step rollout commutes with counterfactual surgery. -/
theorem world_model_implies_rollout_equivariant (M : WorldModel S A H)
    (hfaith : ∀ (h : H) (s' : S), M.dec (M.surgery h s') = s')
    (hequiv : ∀ (h : H) (a : A), M.step a h = M.enc (M.trans a (M.dec h)))
    (hdec : ∀ s : S, M.dec (M.enc s) = s)
    (acts : List A) (h : H) (s' : S) :
    M.dec (rolloutStep M.step acts (M.surgery h s')) = rolloutTrans M.trans acts s' :=
  rollout_refines M hequiv hdec acts (M.surgery h s') s' (hfaith h s')

/-- Faithful surgery plus an equivariant step gives a causal world model. -/
theorem rollout_hypotheses_give_causal (M : WorldModel S A H)
    (hfaith : ∀ (h : H) (s' : S), M.dec (M.surgery h s') = s')
    (hequiv : ∀ (h : H) (a : A), M.step a h = M.enc (M.trans a (M.dec h)))
    (hdec : ∀ s : S, M.dec (M.enc s) = s) : IsCausalWorldModel M := by
  intro h a s'
  simp only [SquareCommutes]
  rw [hequiv, hfaith, hdec]

/-! ## 2. Basis changes and gauge invariance of the surgery defect -/

/-- An invertible change of latent coordinates. -/
structure BasisEquiv (H H' : Type) where
  /-- Forward change of coordinates. -/
  toFun : H → H'
  /-- Inverse change of coordinates. -/
  invFun : H' → H
  /-- The two changes are mutually inverse. -/
  leftInv : ∀ h : H, invFun (toFun h) = h
  /-- The two changes are mutually inverse. -/
  rightInv : ∀ h' : H', toFun (invFun h') = h'

/-- Conjugate a world model by an invertible change of latent coordinates. -/
def conjModel (M : WorldModel S A H) {H' : Type} (e : BasisEquiv H H') :
    WorldModel S A H' where
  trans := M.trans
  enc := fun s => e.toFun (M.enc s)
  dec := fun h' => M.dec (e.invFun h')
  step := fun a h' => e.toFun (M.step a (e.invFun h'))
  surgery := fun h' s => e.toFun (M.surgery (e.invFun h') s)

/-- One intervention square cell is a gauge invariant statement. -/
theorem conj_square_commutes_iff (M : WorldModel S A H) {H' : Type} (e : BasisEquiv H H')
    (h : H) (a : A) (s' : S) :
    SquareCommutes (conjModel M e) (e.toFun h) a s' ↔ SquareCommutes M h a s' := by
  simp only [SquareCommutes, conjModel, e.leftInv]

/-- Causality is a gauge invariant property of a world model. -/
theorem is_causal_world_model_gauge_invariant (M : WorldModel S A H) {H' : Type}
    (e : BasisEquiv H H') :
    IsCausalWorldModel (conjModel M e) ↔ IsCausalWorldModel M := by
  constructor
  · intro hc h a s'
    exact (conj_square_commutes_iff M e h a s').mp (hc (e.toFun h) a s')
  · intro hc h' a s'
    have hr : e.toFun (e.invFun h') = h' := e.rightInv h'
    rw [← hr]
    exact (conj_square_commutes_iff M e (e.invFun h') a s').mpr (hc (e.invFun h') a s')

/-- The surgery defect is unchanged by a change of latent coordinates. -/
theorem surgery_defect_gauge_invariant (M : WorldModel S A H) {H' : Type}
    (e : BasisEquiv H H') (dist : S → S → Nat) (qs : List (H × A × S)) :
    surgeryDefect (conjModel M e) dist (qs.map (fun q => (e.toFun q.1, q.2.1, q.2.2))) =
      surgeryDefect M dist qs := by
  induction qs with
  | nil => rfl
  | cons q rest ih =>
    rw [List.map_cons, surgeryDefect_cons, surgeryDefect_cons, ih]
    congr 1
    simp only [squareDefect, conjModel, e.leftInv]

/-- The normalised surgery defect is unchanged by a change of latent coordinates. -/
theorem surgery_defect_rat_gauge_invariant (M : WorldModel S A H) {H' : Type}
    (e : BasisEquiv H H') (dist : S → S → Nat) (qs : List (H × A × S)) :
    surgeryDefectRat (conjModel M e) dist
        (qs.map (fun q => (e.toFun q.1, q.2.1, q.2.2))) =
      surgeryDefectRat M dist qs := by
  simp only [surgeryDefectRat, List.length_map, surgery_defect_gauge_invariant]

/-! ## 3. Rational linear algebra: `GL(2, Q)` and general `GL(d)` -/

/-- The rational numbers as a division ring of exact arithmetic. -/
theorem rat_add_div (x y c : Rat) : x / c + y / c = (x + y) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def, ← Rat.add_mul]

/-- Factoring a rational factor out of a quotient. -/
theorem rat_mul_div (x y c : Rat) : x * (y / c) = (x * y) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.mul_assoc]

/-- Factoring a rational factor out of a quotient, on the left. -/
theorem rat_div_mul (x y c : Rat) : x / c * y = (x * y) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.mul_assoc, Rat.mul_comm c⁻¹ y, ← Rat.mul_assoc]

/-- Moving a negation through a quotient. -/
theorem rat_neg_div (x c : Rat) : -x / c = -(x / c) := by
  rw [Rat.div_def, Rat.div_def, Rat.neg_mul]

/-- A difference of quotients with a common denominator. -/
theorem rat_sub_div (x y c : Rat) : x / c - y / c = (x - y) / c := by
  rw [Rat.sub_eq_add_neg, ← rat_neg_div, rat_add_div, ← Rat.sub_eq_add_neg]

/-- A negated quotient plus a quotient with a common denominator. -/
theorem rat_neg_div_add_div (x y c : Rat) : -(x / c) + y / c = (y - x) / c := by
  rw [← rat_neg_div, rat_add_div, Rat.add_comm, ← Rat.sub_eq_add_neg]

/-- A quotient of two equal nonzero rationals is one. -/
theorem rat_div_self (x : Rat) (h : x ≠ 0) : x / x = 1 := by
  rw [Rat.div_def]
  exact Rat.mul_inv_cancel x h

/-- The midpoint exchange identity for rational sums. -/
theorem rat_add_swap (a b c d : Rat) : a + b + (c + d) = (a + c) + (b + d) := by
  rw [Rat.add_assoc a b (c + d), Rat.add_assoc a c (b + d), Rat.add_left_comm b c d]

/-- Left commutativity of rational multiplication. -/
theorem rat_mul_left_comm (a b c : Rat) : a * (b * c) = b * (a * c) := by
  rw [← Rat.mul_assoc, ← Rat.mul_assoc, Rat.mul_comm a b]

/-- A two by two matrix of rational numbers. -/
structure Mat2Q where
  /-- First entry of the first row. -/
  a : Rat
  /-- Second entry of the first row. -/
  b : Rat
  /-- First entry of the second row. -/
  c : Rat
  /-- Second entry of the second row. -/
  d : Rat
  deriving DecidableEq, Repr

/-- Determinant of a rational two by two matrix. -/
def det2 (m : Mat2Q) : Rat := m.a * m.d - m.b * m.c

/-- Product of rational two by two matrices. -/
def mul2 (m n : Mat2Q) : Mat2Q where
  a := m.a * n.a + m.b * n.c
  b := m.a * n.b + m.b * n.d
  c := m.c * n.a + m.d * n.c
  d := m.c * n.b + m.d * n.d

/-- The rational two by two identity matrix. -/
def matId2 : Mat2Q where
  a := 1
  b := 0
  c := 0
  d := 1

/-- Two by two inverse by the adjugate, normalised by the determinant. -/
def inv2 (m : Mat2Q) : Mat2Q where
  a := m.d / det2 m
  b := -m.b / det2 m
  c := -m.c / det2 m
  d := m.a / det2 m

/-- Extensionality for rational two by two matrices. -/
theorem mat2_ext {m n : Mat2Q} (h1 : m.a = n.a) (h2 : m.b = n.b) (h3 : m.c = n.c)
    (h4 : m.d = n.d) : m = n := by
  cases m
  cases n
  simp_all

/-- Upper left entry of the right inverse is one. -/
theorem mul2_inv2_a (m : Mat2Q) (h : det2 m ≠ 0) : (mul2 m (inv2 m)).a = 1 := by
  show m.a * (m.d / det2 m) + m.b * (-m.c / det2 m) = 1
  have h2 : m.b * (-m.c / det2 m) = -((m.b * m.c) / det2 m) := by
    rw [rat_neg_div, Rat.mul_neg, rat_mul_div]
  have h1 : m.a * (m.d / det2 m) = (m.a * m.d) / det2 m := by rw [rat_mul_div]
  rw [h1, h2, ← Rat.sub_eq_add_neg, rat_sub_div]
  exact rat_div_self (det2 m) h

/-- Upper right entry of the right inverse is zero. -/
theorem mul2_inv2_b (m : Mat2Q) : (mul2 m (inv2 m)).b = 0 := by
  show m.a * (-m.b / det2 m) + m.b * (m.a / det2 m) = 0
  have h2 : m.a * (-m.b / det2 m) = -((m.a * m.b) / det2 m) := by
    rw [rat_neg_div, Rat.mul_neg, rat_mul_div]
  have h1 : m.b * (m.a / det2 m) = (m.a * m.b) / det2 m := by
    rw [rat_mul_div, Rat.mul_comm m.b m.a]
  rw [h2, h1, Rat.neg_add_cancel]

/-- Lower left entry of the right inverse is zero. -/
theorem mul2_inv2_c (m : Mat2Q) : (mul2 m (inv2 m)).c = 0 := by
  show m.c * (m.d / det2 m) + m.d * (-m.c / det2 m) = 0
  have h2 : m.d * (-m.c / det2 m) = -((m.c * m.d) / det2 m) := by
    rw [rat_neg_div, Rat.mul_neg, rat_mul_div, Rat.mul_comm m.d m.c]
  have h1 : m.c * (m.d / det2 m) = (m.c * m.d) / det2 m := by rw [rat_mul_div]
  rw [h1, h2, Rat.add_neg_cancel]

/-- Lower right entry of the right inverse is one. -/
theorem mul2_inv2_d (m : Mat2Q) (h : det2 m ≠ 0) : (mul2 m (inv2 m)).d = 1 := by
  show m.c * (-m.b / det2 m) + m.d * (m.a / det2 m) = 1
  have h2 : m.c * (-m.b / det2 m) = -((m.c * m.b) / det2 m) := by
    rw [rat_neg_div, Rat.mul_neg, rat_mul_div]
  have h1 : m.d * (m.a / det2 m) = (m.d * m.a) / det2 m := by rw [rat_mul_div]
  rw [h2, h1, rat_neg_div_add_div, Rat.mul_comm m.d m.a, Rat.mul_comm m.c m.b]
  exact rat_div_self (det2 m) h

/-- The adjugate is a right inverse when the determinant does not vanish. -/
theorem mat2_mul_inv_right (m : Mat2Q) (h : det2 m ≠ 0) : mul2 m (inv2 m) = matId2 :=
  mat2_ext (mul2_inv2_a m h) (mul2_inv2_b m) (mul2_inv2_c m) (mul2_inv2_d m h)

/-- Upper left entry of the left inverse is one. -/
theorem inv2_mul2_a (m : Mat2Q) (h : det2 m ≠ 0) : (mul2 (inv2 m) m).a = 1 := by
  show m.d / det2 m * m.a + (-m.b / det2 m) * m.c = 1
  have h1 : m.d / det2 m * m.a = (m.d * m.a) / det2 m := by rw [rat_div_mul]
  have h2 : (-m.b / det2 m) * m.c = -((m.b * m.c) / det2 m) := by
    rw [rat_neg_div, Rat.neg_mul, rat_div_mul]
  rw [h1, h2, ← Rat.sub_eq_add_neg, rat_sub_div, Rat.mul_comm m.d m.a]
  exact rat_div_self (det2 m) h

/-- Upper right entry of the left inverse is zero. -/
theorem inv2_mul2_b (m : Mat2Q) : (mul2 (inv2 m) m).b = 0 := by
  show m.d / det2 m * m.b + (-m.b / det2 m) * m.d = 0
  have h1 : m.d / det2 m * m.b = (m.d * m.b) / det2 m := by rw [rat_div_mul]
  have h2 : (-m.b / det2 m) * m.d = -((m.d * m.b) / det2 m) := by
    rw [rat_neg_div, Rat.neg_mul, rat_div_mul, Rat.mul_comm m.b m.d]
  rw [h1, h2, Rat.add_neg_cancel]

/-- Lower left entry of the left inverse is zero. -/
theorem inv2_mul2_c (m : Mat2Q) : (mul2 (inv2 m) m).c = 0 := by
  show (-m.c / det2 m) * m.a + m.a / det2 m * m.c = 0
  have h1 : (-m.c / det2 m) * m.a = -((m.c * m.a) / det2 m) := by
    rw [rat_neg_div, Rat.neg_mul, rat_div_mul]
  have h2 : m.a / det2 m * m.c = (m.a * m.c) / det2 m := by rw [rat_div_mul]
  rw [h1, h2, Rat.mul_comm m.a m.c, Rat.neg_add_cancel]

/-- Lower right entry of the left inverse is one. -/
theorem inv2_mul2_d (m : Mat2Q) (h : det2 m ≠ 0) : (mul2 (inv2 m) m).d = 1 := by
  show (-m.c / det2 m) * m.b + m.a / det2 m * m.d = 1
  have h1 : (-m.c / det2 m) * m.b = -((m.c * m.b) / det2 m) := by
    rw [rat_neg_div, Rat.neg_mul, rat_div_mul]
  have h2 : m.a / det2 m * m.d = (m.a * m.d) / det2 m := by rw [rat_div_mul]
  rw [h1, h2, rat_neg_div_add_div, Rat.mul_comm m.c m.b]
  exact rat_div_self (det2 m) h

/-- The adjugate is a left inverse when the determinant does not vanish. -/
theorem mat2_mul_inv_left (m : Mat2Q) (h : det2 m ≠ 0) : mul2 (inv2 m) m = matId2 :=
  mat2_ext (inv2_mul2_a m h) (inv2_mul2_b m) (inv2_mul2_c m) (inv2_mul2_d m h)

/-- Latent space of two rational coordinates. -/
def Vec2Q : Type := Rat × Rat

/-- Action of a rational two by two matrix on a latent vector. -/
def applyVec2 (m : Mat2Q) (v : Vec2Q) : Vec2Q :=
  (m.a * v.1 + m.b * v.2, m.c * v.1 + m.d * v.2)

set_option linter.unusedSimpArgs false in
/-- Matrix action is compatible with matrix multiplication. -/
theorem applyVec2_mul2 (m n : Mat2Q) (v : Vec2Q) :
    applyVec2 (mul2 m n) v = applyVec2 m (applyVec2 n v) := by
  simp only [applyVec2, mul2, Rat.add_mul, Rat.mul_add, Rat.mul_assoc, Rat.mul_comm,
    rat_mul_left_comm, Rat.add_assoc, Rat.add_comm, Rat.add_left_comm]
  rfl

/-- The identity matrix acts trivially. -/
theorem applyVec2_matId2 (v : Vec2Q) : applyVec2 matId2 v = v := by
  obtain ⟨x, y⟩ := v
  simp only [applyVec2, matId2, Rat.one_mul, Rat.zero_mul, Rat.add_zero, Rat.zero_add]
  rfl

/-- Invertible rational two by two matrices as a change of latent coordinates. -/
def gl2Equiv (m : Mat2Q) (hdet : det2 m ≠ 0) : BasisEquiv Vec2Q Vec2Q where
  toFun := applyVec2 m
  invFun := applyVec2 (inv2 m)
  leftInv := fun v => by
    show applyVec2 (inv2 m) (applyVec2 m v) = v
    rw [← applyVec2_mul2, mat2_mul_inv_left m hdet, applyVec2_matId2]
  rightInv := fun v => by
    show applyVec2 m (applyVec2 (inv2 m) v) = v
    rw [← applyVec2_mul2, mat2_mul_inv_right m hdet, applyVec2_matId2]

/-- A non-orthogonal unimodular shear of the rational plane. -/
def G_shear : Mat2Q where
  a := 2
  b := 1
  c := 1
  d := 1

/-- A non-orthogonal shear with determinant five. -/
def G_scale_shear : Mat2Q where
  a := 3
  b := 1
  c := 1
  d := 2

/-- The shear has determinant one. -/
theorem g_shear_det : det2 G_shear = 1 := by
  simp only [det2, G_shear, Rat.mul_def, Rat.sub_def]
  decide

/-- The scaled shear has determinant five. -/
theorem g_scale_shear_det : det2 G_scale_shear = 5 := by
  simp only [det2, G_scale_shear, Rat.mul_def, Rat.sub_def]
  decide

/-- The shear is invertible. -/
theorem g_shear_det_ne_zero : det2 G_shear ≠ 0 := by
  rw [g_shear_det]
  decide

/-- The scaled shear is invertible. -/
theorem g_scale_shear_det_ne_zero : det2 G_scale_shear ≠ 0 := by
  rw [g_scale_shear_det]
  decide

/-- Exact `GL(2, Q)` gauge invariance of the surgery defect. -/
theorem gl2q_surgery_defect_gauge_invariant (M : WorldModel S A Vec2Q) (m : Mat2Q)
    (hdet : det2 m ≠ 0) (dist : S → S → Nat) (qs : List (Vec2Q × A × S)) :
    surgeryDefect (conjModel M (gl2Equiv m hdet)) dist
        (qs.map (fun q => (applyVec2 m q.1, q.2.1, q.2.2))) =
      surgeryDefect M dist qs :=
  surgery_defect_gauge_invariant M (gl2Equiv m hdet) dist qs

/-- Exact `GL(2, Q)` gauge invariance of the normalised surgery defect. -/
theorem gl2q_surgery_defect_rat_gauge_invariant (M : WorldModel S A Vec2Q) (m : Mat2Q)
    (hdet : det2 m ≠ 0) (dist : S → S → Nat) (qs : List (Vec2Q × A × S)) :
    surgeryDefectRat (conjModel M (gl2Equiv m hdet)) dist
        (qs.map (fun q => (applyVec2 m q.1, q.2.1, q.2.2))) =
      surgeryDefectRat M dist qs :=
  surgery_defect_rat_gauge_invariant M (gl2Equiv m hdet) dist qs

/-- Squared Euclidean norm of a latent vector, kept in raw coordinates. -/
def rawLatentNormSq (v : Vec2Q) : Rat := v.1 * v.1 + v.2 * v.2

/-- A probe model whose observable interface does not inspect the latent frame. -/
def frameProbeModel : WorldModel Nat Unit Vec2Q where
  trans := fun _ n => n
  enc := fun _ => ((0 : Rat), (0 : Rat))
  dec := fun _ => 0
  step := fun _ h => h
  surgery := fun h _ => h

/-- Unit distance on the natural numbers. -/
def distUnit : Nat → Nat → Nat := fun m n => if m = n then 0 else 1

/-- Raw latent squared length is not gauge invariant, while the defect is. -/
theorem raw_latent_l2_not_gauge_invariant :
    rawLatentNormSq (applyVec2 G_shear ((1 : Rat), 0)) ≠ rawLatentNormSq ((1 : Rat), 0) ∧
      (∀ qs : List (Vec2Q × Unit × Nat),
        surgeryDefect (conjModel frameProbeModel (gl2Equiv G_shear g_shear_det_ne_zero)) distUnit
            (qs.map (fun q => (applyVec2 G_shear q.1, q.2.1, q.2.2))) =
          surgeryDefect frameProbeModel distUnit qs) := by
  constructor
  · simp only [rawLatentNormSq, applyVec2, G_shear, Rat.mul_def, Rat.add_def]
    decide
  · intro qs
    exact gl2q_surgery_defect_gauge_invariant frameProbeModel G_shear g_shear_det_ne_zero
      distUnit qs

/-! ## 4. Finite sums, `GL(d)` and gauge invariance in arbitrary dimension -/

/-- Sum of a rational valued function over a list of indices. -/
def sumOver {ι : Type} (l : List ι) (f : ι → Rat) : Rat := (l.map f).sum

/-- The empty sum vanishes. -/
theorem sumOver_nil {ι : Type} (f : ι → Rat) : sumOver [] f = 0 := rfl

/-- A sum over a cons splits into its head and tail. -/
theorem sumOver_cons {ι : Type} (l : List ι) (f : ι → Rat) (x : ι) :
    sumOver (x :: l) f = f x + sumOver l f := by
  simp [sumOver, List.sum_cons]

/-- Congruence of finite sums. -/
theorem sumOver_congr {ι : Type} {l : List ι} {f g : ι → Rat} (h : ∀ x ∈ l, f x = g x) :
    sumOver l f = sumOver l g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [sumOver_cons, sumOver_cons, h x (List.mem_cons_self ..),
      ih (fun y hy => h y (List.mem_cons_of_mem _ hy))]

/-- Finite sums are additive. -/
theorem sumOver_add {ι : Type} (l : List ι) (f g : ι → Rat) :
    sumOver l (fun x => f x + g x) = sumOver l f + sumOver l g := by
  induction l with
  | nil => rw [sumOver_nil, sumOver_nil, sumOver_nil, Rat.add_zero]
  | cons x xs ih =>
    rw [sumOver_cons, sumOver_cons, sumOver_cons, ih, rat_add_swap]

/-- Finite sums commute with a constant left factor. -/
theorem sumOver_mul_left {ι : Type} (l : List ι) (f : ι → Rat) (c : Rat) :
    sumOver l (fun x => c * f x) = c * sumOver l f := by
  induction l with
  | nil => rw [sumOver_nil, sumOver_nil, Rat.mul_zero]
  | cons x xs ih => rw [sumOver_cons, sumOver_cons, ih, Rat.mul_add]

/-- Finite sums commute with a constant right factor. -/
theorem sumOver_mul_right {ι : Type} (l : List ι) (f : ι → Rat) (c : Rat) :
    sumOver l (fun x => f x * c) = sumOver l f * c := by
  induction l with
  | nil => rw [sumOver_nil, sumOver_nil, Rat.zero_mul]
  | cons x xs ih => rw [sumOver_cons, sumOver_cons, ih, Rat.add_mul]

/-- The zero function sums to zero. -/
theorem sumOver_zero {ι : Type} (l : List ι) : sumOver l (fun _ => (0 : Rat)) = 0 := by
  induction l with
  | nil => rfl
  | cons x xs ih => rw [sumOver_cons, ih, Rat.add_zero]

/-- A sum concentrated on one index reads off that index. -/
theorem sumOver_single {ι : Type} [DecidableEq ι] {l : List ι} (hnd : l.Nodup) (f : ι → Rat)
    (i : ι) (hi : i ∈ l) (hzero : ∀ x ∈ l, x ≠ i → f x = 0) : sumOver l f = f i := by
  induction l with
  | nil => cases hi
  | cons x xs ih =>
    have hnd' := List.nodup_cons.mp hnd
    rw [sumOver_cons]
    by_cases hx : x = i
    · have hxs : sumOver xs f = 0 := by
        refine (sumOver_congr (l := xs) (g := fun _ => (0 : Rat)) ?_).trans (sumOver_zero xs)
        intro y hy
        by_cases hyi : y = i
        · exact absurd (by rw [hx, ← hyi]; exact hy) hnd'.1
        · exact hzero y (List.mem_cons_of_mem _ hy) hyi
      rw [hx, hxs, Rat.add_zero]
    · have hi' : i ∈ xs := by
        rcases List.mem_cons.mp hi with h | h
        · exact absurd h.symm hx
        · exact h
      rw [hzero x (List.mem_cons_self ..) hx, Rat.zero_add]
      exact ih hnd'.2 hi' (fun y hy hyi => hzero y (List.mem_cons_of_mem _ hy) hyi)

/-- Interchange of two finite sums. -/
theorem sumOver_swap {ι κ : Type} (l : List ι) (m : List κ) (f : ι → κ → Rat) :
    sumOver l (fun i => sumOver m (fun j => f i j)) =
      sumOver m (fun j => sumOver l (fun i => f i j)) := by
  induction l with
  | nil =>
    rw [sumOver_nil, sumOver_congr (l := m) (g := fun _ => (0 : Rat))
      (fun j _ => sumOver_nil (fun i => f i j)), sumOver_zero]
  | cons x xs ih =>
    rw [sumOver_cons, ih, ← sumOver_add,
      sumOver_congr (l := m) (g := fun j => f x j + sumOver xs (fun i => f i j))
        (fun j _ => sumOver_cons xs (fun i => f i j) x)]

/-- Matrix product over an arbitrary finite dimension. -/
def matMul {d : Nat} (A B : Fin d → Fin d → Rat) : Fin d → Fin d → Rat :=
  fun i j => sumOver (List.finRange d) (fun k => A i k * B k j)

/-- Identity matrix over an arbitrary finite dimension. -/
def matId {d : Nat} : Fin d → Fin d → Rat := fun i j => if i = j then 1 else 0

/-- Matrix-vector product over an arbitrary finite dimension. -/
def matVec {d : Nat} (A : Fin d → Fin d → Rat) (v : Fin d → Rat) : Fin d → Rat :=
  fun i => sumOver (List.finRange d) (fun j => A i j * v j)

/-- The identity matrix acts trivially on vectors. -/
theorem matVec_matId {d : Nat} (v : Fin d → Rat) : matVec (matId (d := d)) v = v := by
  funext i
  simp only [matVec, matId]
  rw [sumOver_single (List.nodup_finRange d) (fun j => (if i = j then (1 : Rat) else 0) * v j) i
    (List.mem_finRange i) (fun x _ hx => by
      have hne : ¬ (i = x) := fun h => hx h.symm
      simp [hne])]
  simp

/-- Matrix action is compatible with matrix multiplication. -/
theorem matVec_mul {d : Nat} (A B : Fin d → Fin d → Rat) (v : Fin d → Rat) :
    matVec (matMul A B) v = matVec A (matVec B v) := by
  funext i
  simp only [matVec, matMul]
  rw [sumOver_congr (l := List.finRange d)
    (g := fun k => sumOver (List.finRange d) (fun j => A i j * (B j k * v k)))
    (fun k _ => by
      rw [← sumOver_mul_right (List.finRange d) (fun j => A i j * B j k) (v k)]
      exact sumOver_congr (fun j _ => Rat.mul_assoc (A i j) (B j k) (v k)))]
  rw [sumOver_swap]
  exact sumOver_congr (fun j _ => sumOver_mul_left (List.finRange d) (fun k => B j k * v k) (A i j))

/-- Invertible rational matrices in dimension `d` as a change of latent coordinates. -/
def glDEquiv {d : Nat} (G Ginv : Fin d → Fin d → Rat) (hleft : matMul Ginv G = matId)
    (hright : matMul G Ginv = matId) : BasisEquiv (Fin d → Rat) (Fin d → Rat) where
  toFun := matVec G
  invFun := matVec Ginv
  leftInv := fun v => by
    show matVec Ginv (matVec G v) = v
    rw [← matVec_mul, hleft, matVec_matId]
  rightInv := fun v => by
    show matVec G (matVec Ginv v) = v
    rw [← matVec_mul, hright, matVec_matId]

/-- `GL(d)` gauge invariance of the intervention square in arbitrary dimension. -/
theorem gl_d_conj_square_commutes_iff (d : Nat) (G Ginv : Fin d → Fin d → Rat)
    (hleft : matMul Ginv G = matId) (hright : matMul G Ginv = matId)
    (M : WorldModel S A (Fin d → Rat)) (h : Fin d → Rat) (a : A) (s' : S) :
    SquareCommutes (conjModel M (glDEquiv G Ginv hleft hright)) (matVec G h) a s' ↔
      SquareCommutes M h a s' :=
  conj_square_commutes_iff M (glDEquiv G Ginv hleft hright) h a s'

/-- `GL(d)` gauge invariance of the surgery defect in arbitrary dimension. -/
theorem gl_d_surgery_defect_gauge_invariant (d : Nat) (G Ginv : Fin d → Fin d → Rat)
    (hleft : matMul Ginv G = matId) (hright : matMul G Ginv = matId)
    (M : WorldModel S A (Fin d → Rat)) (dist : S → S → Nat)
    (qs : List ((Fin d → Rat) × A × S)) :
    surgeryDefect (conjModel M (glDEquiv G Ginv hleft hright)) dist
        (qs.map (fun q => (matVec G q.1, q.2.1, q.2.2))) =
      surgeryDefect M dist qs :=
  surgery_defect_gauge_invariant M (glDEquiv G Ginv hleft hright) dist qs

/-- `GL(d)` gauge invariance of the normalised surgery defect in arbitrary dimension. -/
theorem gl_d_surgery_defect_rat_gauge_invariant (d : Nat) (G Ginv : Fin d → Fin d → Rat)
    (hleft : matMul Ginv G = matId) (hright : matMul G Ginv = matId)
    (M : WorldModel S A (Fin d → Rat)) (dist : S → S → Nat)
    (qs : List ((Fin d → Rat) × A × S)) :
    surgeryDefectRat (conjModel M (glDEquiv G Ginv hleft hright)) dist
        (qs.map (fun q => (matVec G q.1, q.2.1, q.2.2))) =
      surgeryDefectRat M dist qs :=
  surgery_defect_rat_gauge_invariant M (glDEquiv G Ginv hleft hright) dist qs

/-! ## 5. Observational blindness: object versus framework -/

/-- The five actions of a grid world. -/
inductive GridAct where
  /-- Move up. -/
  | up
  /-- Move down. -/
  | down
  /-- Move left. -/
  | left
  /-- Move right. -/
  | right
  /-- Do not move. -/
  | stay
  deriving DecidableEq, Repr

/-- Successor coordinate of a cyclic coordinate of size `n`. -/
def nextCoord (n x : Nat) : Nat := if x + 1 < n then x + 1 else 0

/-- Predecessor coordinate of a cyclic coordinate of size `n`. -/
def prevCoord (n x : Nat) : Nat := if x = 0 then n - 1 else x - 1

/-- Cyclic grid transition of an arbitrary grid size `n`. -/
def gridTrans (n : Nat) : GridAct → Nat × Nat → Nat × Nat
  | GridAct.up, s => (s.1, prevCoord n s.2)
  | GridAct.down, s => (s.1, nextCoord n s.2)
  | GridAct.left, s => (prevCoord n s.1, s.2)
  | GridAct.right, s => (nextCoord n s.1, s.2)
  | GridAct.stay, s => s

/-- Successor coordinates are injective on the cyclic coordinate range. -/
theorem nextCoord_inj {n : Nat} {x y : Nat} (hx : x < n) (hy : y < n)
    (h : nextCoord n x = nextCoord n y) : x = y := by
  unfold nextCoord at h
  split at h <;> split at h <;> omega

/-- Predecessor coordinates are injective on the cyclic coordinate range. -/
theorem prevCoord_inj {n : Nat} (hn : 1 ≤ n) {x y : Nat} (hx : x < n) (hy : y < n)
    (h : prevCoord n x = prevCoord n y) : x = y := by
  unfold prevCoord at h
  split at h <;> split at h <;> omega

/-- Grid transitions are injective in the state on the cyclic range. -/
theorem gridTrans_inj (n : Nat) (a : GridAct) {s t : Nat × Nat} (hs1 : s.1 < n) (hs2 : s.2 < n)
    (ht1 : t.1 < n) (ht2 : t.2 < n) (hn : 1 ≤ n) (h : gridTrans n a s = gridTrans n a t) :
    s = t := by
  cases a with
  | up =>
    simp only [gridTrans, Prod.mk.injEq] at h
    exact Prod.ext h.1 (prevCoord_inj hn hs2 ht2 h.2)
  | down =>
    simp only [gridTrans, Prod.mk.injEq] at h
    exact Prod.ext h.1 (nextCoord_inj hs2 ht2 h.2)
  | left =>
    simp only [gridTrans, Prod.mk.injEq] at h
    exact Prod.ext (prevCoord_inj hn hs1 ht1 h.1) h.2
  | right =>
    simp only [gridTrans, Prod.mk.injEq] at h
    exact Prod.ext (nextCoord_inj hs1 ht1 h.1) h.2
  | stay => exact h

/-- A cache code of a coordinate pair, with a decodable history key. -/
def cacheCodeNat : Nat → Nat → Nat
  | 0, y => 2 * y
  | x + 1, y => 2 * cacheCodeNat x y + 1

/-- Cache code of a grid state. -/
def cacheCode (s : Nat × Nat) : Nat := cacheCodeNat s.1 s.2

/-- Fuel driven decoder of a cache code. -/
def cacheLookupAux (fuel k : Nat) : Nat × Nat :=
  match fuel with
  | 0 => (0, 0)
  | f + 1 =>
    if k = 0 then (0, 0)
    else if k % 2 = 1 then
      let p := cacheLookupAux f (k / 2)
      (p.1 + 1, p.2)
    else (0, k / 2)

/-- Decoder of a cache code: the cached history lookup of the shortcut. -/
def cacheLookup (k : Nat) : Nat × Nat := cacheLookupAux (k + 1) k

/-- Codes are at least as large as the first coordinate they carry. -/
theorem cacheCode_ge : ∀ (x y : Nat), x ≤ cacheCode (x, y)
  | 0, y => Nat.zero_le _
  | x + 1, y => by
    have ih : x ≤ cacheCode (x, y) := cacheCode_ge x y
    show x + 1 ≤ 2 * cacheCode (x, y) + 1
    omega

/-- The decoder inverts the cache code with enough fuel. -/
theorem cacheLookupAux_code : ∀ (x y f : Nat), x ≤ f →
    cacheLookupAux (f + 1) (cacheCode (x, y)) = (x, y)
  | 0, y, f, _ => by
    show cacheLookupAux (f + 1) (2 * y) = (0, y)
    cases y with
    | zero => rfl
    | succ m =>
      have h0 : ¬ (2 * (m + 1) = 0) := by omega
      have hmod : ¬ ((2 * (m + 1)) % 2 = 1) := by omega
      have hdiv : (2 * (m + 1)) / 2 = m + 1 := by omega
      rw [cacheLookupAux, ite_eq_right h0, ite_eq_right hmod, hdiv]
  | x + 1, y, f, hf => by
    cases f with
    | zero => omega
    | succ g =>
      have hx : x ≤ g := by omega
      show cacheLookupAux (g + 1 + 1) (2 * cacheCode (x, y) + 1) = (x + 1, y)
      have h0 : ¬ (2 * cacheCode (x, y) + 1 = 0) := by omega
      have hmod : (2 * cacheCode (x, y) + 1) % 2 = 1 := by omega
      have hdiv : (2 * cacheCode (x, y) + 1) / 2 = cacheCode (x, y) := by omega
      rw [cacheLookupAux, ite_eq_right h0, ite_eq_left hmod, hdiv]
      rw [cacheLookupAux_code x y g hx]

/-- The decoder returns the cached history of a coded state. -/
theorem cacheLookup_code (x y : Nat) : cacheLookup (cacheCode (x, y)) = (x, y) :=
  cacheLookupAux_code x y (cacheCode (x, y)) (cacheCode_ge x y)

/-- The decoder returns the cached history of any grid state. -/
theorem cacheLookup_code_prod (s : Nat × Nat) : cacheLookup (cacheCode s) = s := by
  obtain ⟨x, y⟩ := s
  exact cacheLookup_code x y

/-- The causal world model: latents carry the state and an ignored history tag. -/
def causalModel (n : Nat) : WorldModel (Nat × Nat) GridAct (Nat × Nat × Nat) where
  trans := gridTrans n
  enc := fun s => (s.1, s.2, cacheCode s)
  dec := fun h => (h.1, h.2.1)
  step := fun a h =>
    let t := gridTrans n a (h.1, h.2.1)
    (t.1, t.2, cacheCode t)
  surgery := fun h s' => (s'.1, s'.2, h.2.2)

/-- The fragmented shortcut: the step reads the stale history tag only. -/
def shortcutModel (n : Nat) : WorldModel (Nat × Nat) GridAct (Nat × Nat × Nat) where
  trans := gridTrans n
  enc := fun s => (s.1, s.2, cacheCode s)
  dec := fun h => (h.1, h.2.1)
  step := fun a h =>
    let t := gridTrans n a (cacheLookup h.2.2)
    (t.1, t.2, cacheCode t)
  surgery := fun h s' => (s'.1, s'.2, h.2.2)

/-- Unit distance of two coordinates. -/
def hamming (x y : Nat) : Nat := if x = y then 0 else 1

/-- Coordinate separation distance on grid states. -/
def gridDist (p q : Nat × Nat) : Nat := hamming p.1 q.1 + hamming p.2 q.2

/-- The coordinate separation distance separates grid states. -/
theorem gridDist_isSeparatingMetric : IsSeparatingMetric gridDist := by
  intro p q
  constructor
  · intro h
    have h1 : hamming p.1 q.1 = 0 := (Nat.add_eq_zero_iff.mp h).1
    have h2 : hamming p.2 q.2 = 0 := (Nat.add_eq_zero_iff.mp h).2
    have hx : p.1 = q.1 := by
      by_cases hc : p.1 = q.1
      · exact hc
      · rw [hamming, ite_eq_right hc] at h1
        exact absurd h1.symm (by decide)
    have hy : p.2 = q.2 := by
      by_cases hc : p.2 = q.2
      · exact hc
      · rw [hamming, ite_eq_right hc] at h2
        exact absurd h2.symm (by decide)
    rw [Prod.ext_iff]
    exact ⟨hx, hy⟩
  · intro h
    rw [h]
    simp [gridDist, hamming]

/-- A grid state is at zero distance from itself. -/
theorem gridDist_self (p : Nat × Nat) : gridDist p p = 0 := by
  simp [gridDist, hamming]

/-- Distinct grid states are at positive distance. -/
theorem gridDist_pos {p q : Nat × Nat} (h : p ≠ q) : 0 < gridDist p q :=
  Nat.pos_of_ne_zero (fun hz => h ((gridDist_isSeparatingMetric p q).mp hz))

/-- The linear coordinate probe reads the state coordinates of a latent. -/
def linearProbe (h : Nat × Nat × Nat) : Nat × Nat := (h.1, h.2.1)

/-- Squared norm of a latent, using the coordinates and the history tag. -/
def stateNormSq (h : Nat × Nat × Nat) : Nat := h.1 * h.1 + h.2.1 * h.2.1 + h.2.2 * h.2.2

/-- Observational input and output of a grid world model. -/
def obsIO (M : WorldModel (Nat × Nat) GridAct (Nat × Nat × Nat)) (s : Nat × Nat)
    (a : GridAct) : Nat × Nat :=
  M.dec (M.step a (M.enc s))

/-- Observational disagreement count of two grid world models. -/
def obsDist (M N : WorldModel (Nat × Nat) GridAct (Nat × Nat × Nat)) (s : Nat × Nat)
    (a : GridAct) : Nat :=
  if obsIO M s a = obsIO N s a then 0 else 1

/-- On-distribution latents carry the true state and its matching history tag. -/
def OnDistribution (s : Nat × Nat) (h : Nat × Nat × Nat) : Prop :=
  h.1 = s.1 ∧ h.2.1 = s.2 ∧ h.2.2 = cacheCode s

/-- A single counterfactual state surgery query. -/
def counterfactualQueries (M : WorldModel (Nat × Nat) GridAct (Nat × Nat × Nat)) (s : Nat × Nat)
    (a : GridAct) (s' : Nat × Nat) : List ((Nat × Nat × Nat) × GridAct × (Nat × Nat)) :=
  [(M.enc s, a, s')]

/-- The causal model reproduces the true transition on the data distribution. -/
theorem causal_obsIO (n : Nat) (s : Nat × Nat) (a : GridAct) :
    obsIO (causalModel n) s a = gridTrans n a s := rfl

/-- The shortcut reproduces the true transition on the data distribution. -/
theorem shortcut_obsIO (n : Nat) (s : Nat × Nat) (a : GridAct) :
    obsIO (shortcutModel n) s a = gridTrans n a s := by
  simp only [obsIO, shortcutModel, cacheLookup_code_prod]

/-- The causal model has no surgery defect on any counterfactual query. -/
theorem causal_surgery_defect_zero (n : Nat) (s s' : Nat × Nat) (a : GridAct) :
    surgeryDefect (causalModel n) gridDist (counterfactualQueries (causalModel n) s a s') = 0 := by
  rw [counterfactualQueries, surgeryDefect_cons, surgeryDefect_nil, Nat.add_zero, squareDefect]
  exact gridDist_self _

/-- The shortcut has positive surgery defect under a nontrivial counterfactual. -/
theorem shortcut_surgery_defect_pos (n : Nat) (hn : 2 ≤ n) (s s' : Nat × Nat) (a : GridAct)
    (hs1 : s.1 < n) (hs2 : s.2 < n) (hs1' : s'.1 < n) (hs2' : s'.2 < n) (hne : s' ≠ s) :
    0 < surgeryDefect (shortcutModel n) gridDist
      (counterfactualQueries (causalModel n) s a s') := by
  have hn' : 1 ≤ n := by omega
  have hstep : (shortcutModel n).dec ((shortcutModel n).step a
      ((shortcutModel n).surgery ((causalModel n).enc s) s')) = gridTrans n a s := by
    simp only [shortcutModel, causalModel, cacheLookup_code_prod]
  have hne' : gridTrans n a s ≠ gridTrans n a s' := fun h =>
    hne (gridTrans_inj n a hs1 hs2 hs1' hs2' hn' h).symm
  have hdef : surgeryDefect (shortcutModel n) gridDist
      (counterfactualQueries (causalModel n) s a s') =
      gridDist (gridTrans n a s) (gridTrans n a s') := by
    rw [counterfactualQueries, surgeryDefect_cons, surgeryDefect_nil, Nat.add_zero, squareDefect,
      hstep]
    rfl
  rw [hdef]
  exact gridDist_pos hne'

/-- Observational equivalence hides the counterfactual defect of the shortcut. -/
theorem observational_probe_cannot_separate_shortcut (n : Nat) (hn : 2 ≤ n) (s : Nat × Nat)
    (a : GridAct) (hx : s.1 < n) (hy : s.2 < n) :
    obsIO (causalModel n) s a = gridTrans n a s ∧
      obsIO (shortcutModel n) s a = gridTrans n a s ∧
      obsDist (causalModel n) (shortcutModel n) s a = 0 ∧
      linearProbe ((causalModel n).enc s) = s ∧
      linearProbe ((shortcutModel n).enc s) = s ∧
      stateNormSq ((causalModel n).enc s) = stateNormSq ((shortcutModel n).enc s) ∧
      (∀ (s' : Nat × Nat) (a' : GridAct), s'.1 < n → s'.2 < n → s' ≠ s →
        surgeryDefect (causalModel n) gridDist (counterfactualQueries (causalModel n) s a' s') = 0 ∧
          0 < surgeryDefect (shortcutModel n) gridDist
            (counterfactualQueries (causalModel n) s a' s')) := by
  refine ⟨causal_obsIO n s a, shortcut_obsIO n s a, ?_, rfl, rfl, rfl, ?_⟩
  · simp only [obsDist, causal_obsIO, shortcut_obsIO]
    rfl
  · intro s' a' hs1 hs2 hne
    exact ⟨causal_surgery_defect_zero n s s' a',
      shortcut_surgery_defect_pos n hn s s' a' hx hy hs1 hs2 hne⟩

/-- Framework rotation preserves the causal model's zero defect, and not the shortcut's. -/
theorem causal_survives_frame_rotation_shortcut_fails (n : Nat) (hn : 2 ≤ n)
    (e : BasisEquiv (Nat × Nat × Nat) (Nat × Nat × Nat)) (s s' : Nat × Nat) (a : GridAct)
    (hs1 : s.1 < n) (hs2 : s.2 < n) (hs1' : s'.1 < n) (hs2' : s'.2 < n) (hne : s' ≠ s) :
    surgeryDefect (conjModel (causalModel n) e) gridDist
        ((counterfactualQueries (causalModel n) s a s').map
          (fun q => (e.toFun q.1, q.2.1, q.2.2))) = 0 ∧
      0 < surgeryDefect (conjModel (shortcutModel n) e) gridDist
        ((counterfactualQueries (causalModel n) s a s').map
          (fun q => (e.toFun q.1, q.2.1, q.2.2))) := by
  constructor
  · rw [surgery_defect_gauge_invariant, causal_surgery_defect_zero]
  · rw [surgery_defect_gauge_invariant]
    exact shortcut_surgery_defect_pos n hn s s' a hs1 hs2 hs1' hs2' hne

/-! ## 6. Constructive witnesses with no extra assumptions -/

/-- A concrete counterfactual query list at grid size four. -/
def witnessQueries : List ((Nat × Nat × Nat) × GridAct × (Nat × Nat)) :=
  counterfactualQueries (causalModel 4) (1, 2) GridAct.right (3, 0)

/-- Concrete separation of the causal model from the shortcut at grid size four. -/
theorem witness_grid_separation_n4 :
    obsIO (causalModel 4) (1, 2) GridAct.right = gridTrans 4 GridAct.right (1, 2) ∧
      obsIO (shortcutModel 4) (1, 2) GridAct.right = gridTrans 4 GridAct.right (1, 2) ∧
      obsDist (causalModel 4) (shortcutModel 4) (1, 2) GridAct.right = 0 ∧
      linearProbe ((causalModel 4).enc (1, 2)) = (1, 2) ∧
      linearProbe ((shortcutModel 4).enc (1, 2)) = (1, 2) ∧
      stateNormSq ((causalModel 4).enc (1, 2)) = stateNormSq ((shortcutModel 4).enc (1, 2)) ∧
      surgeryDefect (causalModel 4) gridDist witnessQueries = 0 ∧
      0 < surgeryDefect (shortcutModel 4) gridDist witnessQueries := by
  decide

/-- The concrete shortcut defect value at grid size four. -/
theorem witness_shortcut_defect_value :
    surgeryDefect (shortcutModel 4) gridDist witnessQueries = 2 := by
  decide

/-- The concrete causal defect value at grid size four. -/
theorem witness_causal_defect_value :
    surgeryDefect (causalModel 4) gridDist witnessQueries = 0 := by
  decide

/-- A concrete invertible rotation of latent triples of naturals. -/
def rotFrame : BasisEquiv (Nat × Nat × Nat) (Nat × Nat × Nat) where
  toFun := fun h => (h.2.1, h.2.2, h.1)
  invFun := fun h => (h.2.2, h.1, h.2.1)
  leftInv := fun h => by obtain ⟨x, y, z⟩ := h; rfl
  rightInv := fun h => by obtain ⟨x, y, z⟩ := h; rfl

/-- Concrete framework rotation at grid size four keeps the separation. -/
theorem witness_frame_rotation_n4 :
    surgeryDefect (conjModel (causalModel 4) rotFrame) gridDist
        ((counterfactualQueries (causalModel 4) (1, 2) GridAct.right (3, 0)).map
          (fun q => (rotFrame.toFun q.1, q.2.1, q.2.2))) = 0 ∧
      0 < surgeryDefect (conjModel (shortcutModel 4) rotFrame) gridDist
        ((counterfactualQueries (causalModel 4) (1, 2) GridAct.right (3, 0)).map
          (fun q => (rotFrame.toFun q.1, q.2.1, q.2.2))) := by
  decide

/-- A concrete `GL(2, Q)` frame rotation witness for the shear. -/
theorem witness_g_shear_invariance :
    surgeryDefect (conjModel frameProbeModel (gl2Equiv G_shear g_shear_det_ne_zero)) distUnit
        [((applyVec2 G_shear ((2 : Rat), 3)), (), (5 : Nat))] =
      surgeryDefect frameProbeModel distUnit [(((0 : Rat), 0), (), (5 : Nat))] := rfl

/-- A concrete `GL(2, Q)` frame rotation witness for the scaled shear. -/
theorem witness_g_scale_shear_invariance :
    surgeryDefect (conjModel frameProbeModel (gl2Equiv G_scale_shear g_scale_shear_det_ne_zero))
        distUnit
        [((applyVec2 G_scale_shear ((2 : Rat), 3)), (), (5 : Nat))] =
      surgeryDefect frameProbeModel distUnit [(((0 : Rat), 0), (), (5 : Nat))] := rfl

/-- Concrete raw latent length witness: the shear changes it, the defect does not. -/
theorem witness_raw_latent_l2 :
    rawLatentNormSq (applyVec2 G_shear ((1 : Rat), 0)) = 5 ∧
      rawLatentNormSq ((1 : Rat), 0) = 1 ∧
      det2 G_shear = 1 ∧ det2 G_scale_shear = 5 := by
  refine ⟨?_, ?_, g_shear_det, g_scale_shear_det⟩
  · simp only [rawLatentNormSq, applyVec2, G_shear, Rat.mul_def, Rat.add_def]
    decide
  · simp only [rawLatentNormSq, Rat.mul_def, Rat.add_def]
    rfl
