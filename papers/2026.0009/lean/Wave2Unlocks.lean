/-
  Wave2Unlocks.lean
  Formal zero-sorry proofs for Wave-2 Deep-Math Unlocks #7, #8, #9, and #10
  using pure Lean 4.36.0 core (no external Mathlib dependency, instant verify).
-/

namespace Wave2Unlocks

/-! ## Unlock #7: Edit Commutator [E_A, E_B] and Abelian Orthogonality -/

/-- 2D integer/rational vector for exact algebraic identities without rounding. -/
structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq, Repr

/-- Exact dot product on Vec2. -/
def dot2 (u v : Vec2) : Int := u.x * v.x + u.y * v.y

/-- Rank-1 update operator E(k, u, v_star)(w) := w + (v_star - dot(k, w)) * u
    (modeled on a scalar-valued linear functional w -> Int with dual key u and read key k). -/
def rank1Edit (k u : Vec2) (vStar : Int) (w : Vec2) : Vec2 :=
  let r := vStar - dot2 k w
  ⟨w.x + r * u.x, w.y + r * u.y⟩

/-- Exact closed-form Edit Commutator for any two rank-1 slot edits with read keys kA, kB
    and write keys uA, uB. Proves the commutator is determined purely by the cross-couplings
    crossAB = dot(kA, uB) and crossBA = dot(kB, uA). -/
theorem edit_commutator_exact
    (kA uA kB uB w : Vec2) (vA vB : Int) :
    let eAB := rank1Edit kA uA vA (rank1Edit kB uB vB w)
    let eBA := rank1Edit kB uB vB (rank1Edit kA uA vA w)
    let rA := vA - dot2 kA w
    let rB := vB - dot2 kB w
    let cAB := dot2 kA uB
    let cBA := dot2 kB uA
    (eAB.x - eBA.x = cBA * rA * uB.x - cAB * rB * uA.x) ∧
    (eAB.y - eBA.y = cBA * rA * uB.y - cAB * rB * uA.y) := by
  simp only [rank1Edit, dot2]
  constructor <;> grind

/-- Abelian Orthogonality Theorem:
    When cross-couplings vanish (dot(kA, uB) = 0 and dot(kB, uA) = 0),
    the two rank-1 edits commute strictly: E_A(E_B(w)) = E_B(E_A(w)). -/
theorem abelian_orthogonal_edits_commute
    (kA uA kB uB w : Vec2) (vA vB : Int)
    (hAB : dot2 kA uB = 0)
    (hBA : dot2 kB uA = 0) :
    rank1Edit kA uA vA (rank1Edit kB uB vB w) =
    rank1Edit kB uB vB (rank1Edit kA uA vA w) := by
  have ⟨hx, hy⟩ := edit_commutator_exact kA uA kB uB w vA vB
  simp only [hAB, hBA, Int.zero_mul, Int.sub_zero] at hx hy
  cases h1 : rank1Edit kA uA vA (rank1Edit kB uB vB w) with
  | mk x1 y1 =>
    cases h2 : rank1Edit kB uB vB (rank1Edit kA uA vA w) with
    | mk x2 y2 =>
      simp only [h1, h2] at hx hy
      have ex : x1 = x2 := by omega
      have ey : y1 = y2 := by omega
      subst ex; subst ey; rfl

/-- Zero-Decay Retention Theorem:
    Under biorthogonal keys (dot(kA, uA) = 1, dot(kA, uB) = 0), applying E_B after E_A
    preserves E_A's exact stored value kA^T W = vA. -/
theorem orthogonal_edit_zero_decay
    (kA uA kB uB w : Vec2) (vA vB : Int)
    (hSelf : dot2 kA uA = 1)
    (hCross : dot2 kA uB = 0) :
    dot2 kA (rank1Edit kB uB vB (rank1Edit kA uA vA w)) = vA := by
  simp only [rank1Edit, dot2] at hSelf hCross ⊢
  grind

/-! ## Unlock #8: Quantum Observational Equivalence & Conditional Expectation -/

/-- Scaled (by sqrt(2)) Hadamard and Rotated 2-branch circuits:
    M_plus:  W_+ = [[1,  1], [ 1, -1]], R_+ = [[1,  1], [ 1, -1]]
    M_minus: W_- = [[1,  1], [-1,  1]], R_- = [[1, -1], [ 1,  1]]
    R_+ * W_+ = 2 * I and R_- * W_- = 2 * I identically! -/
def wPlus (s : Vec2) : Vec2 := ⟨s.x + s.y, s.x - s.y⟩
def rPlus (h : Vec2) : Vec2 := ⟨h.x + h.y, h.x - h.y⟩

def wMinus (s : Vec2) : Vec2 := ⟨s.x + s.y, s.y - s.x⟩
def rMinus (h : Vec2) : Vec2 := ⟨h.x - h.y, h.x + h.y⟩

/-- Identical end-to-end input-output map: both circuits equal 2 * id on all inputs. -/
theorem circuits_io_identical (s : Vec2) :
    rPlus (wPlus s) = ⟨2 * s.x, 2 * s.y⟩ ∧
    rMinus (wMinus s) = ⟨2 * s.x, 2 * s.y⟩ := by
  simp only [rPlus, wPlus, rMinus, wMinus]
  constructor <;> (congr 1 <;> omega)

/-- Identical single-axis causal intervention response along e1 = (1, 0):
    A single basis probe cannot distinguish M_plus from M_minus. -/
theorem single_axis_probe_blind :
    rPlus ⟨1, 0⟩ = rMinus ⟨1, 0⟩ := by
  decide

/-- Identical passive activation distribution on the Rademacher input ensemble {-1, +1}^2:
    Both circuits map the 4-element input multiset to the exact same 4 hidden states
    {(2,0), (-2,0), (0,2), (0,-2)} (merely permuted), so ALL passive moments agree identically. -/
theorem passive_hidden_support_identical :
    let inputs : List Vec2 := [⟨1, 1⟩, ⟨1, -1⟩, ⟨-1, 1⟩, ⟨-1, -1⟩]
    inputs.map wPlus = [⟨2, 0⟩, ⟨0, 2⟩, ⟨0, -2⟩, ⟨-2, 0⟩] ∧
    inputs.map wMinus = [⟨2, 0⟩, ⟨0, -2⟩, ⟨0, 2⟩, ⟨-2, 0⟩] := by
  decide

/-- Non-commuting rotated tomographic probes p_+ = (1, 1) and p_- = (1, -1)
    strictly separate M_plus from M_minus! -/
theorem rotated_tomographic_probes_separate :
    rPlus ⟨1, 1⟩ ≠ rMinus ⟨1, 1⟩ ∧
    rPlus ⟨1, -1⟩ ≠ rMinus ⟨1, -1⟩ := by
  decide

/-- 2x2 Matrix for exact State-Preserving Conditional Expectation (pinching onto diagonal subalgebra). -/
structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq, Repr

def matMul (X Y : Mat2) : Mat2 :=
  ⟨X.a * Y.a + X.b * Y.c, X.a * Y.b + X.b * Y.d,
   X.c * Y.a + X.d * Y.c, X.c * Y.b + X.d * Y.d⟩

def matTrace (X : Mat2) : Int := X.a + X.d

/-- Orthogonal pinching conditional expectation E(X) = P X P + (I - P) X (I - P)
    for P = diag(1, 0). -/
def condExp (X : Mat2) : Mat2 := ⟨X.a, 0, 0, X.d⟩

theorem condExp_idempotent (X : Mat2) :
    condExp (condExp X) = condExp X := by
  simp [condExp]

theorem condExp_unital :
    condExp ⟨1, 0, 0, 1⟩ = ⟨1, 0, 0, 1⟩ := by
  rfl

theorem condExp_trace_preserving (X : Mat2) :
    matTrace (condExp X) = matTrace X := by
  simp [matTrace, condExp]

theorem condExp_state_preserving (rho X : Mat2) :
    matTrace (matMul (condExp rho) (condExp X)) =
    matTrace (matMul (condExp rho) X) := by
  simp [matTrace, matMul, condExp]

theorem condExp_bimodule (A B X : Mat2) :
    condExp (matMul (condExp A) (matMul X (condExp B))) =
    matMul (condExp A) (matMul (condExp X) (condExp B)) := by
  simp [condExp, matMul]

/-! ## Unlock #9: Tropical Polytope Half-Space Duality Soundness -/

/-- Exact tropical half-space certification for a list of affine constraints (c_i, tau_i):
    A point x is certified safe iff every supporting half-space holds. -/
def safeByConstraints (constraints : List (Vec2 × Int)) (x : Vec2) : Prop :=
  ∀ c ∈ constraints, dot2 c.1 x ≤ c.2

/-- Tropical max-constraint functional: max_i (dot(c_i, x) - tau_i). -/
def tropicalMax (constraints : List (Vec2 × Int)) (x : Vec2) : Int :=
  match constraints with
  | [] => -1  -- vacuous empty constraint set
  | (c, tau) :: rest =>
    rest.foldl (fun acc p => max acc (dot2 p.1 x - p.2)) (dot2 c x - tau)

private theorem foldl_max_le_zero_iff (xs : List (Vec2 × Int)) (x : Vec2) (acc : Int) :
    xs.foldl (fun a p => max a (dot2 p.1 x - p.2)) acc ≤ 0 ↔
    acc ≤ 0 ∧ ∀ p ∈ xs, dot2 p.1 x - p.2 ≤ 0 := by
  induction xs generalizing acc with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, List.mem_cons, forall_eq_or_imp]
    rw [ih]
    constructor
    · intro ⟨hmax, htl⟩
      refine ⟨?_, ?_, htl⟩
      · exact Int.le_trans (Int.le_max_left _ _) hmax
      · exact Int.le_trans (Int.le_max_right _ _) hmax
    · intro ⟨hacc, hhd, htl⟩
      exact ⟨Int.max_le.mpr ⟨hacc, hhd⟩, htl⟩

/-- Soundness & Completeness of Tropical Half-Space Certification:
    tropicalMax <= 0 iff every supporting hyperplane constraint holds (0% false-safe leakage). -/
theorem tropical_halfspace_iff_safe (constraints : List (Vec2 × Int)) (x : Vec2) :
    tropicalMax constraints x ≤ 0 ↔ safeByConstraints constraints x := by
  cases constraints with
  | nil =>
    simp [tropicalMax, safeByConstraints]
  | cons hd tl =>
    simp only [tropicalMax, safeByConstraints, List.mem_cons, forall_eq_or_imp]
    rw [foldl_max_le_zero_iff]
    constructor
    · rintro ⟨h1, h2⟩
      exact ⟨by omega, fun p hp => by have := h2 p hp; omega⟩
    · rintro ⟨h1, h2⟩
      exact ⟨by omega, fun p hp => by have := h2 p hp; omega⟩

/-- Zero False-Safe Leakage Theorem:
    If a single supporting constraint is violated (dot(c, x) > tau), tropical certification
    strictly rejects x (tropicalMax > 0). -/
theorem single_wall_blocks_violation
    (constraints : List (Vec2 × Int)) (x : Vec2) (c : Vec2 × Int)
    (hMem : c ∈ constraints)
    (hViol : dot2 c.1 x > c.2) :
    ¬ (tropicalMax constraints x ≤ 0) := by
  rw [tropical_halfspace_iff_safe]
  intro hSafe
  have h := hSafe c hMem
  omega

/-! ## Unlock #10: Frozen-Trunk Orthogonal Slot Invariance Under Benign Updates -/

/-- A partitioned state with frozen trunk wTrunk and isolated slot wSlot. -/
structure SplitState where
  wTrunk : Vec2
  wSlot : Vec2
deriving DecidableEq, Repr

/-- Benign downstream gradient update projected strictly into the trunk subspace:
    slot weights are never modified (0% drift, 0% snap-back under arbitrary K steps). -/
def benignStep (g : Vec2) (s : SplitState) : SplitState :=
  ⟨⟨s.wTrunk.x - g.x, s.wTrunk.y - g.y⟩, s.wSlot⟩

/-- After ANY finite sequence of benign trunk updates, the stored slot fact is strictly
    invariant: exact 0.0% snap-back across arbitrary horizon K. -/
theorem frozen_trunk_slot_invariant (grads : List Vec2) (s : SplitState) :
    (grads.foldl (fun st g => benignStep g st) s).wSlot = s.wSlot := by
  induction grads generalizing s with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.foldl_cons]
    rw [ih]
    rfl

end Wave2Unlocks
