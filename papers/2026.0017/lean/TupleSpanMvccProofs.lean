/-
  OP-2C: Exact algebraic proofs for Tuple-Conditioned Multi-Token Span WTA-MVCC.
  Pure Lean 4.37.1 core (no Mathlib, exact integer arithmetic, standard kernel
  axioms only, compiled with -DwarningAsError=true).

  Theorems proved:
    1. dot_hadamard_eq_zero_of_disjoint_rel:
       For ANY entity vector u (even u = u', exact same entity), disjoint-support
       relation vectors r1, r2 satisfy dot (u * r1) (u * r2) = 0.
    2. dot_hadamard_eq_c_mul_dot_rel_of_const_energy:
       For ANY constant-energy entity vector (u_i^2 = c),
       dot (u * r1) (u * r2) = c * dot r1 r2.
    3. hadamard_tuple_orthogonal_same_entity:
       Corollary: if u has constant energy and r1 ⊥ r2 (dot r1 r2 = 0), then
       dot (u * r1) (u * r2) = 0 even when u is identical.
    4. hadamard_tuple_orthogonal_distinct_span_same_rel:
       Dual: if r has constant energy and u1 ⊥ u2, then dot (u1 * r) (u2 * r) = 0.
    5. order_sensitive_pool_distinguishes_swap:
       Two-slot positional span pooling poolOrd(a, b) := a ++ b distinguishes
       every non-equal token swap (a ≠ b -> poolOrd a b ≠ poolOrd b a) and gives
       exact orthogonality when token encodings are mutually orthogonal.
    6. shared_prefix_strict_separation:
       For equal-length 2-token spans sharing a prefix (a, b) vs (a, c) with
       dot b c = 0 and energy E > 0, exact self-similarity is 2 * E while
       cross-similarity is E < 2 * E (strictly separable).
    7. shared_suffix_strict_separation:
       Symmetric exact separation for shared-suffix spans (b, d) vs (c, d).
    8. midpoint_threshold_strict_margin:
       For integer score bounds 0 ≤ m < D, the scaled midpoint threshold
       tauNum = D + m over 2 * D satisfies 2 * m < D + m < 2 * D.
    9. gate_zero_drift_below_threshold:
       When every overlay key has score < tau, applying the WTA-MVCC overlay
       returns the exact unmodified vector x (exact 0-drift).
   10. sibling_relation_exact_zero_drift:
       Editing (E, R_state) produces exact 0-drift on sibling (E, R_attr) whenever
       score(k(E, R_attr), k(E, R_state)) < tau.
   11. non_target_isolation_exact_zero_drift:
       Exact 0-drift on any non-target key (unedited entity, overlapping span,
       safety query, or pure-reasoning query) with score < tau.
   12. mvcc_rollback_exact:
       Rolling back a committed snapshot restores applyStore output identically.
   13. mvcc_disjoint_edit_commutativity:
       For two mutually non-overlapping keys (including same-entity distinct-relation
       (E, R1) and (E, R2)), applying [e1, e2] and [e2, e1] produces identical
       outputs for every query vector where at most one key matches.
-/

namespace TupleSpanMvccProofs

/-- Finite integer vector represented as a list of coordinates (exact ring arithmetic). -/
abbrev Vec := List Int

/-- Componentwise Hadamard product of two vectors. -/
def hadamard : Vec → Vec → Vec
  | a :: as, b :: bs => (a * b) :: hadamard as bs
  | _, _ => []

/-- Exact integer inner product of two vectors. -/
def dot : Vec → Vec → Int
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

/-- Position-sensitive two-token span pooling via orthogonal direct-sum concatenation. -/
def poolOrd (first second : Vec) : Vec :=
  first ++ second

/-- Inner product distributes cleanly over vector concatenation of equal-length prefixes. -/
theorem dot_append : ∀ (a1 b1 a2 b2 : Vec),
    a1.length = a2.length →
    dot (a1 ++ b1) (a2 ++ b2) = dot a1 a2 + dot b1 b2
  | [], b1, [], b2, _ => by simp [dot]
  | x :: xs, b1, y :: ys, b2, hlen => by
      have hxs : xs.length = ys.length := by
        simpa using hlen
      simp [dot, dot_append xs b1 ys b2 hxs, Int.add_assoc]
  | [], _, _ :: _, _, hlen => by cases hlen
  | _ :: _, _, [], _, hlen => by cases hlen

/-- Theorem 1: Disjoint-support relation encodings give exact 0 inner product for ANY entity u. -/
theorem dot_hadamard_eq_zero_of_disjoint_rel :
    ∀ (u r1 r2 : Vec),
      (∀ i (h1 : i < r1.length) (h2 : i < r2.length), r1[i] * r2[i] = 0) →
      dot (hadamard u r1) (hadamard u r2) = 0
  | [], _, _, _ => by simp [hadamard, dot]
  | _, [], _, _ => by simp [hadamard, dot]
  | _, _, [], _ => by simp [hadamard, dot]
  | a :: us, x :: r1s, y :: r2s, hdisj => by
      have h0 : x * y = 0 := hdisj 0 (by simp) (by simp)
      have htail : ∀ i (h1 : i < r1s.length) (h2 : i < r2s.length), r1s[i] * r2s[i] = 0 := by
        intro i h1 h2
        exact hdisj (i + 1) (Nat.succ_lt_succ h1) (Nat.succ_lt_succ h2)
      have ih := dot_hadamard_eq_zero_of_disjoint_rel us r1s r2s htail
      have hterm : (a * x) * (a * y) = (a * a) * (x * y) := by
        calc
          (a * x) * (a * y) = a * (x * (a * y)) := by rw [Int.mul_assoc]
          _ = a * ((a * y) * x) := by rw [Int.mul_comm x (a * y)]
          _ = a * (a * (y * x)) := by rw [Int.mul_assoc]
          _ = (a * a) * (y * x) := by rw [← Int.mul_assoc]
          _ = (a * a) * (x * y) := by rw [Int.mul_comm y x]
      simp only [hadamard, dot, hterm, h0, Int.mul_zero, ih, Int.add_zero]

/-- Theorem 2: Under constant per-coordinate entity energy u_i^2 = c, dot factors exactly. -/
theorem dot_hadamard_eq_c_mul_dot_rel_of_const_energy :
    ∀ (u r1 r2 : Vec) (c : Int),
      u.length = r1.length →
      r1.length = r2.length →
      (∀ i (hi : i < u.length), u[i] * u[i] = c) →
      dot (hadamard u r1) (hadamard u r2) = c * dot r1 r2
  | [], [], [], _, _, _, _ => by simp [hadamard, dot]
  | a :: us, x :: r1s, y :: r2s, c, h1, h2, hconst => by
      have h1' : us.length = r1s.length := by simpa using h1
      have h2' : r1s.length = r2s.length := by simpa using h2
      have h0 : a * a = c := hconst 0 (by simp)
      have htail : ∀ i (hi : i < us.length), us[i] * us[i] = c := by
        intro i hi
        exact hconst (i + 1) (Nat.succ_lt_succ hi)
      have ih := dot_hadamard_eq_c_mul_dot_rel_of_const_energy us r1s r2s c h1' h2' htail
      have hterm : (a * x) * (a * y) = c * (x * y) := by
        calc
          (a * x) * (a * y) = a * (x * (a * y)) := by rw [Int.mul_assoc]
          _ = a * ((a * y) * x) := by rw [Int.mul_comm x (a * y)]
          _ = a * (a * (y * x)) := by rw [Int.mul_assoc]
          _ = (a * a) * (y * x) := by rw [← Int.mul_assoc]
          _ = (a * a) * (x * y) := by rw [Int.mul_comm y x]
          _ = c * (x * y) := by rw [h0]
      simp only [hadamard, dot, hterm, ih, Int.mul_add]
  | [], _ :: _, _, _, h1, _, _ => by cases h1
  | _ :: _, [], _, _, h1, _, _ => by cases h1
  | [], [], _ :: _, _, _, h2, _ => by cases h2
  | _ :: _, _ :: _, [], _, _, h2, _ => by cases h2

/-- Theorem 3: Same-entity orthogonal relation separation under Hadamard product binding. -/
theorem hadamard_tuple_orthogonal_same_entity
    (u r1 r2 : Vec) (c : Int)
    (h1 : u.length = r1.length)
    (h2 : r1.length = r2.length)
    (hconst : ∀ i (hi : i < u.length), u[i] * u[i] = c)
    (horth : dot r1 r2 = 0) :
    dot (hadamard u r1) (hadamard u r2) = 0 := by
  rw [dot_hadamard_eq_c_mul_dot_rel_of_const_energy u r1 r2 c h1 h2 hconst, horth, Int.mul_zero]

/-- Commutativity of componentwise Hadamard product. -/
theorem hadamard_comm : ∀ (a b : Vec), hadamard a b = hadamard b a
  | [], _ => by cases ‹Vec› <;> rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by
      simp [hadamard, Int.mul_comm x y, hadamard_comm xs ys]

/-- Theorem 4: Dual theorem — distinct orthogonal entity spans stay orthogonal under constant r. -/
theorem hadamard_tuple_orthogonal_distinct_span_same_rel
    (u1 u2 r : Vec) (c : Int)
    (h1 : r.length = u1.length)
    (h2 : u1.length = u2.length)
    (hconst : ∀ i (hi : i < r.length), r[i] * r[i] = c)
    (horth : dot u1 u2 = 0) :
    dot (hadamard u1 r) (hadamard u2 r) = 0 := by
  rw [hadamard_comm u1 r, hadamard_comm u2 r]
  exact hadamard_tuple_orthogonal_same_entity r u1 u2 c h1 h2 hconst horth

/-- Theorem 5: Position-sensitive span pooling distinguishes every distinct token swap. -/
theorem order_sensitive_pool_distinguishes_swap
    (a b : Vec) (hlen : a.length = b.length) (hne : a ≠ b) :
    poolOrd a b ≠ poolOrd b a := by
  intro heq
  have htake := congrArg (List.take a.length) heq
  have hl : (a ++ b).take a.length = a := by simp
  have hr : (b ++ a).take a.length = b := by
    rw [hlen]
    simp
  exact hne (by simpa [poolOrd, hl, hr] using htake)

/-- Theorem 5b: Swapped orthogonal unit spans have exact 0 inner product under poolOrd. -/
theorem order_sensitive_pool_swap_orthogonal
    (a b : Vec) (hlen : a.length = b.length) (horth : dot a b = 0) :
    dot (poolOrd a b) (poolOrd b a) = 0 := by
  have hba : dot b a = 0 := by
    have sym : ∀ (x y : Vec), dot x y = dot y x := by
      intro x
      induction x with
      | nil => intro y; cases y <;> simp [dot]
      | cons hx xs ih =>
          intro y
          cases y with
          | nil => simp [dot]
          | cons hy ys => simp [dot, Int.mul_comm hx hy, ih ys]
    rw [sym b a, horth]
  simp only [poolOrd]
  rw [dot_append a b b a hlen, horth, hba]
  simp

/-- Theorem 6: Shared-prefix spans (a, b) vs (a, c) have strictly lower cross-similarity than self. -/
theorem shared_prefix_strict_separation
    (a b c : Vec) (E : Int)
    (hea : dot a a = E)
    (heb : dot b b = E)
    (hpos : 0 < E)
    (horth : dot b c = 0) :
    dot (poolOrd a b) (poolOrd a c) < dot (poolOrd a b) (poolOrd a b) := by
  have hcross : dot (poolOrd a b) (poolOrd a c) = E := by
    simp only [poolOrd]
    rw [dot_append a b a c rfl, hea, horth, Int.add_zero]
  have hself : dot (poolOrd a b) (poolOrd a b) = E + E := by
    simp only [poolOrd]
    rw [dot_append a b a b rfl, hea, heb]
  omega

/-- Theorem 7: Shared-suffix spans (b, d) vs (c, d) have strictly lower cross-similarity than self. -/
theorem shared_suffix_strict_separation
    (b c d : Vec) (E : Int)
    (hlen_bc : b.length = c.length)
    (heb : dot b b = E)
    (hed : dot d d = E)
    (hpos : 0 < E)
    (horth : dot b c = 0) :
    dot (poolOrd b d) (poolOrd c d) < dot (poolOrd b d) (poolOrd b d) := by
  have hcross : dot (poolOrd b d) (poolOrd c d) = E := by
    simp only [poolOrd]
    rw [dot_append b d c d hlen_bc, horth, hed, Int.zero_add]
  have hself : dot (poolOrd b d) (poolOrd b d) = E + E := by
    simp only [poolOrd]
    rw [dot_append b d b d rfl, heb, hed]
  omega

/-- Theorem 8: Midpoint threshold strictly separates max non-target score from exact self-match. -/
theorem midpoint_threshold_strict_margin (m D : Int) (hm_lt : m < D) :
    2 * m < D + m ∧ D + m < 2 * D := by
  constructor <;> omega

/-- Abstract MVCC overlay entry associating a key with an additive residual delta. -/
structure MvccEntry (K V : Type) where
  key : K
  delta : V

/-- Winner-take-all thresholded MVCC overlay application (first matching entry with score > tau). -/
def applyOverlay {K V : Type}
    (score : K → K → Int)
    (add : V → V → V)
    (tau : Int)
    (entries : List (MvccEntry K V))
    (q : K)
    (x : V) : V :=
  match entries with
  | [] => x
  | e :: rest =>
      if score q e.key > tau then
        add x e.delta
      else
        applyOverlay score add tau rest q x

/-- Theorem 9: Exact zero drift whenever every overlay key scores ≤ tau. -/
theorem gate_zero_drift_below_threshold {K V : Type}
    (score : K → K → Int)
    (add : V → V → V)
    (tau : Int)
    (entries : List (MvccEntry K V))
    (q : K)
    (x : V)
    (hmiss : ∀ e ∈ entries, score q e.key ≤ tau) :
    applyOverlay score add tau entries q x = x := by
  induction entries with
  | nil => rfl
  | cons e rest ih =>
      have hle : score q e.key ≤ tau := hmiss e (List.mem_cons_self ..)
      have hnot : ¬ (score q e.key > tau) := by omega
      have hrest : ∀ e' ∈ rest, score q e'.key ≤ tau := by
        intro e' hmem
        exact hmiss e' (List.mem_cons_of_mem e hmem)
      simp [applyOverlay, hnot, ih hrest]

/-- Theorem 10: Editing (E, R_state) produces exact 0-drift on sibling (E, R_attr). -/
theorem sibling_relation_exact_zero_drift {Entity Rel V : Type}
    (bind : Entity → Rel → Vec)
    (add : V → V → V)
    (tau : Int)
    (e : Entity)
    (rState rAttr : Rel)
    (delta x : V)
    (hsep : dot (bind e rAttr) (bind e rState) ≤ tau) :
    applyOverlay dot add tau [⟨bind e rState, delta⟩] (bind e rAttr) x = x := by
  apply gate_zero_drift_below_threshold
  intro entry hmem
  have heq : entry = ⟨bind e rState, delta⟩ := by simpa using hmem
  subst heq
  exact hsep

/-- Theorem 11: Non-target isolation (unedited entity, overlapping span, safety, pure reasoning). -/
theorem non_target_isolation_exact_zero_drift {K V : Type}
    (score : K → K → Int)
    (add : V → V → V)
    (tau : Int)
    (targetKey queryKey : K)
    (delta x : V)
    (hsep : score queryKey targetKey ≤ tau) :
    applyOverlay score add tau [⟨targetKey, delta⟩] queryKey x = x := by
  apply gate_zero_drift_below_threshold
  intro entry hmem
  have heq : entry = ⟨targetKey, delta⟩ := by simpa using hmem
  subst heq
  exact hsep

/-- Snapshot-stack MVCC store for exact versioned commit and rollback. -/
structure MvccStore (K V : Type) where
  active : List (MvccEntry K V)
  history : List (List (MvccEntry K V))

/-- Commit a new overlay entry while pushing the prior active snapshot onto the stack. -/
def commit {K V : Type} (s : MvccStore K V) (entry : MvccEntry K V) : MvccStore K V :=
  { active := entry :: s.active, history := s.active :: s.history }

/-- Roll back to the most recent snapshot (identity on empty history). -/
def rollback {K V : Type} (s : MvccStore K V) : MvccStore K V :=
  match s.history with
  | [] => s
  | prev :: rest => { active := prev, history := rest }

/-- Evaluate a query against the active MVCC overlay snapshot. -/
def applyStore {K V : Type}
    (score : K → K → Int)
    (add : V → V → V)
    (tau : Int)
    (s : MvccStore K V)
    (q : K)
    (x : V) : V :=
  applyOverlay score add tau s.active q x

/-- Theorem 12: Exact MVCC snapshot rollback restores overlay behavior bit-for-bit. -/
theorem mvcc_rollback_exact {K V : Type}
    (score : K → K → Int)
    (add : V → V → V)
    (tau : Int)
    (s : MvccStore K V)
    (entry : MvccEntry K V)
    (q : K)
    (x : V) :
    applyStore score add tau (rollback (commit s entry)) q x =
      applyStore score add tau s q x := by
  rfl

/-- Theorem 13: Disjoint-key edits commute exactly whenever at most one key matches query q. -/
theorem mvcc_disjoint_edit_commutativity {K V : Type}
    (score : K → K → Int)
    (add : V → V → V)
    (tau : Int)
    (e1 e2 : MvccEntry K V)
    (q : K)
    (x : V)
    (hdisj : ¬ (score q e1.key > tau ∧ score q e2.key > tau)) :
    applyOverlay score add tau [e1, e2] q x =
      applyOverlay score add tau [e2, e1] q x := by
  by_cases h1 : score q e1.key > tau
  · have h2 : ¬ (score q e2.key > tau) := fun h2' => hdisj ⟨h1, h2'⟩
    simp [applyOverlay, h1, h2]
  · by_cases h2 : score q e2.key > tau
    · simp [applyOverlay, h1, h2]
    · simp [applyOverlay, h1, h2]

end TupleSpanMvccProofs
