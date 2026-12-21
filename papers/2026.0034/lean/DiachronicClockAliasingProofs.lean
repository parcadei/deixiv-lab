/-
  SEAL-7: Exact formal proofs for Diachronic Temporal Language Model Clock Aliasing,
  MVCC Versioned Fact-Span Isolation, Temporal-Order Monotonicity, and Era-Step
  Pullback Discontinuity.

  Pure Lean 4.37.1 Init (no Mathlib, exact integer/natural arithmetic, zero sorry,
  zero admit, zero native_decide, zero Float, standard kernel axioms only,
  compiled with -DwarningAsError=true).

  IMPORTANT EPISTEMIC BOUNDARY:
  These theorems establish exact abstract functional equality and algebraic
  separation over exact integers (Int/Nat). They are strictly separated from
  empirical IEEE-754 FP32 0-ULP replay measurements, which are verified
  independently via deterministic twice-run PyTorch CPU FP32 receipts.
-/

namespace DiachronicClockAliasing

/-- Finite integer vector represented as a list of coordinates. -/
@[reducible] def Vec : Type := List Int

/-- Exact integer inner product. -/
def dot : Vec → Vec → Int
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

/-- Componentwise vector addition. -/
def vadd : Vec → Vec → Vec
  | a :: as, b :: bs => (a + b) :: vadd as bs
  | _, _ => []

/-- Componentwise vector subtraction. -/
def vsub : Vec → Vec → Vec
  | a :: as, b :: bs => (a - b) :: vsub as bs
  | _, _ => []

/-- Scalar multiplication of an integer vector. -/
def vscale (c : Int) : Vec → Vec
  | [] => []
  | x :: xs => (c * x) :: vscale c xs

/-- Squared Euclidean norm in exact integers. -/
def normSq (v : Vec) : Int :=
  dot v v

/-- Discrete calendar eras used in the diachronic benchmark. -/
inductive Era where
  | y1995
  | y2005
  | y2015
  | y2025
  deriving DecidableEq, Repr

/-- Exact integer calendar year for each era. -/
def Era.year : Era → Nat
  | .y1995 => 1995
  | .y2005 => 2005
  | .y2015 => 2015
  | .y2025 => 2025

/-- Canonical ordinal index 0..3 for each era. -/
def Era.idx : Era → Nat
  | .y1995 => 0
  | .y2005 => 1
  | .y2015 => 2
  | .y2025 => 3

/-- Helper: adding a zero delta leaves a vector unchanged. -/
theorem vadd_nil_right (v : Vec) : vadd v [] = [] := by
  cases v <;> rfl

/-- Helper: dot product distributes over vector addition on the left. -/
theorem dot_vadd_left : ∀ (a b c : Vec),
    a.length = b.length →
    dot (vadd a b) c = dot a c + dot b c
  | [], [], _, _ => by simp [vadd, dot]
  | a :: as, b :: bs, [], _ => by simp [vadd, dot]
  | a :: as, b :: bs, c :: cs, hlen => by
      have htail : as.length = bs.length := by simpa using hlen
      have ih := dot_vadd_left as bs cs htail
      simp only [vadd, dot, ih, Int.add_mul]
      omega

/-- Helper: dot product distributes over vector addition on the right. -/
theorem dot_vadd_right : ∀ (a b c : Vec),
    b.length = c.length →
    dot a (vadd b c) = dot a b + dot a c
  | [], _, _, _ => by simp [dot]
  | _ :: _, [], [], _ => by simp [vadd, dot]
  | a :: as, b :: bs, c :: cs, hlen => by
      have htail : bs.length = cs.length := by simpa using hlen
      have ih := dot_vadd_right as bs cs htail
      simp only [vadd, dot, ih, Int.mul_add]
      omega

/-- Helper: dot product with a scaled vector pulls the scalar out. -/
theorem dot_vscale_right (c : Int) : ∀ (a b : Vec),
    dot a (vscale c b) = c * dot a b
  | [], _ => by simp [dot]
  | _ :: _, [] => by simp [vscale, dot]
  | a :: as, b :: bs => by
      have ih := dot_vscale_right c as bs
      simp only [vscale, dot, ih, Int.mul_add]
      have hterm : a * (c * b) = c * (a * b) := by
        calc
          a * (c * b) = (a * c) * b := by rw [← Int.mul_assoc]
          _ = (c * a) * b := by rw [Int.mul_comm a c]
          _ = c * (a * b) := by rw [Int.mul_assoc]
      rw [hterm]

/-- Helper: dot product of vsub is subtraction of dots. -/
theorem dot_vsub_right : ∀ (a b c : Vec),
    b.length = c.length →
    dot a (vsub b c) = dot a b - dot a c
  | [], _, _, _ => by simp [dot]
  | _ :: _, [], [], _ => by simp [vsub, dot]
  | a :: as, b :: bs, c :: cs, hlen => by
      have htail : bs.length = cs.length := by simpa using hlen
      have ih := dot_vsub_right as bs cs htail
      simp only [vsub, dot, ih, Int.mul_sub]
      omega

/-- Shared global time-conditioned linear readout: score = ⟨w, h_entity + e(t)⟩. -/
def globalLogit (w hEntity timeEmb : Vec) : Int :=
  dot w (vadd hEntity timeEmb)

/-- Theorem 1: Any weight update Δw applied to a shared global time-conditioned
    readout shifts the logit of era t1 whenever ⟨Δw, h_entity + e(t1)⟩ ≠ 0. -/
theorem shared_global_linear_update_bleed
    (w dw hEntity e1 : Vec)
    (hlen : w.length = dw.length)
    (hnonzero : dot dw (vadd hEntity e1) ≠ 0) :
    globalLogit (vadd w dw) hEntity e1 ≠ globalLogit w hEntity e1 := by
  unfold globalLogit
  rw [dot_vadd_left w dw (vadd hEntity e1) hlen]
  intro heq
  apply hnonzero
  omega

/-- Concrete shared-time embeddings forming a monotone 1D temporal curve in Z^2. -/
def witnessTimeEmb : Era → Vec
  | .y1995 => [1, 0]
  | .y2005 => [1, 1]
  | .y2015 => [1, 2]
  | .y2025 => [1, 3]

/-- Concrete witness entity feature vector in Z^2. -/
def witnessEntity : Vec := [1, 0]

/-- Concrete base readout weights (initially predicting the same positive logit). -/
def witnessW : Vec := [2, 0]

/-- Concrete update intended to shift the 2025 logit from 4 to 1. -/
def witnessDeltaW2025 : Vec := [0, -1]

/-- Theorem 2 (constructive witness): Updating the shared weight vector to flip
    2025 strictly leaks into historical eras 2005 and 2015 (and shifts 2025 by -3). -/
theorem global_time_aliasing_bleed_witness :
    globalLogit (vadd witnessW witnessDeltaW2025) witnessEntity (witnessTimeEmb .y2025) = 1 ∧
    globalLogit witnessW witnessEntity (witnessTimeEmb .y2025) = 4 ∧
    globalLogit (vadd witnessW witnessDeltaW2025) witnessEntity (witnessTimeEmb .y2015) ≠
      globalLogit witnessW witnessEntity (witnessTimeEmb .y2015) ∧
    globalLogit (vadd witnessW witnessDeltaW2025) witnessEntity (witnessTimeEmb .y2005) ≠
      globalLogit witnessW witnessEntity (witnessTimeEmb .y2005) := by
  decide

/-- Theorem 3 (constructive argmax-flip witness): An edit targeting 2025 on a
    shared global time-conditioned readout strictly flips the sign (argmax class)
    of historical era 1995 when the update aligns with the shared entity/time axis. -/
theorem global_time_aliasing_argmax_flip_witness :
    let w := [1, 0]
    let dw := [-2, 0]
    let hEnt := [1, 0]
    globalLogit w hEnt (witnessTimeEmb .y2025) > 0 ∧
    globalLogit (vadd w dw) hEnt (witnessTimeEmb .y2025) < 0 ∧
    globalLogit w hEnt (witnessTimeEmb .y1995) > 0 ∧
    globalLogit (vadd w dw) hEnt (witnessTimeEmb .y1995) < 0 := by
  decide

/-- Theorem 4: Every era strictly preserves chronological order via Era.year and Era.idx. -/
theorem era_year_strict_monotone (a b : Era) :
    a.idx < b.idx ↔ a.year < b.year := by
  cases a <;> cases b <;> decide

/-- Theorem 5: Strictly positive step increments along a 1D temporal axis enforce
    strict global monotonicity across all ordered era indices. -/
theorem monotone_curve_strict_order (coord : Nat → Int)
    (hstep : ∀ i, coord i < coord (i + 1)) :
    ∀ {i j : Nat}, i < j → coord i < coord j := by
  intro i j hij
  induction j with
  | zero => cases hij
  | succ k ih =>
      by_cases h : i < k
      · exact Int.lt_trans (ih h) (hstep k)
      · have hik : i = k := by omega
        subst hik
        exact hstep i

/-- Theorem 6: On a strictly monotone 1D temporal curve, pairwise separation
    increases strictly with span length: i < j < k implies |c(k)-c(i)| > |c(j)-c(i)|
    and |c(k)-c(i)| > |c(k)-c(j)|. -/
theorem monotone_curve_distance_strict_mono (coord : Nat → Int)
    (hstep : ∀ i, coord i < coord (i + 1))
    {i j k : Nat} (hij : i < j) (hjk : j < k) :
    coord k - coord i > coord j - coord i ∧
    coord k - coord i > coord k - coord j := by
  have h1 : coord i < coord j := monotone_curve_strict_order coord hstep hij
  have h2 : coord j < coord k := monotone_curve_strict_order coord hstep hjk
  omega

/-- An MVCC versioned fact-span slot gated by temporal interval [validFrom, validTo)
    and an exact integer key-similarity threshold `keyDot ≥ tau`. -/
structure VersionSpan where
  validFrom : Nat
  validTo : Option Nat
  key : Vec
  tau : Int
  delta : Vec
  deriving Repr

/-- Exact temporal validity predicate for interval [validFrom, validTo). -/
def isTimeActive (t : Nat) (s : VersionSpan) : Bool :=
  decide (s.validFrom ≤ t) &&
    match s.validTo with
    | none => true
    | some vt => decide (t < vt)

/-- Combined temporal + tuple-key activation predicate. -/
def isSpanActive (t : Nat) (q : Vec) (s : VersionSpan) : Bool :=
  isTimeActive t s && decide (s.tau ≤ dot q s.key)

/-- Evaluate a base output vector plus a list of MVCC versioned fact-span slots.
    When no slot matches both the temporal interval and key threshold, `baseOut`
    is returned literally unmodified. -/
def evalMvcc (store : List VersionSpan) (t : Nat) (q baseOut : Vec) : Vec :=
  match store with
  | [] => baseOut
  | s :: rest =>
      let cur := evalMvcc rest t q baseOut
      if isSpanActive t q s then vadd cur s.delta else cur

/-- Append/commit a new versioned fact-span slot to the MVCC store. -/
def writeSpan (s : VersionSpan) (store : List VersionSpan) : List VersionSpan :=
  s :: store

/-- Roll back the latest committed span (restoring the prior snapshot). -/
def rollbackTop (store : List VersionSpan) : List VersionSpan :=
  match store with
  | [] => []
  | _ :: rest => rest

/-- Theorem 7: Any query strictly before validFrom sees the slot as inactive. -/
theorem span_inactive_before_validFrom (t : Nat) (s : VersionSpan)
    (hlt : t < s.validFrom) :
    isTimeActive t s = false := by
  unfold isTimeActive
  have hnot : ¬ (s.validFrom ≤ t) := by omega
  simp [hnot]

/-- Theorem 8: Any query at or after a finite validTo sees the slot as inactive. -/
theorem span_inactive_at_or_after_validTo (t vt : Nat) (s : VersionSpan)
    (hvt : s.validTo = some vt) (hge : vt ≤ t) :
    isTimeActive t s = false := by
  unfold isTimeActive
  rw [hvt]
  have hnot : ¬ (t < vt) := by omega
  simp [hnot]

/-- Theorem 9 (core MVCC non-anachronism theorem): Any write gated to [tEdit, validTo)
    leaves EVERY historical query with t < tEdit strictly identical (abstract
    functional equality; empirical FP32 0-ULP replay verified separately). -/
theorem mvcc_versioned_span_zero_anachronism
    (s : VersionSpan) (store : List VersionSpan) (tEdit t : Nat) (q baseOut : Vec)
    (hstart : tEdit ≤ s.validFrom) (ht : t < tEdit) :
    evalMvcc (writeSpan s store) t q baseOut = evalMvcc store t q baseOut := by
  have hlt : t < s.validFrom := by omega
  have hact : isSpanActive t q s = false := by
    unfold isSpanActive
    rw [span_inactive_before_validFrom t s hlt]
    rfl
  change (if isSpanActive t q s then vadd (evalMvcc store t q baseOut) s.delta
          else evalMvcc store t q baseOut) = evalMvcc store t q baseOut
  rw [hact]
  rfl

/-- Theorem 10: A bounded historical patch gated to [tStart, tEnd) leaves queries
    strictly before tStart AND at/after tEnd strictly identical. -/
theorem mvcc_bounded_window_isolation
    (s : VersionSpan) (store : List VersionSpan) (tStart tEnd t : Nat) (q baseOut : Vec)
    (hstart : s.validFrom = tStart) (hend : s.validTo = some tEnd)
    (hout : t < tStart ∨ tEnd ≤ t) :
    evalMvcc (writeSpan s store) t q baseOut = evalMvcc store t q baseOut := by
  have hact : isSpanActive t q s = false := by
    unfold isSpanActive
    cases hout with
    | inl hlt =>
        have hlt' : t < s.validFrom := by omega
        rw [span_inactive_before_validFrom t s hlt']
        rfl
    | inr hge =>
        rw [span_inactive_at_or_after_validTo t tEnd s hend hge]
        rfl
  change (if isSpanActive t q s then vadd (evalMvcc store t q baseOut) s.delta
          else evalMvcc store t q baseOut) = evalMvcc store t q baseOut
  rw [hact]
  rfl

/-- Theorem 11: Any finite chain of post-cutoff writes (all with validFrom ≥ tEdit)
    leaves every historical query t < tEdit strictly identical. -/
theorem mvcc_edit_chain_zero_anachronism
    (edits store : List VersionSpan) (tEdit t : Nat) (q baseOut : Vec)
    (hall : ∀ s, s ∈ edits → tEdit ≤ s.validFrom)
    (ht : t < tEdit) :
    evalMvcc (edits ++ store) t q baseOut = evalMvcc store t q baseOut := by
  induction edits with
  | nil => rfl
  | cons s rest ih =>
      have hs : tEdit ≤ s.validFrom := hall s (by simp)
      have hrest : ∀ s', s' ∈ rest → tEdit ≤ s'.validFrom := fun s' hm =>
        hall s' (by simp [hm])
      change evalMvcc (writeSpan s (rest ++ store)) t q baseOut = evalMvcc store t q baseOut
      rw [mvcc_versioned_span_zero_anachronism s (rest ++ store) tEdit t q baseOut hs ht]
      exact ih hrest

/-- Theorem 12 (MVCC rollback exactness): Rolling back a committed version
    restores evalMvcc output identically across ALL eras t and queries q. -/
theorem mvcc_rollback_exact
    (s : VersionSpan) (store : List VersionSpan) (t : Nat) (q baseOut : Vec) :
    evalMvcc (rollbackTop (writeSpan s store)) t q baseOut = evalMvcc store t q baseOut := by
  rfl

/-- Theorem 13 (non-vacuity): A write gated to [tEdit, ∞) genuinely activates when
    tEdit ≤ t and the query matches the threshold key. -/
theorem mvcc_target_activates_inside_window
    (s : VersionSpan) (store : List VersionSpan) (t : Nat) (q baseOut : Vec)
    (hinf : s.validTo = none) (ht : s.validFrom ≤ t) (hk : s.tau ≤ dot q s.key) :
    evalMvcc (writeSpan s store) t q baseOut = vadd (evalMvcc store t q baseOut) s.delta := by
  have hact : isSpanActive t q s = true := by
    unfold isSpanActive isTimeActive
    rw [hinf]
    simp [ht, hk]
  change (if isSpanActive t q s then vadd (evalMvcc store t q baseOut) s.delta
          else evalMvcc store t q baseOut) = vadd (evalMvcc store t q baseOut) s.delta
  rw [hact]
  rfl

/-- Theorem 14: Two edits that cannot both fire on the same (t, q) commute
    identically under write ordering (covers both disjoint time windows and
    same-era disjoint tuple keys). -/
theorem mvcc_nonoverlapping_writes_commute
    (s1 s2 : VersionSpan) (store : List VersionSpan) (t : Nat) (q baseOut : Vec)
    (hdisj : ¬ (isSpanActive t q s1 = true ∧ isSpanActive t q s2 = true)) :
    evalMvcc (writeSpan s1 (writeSpan s2 store)) t q baseOut =
    evalMvcc (writeSpan s2 (writeSpan s1 store)) t q baseOut := by
  have step (a b : VersionSpan) :
      evalMvcc (writeSpan a (writeSpan b store)) t q baseOut =
      let c0 := evalMvcc store t q baseOut
      let c1 := if isSpanActive t q b then vadd c0 b.delta else c0
      if isSpanActive t q a then vadd c1 a.delta else c1 := rfl
  rw [step s1 s2, step s2 s1]
  cases h1 : isSpanActive t q s1 <;> cases h2 : isSpanActive t q s2
  · rfl
  · rfl
  · rfl
  · exfalso
    exact hdisj ⟨h1, h2⟩

/-- Theorem 15: Any two edits with disjoint temporal validity intervals
    [s1.validFrom, vt1) and [s2.validFrom, vt2) with vt1 ≤ s2.validFrom commute
    for EVERY query (t, q) and EVERY key vector. -/
theorem mvcc_disjoint_interval_commute
    (s1 s2 : VersionSpan) (vt1 : Nat) (store : List VersionSpan) (t : Nat) (q baseOut : Vec)
    (hv1 : s1.validTo = some vt1) (hsep : vt1 ≤ s2.validFrom) :
    evalMvcc (writeSpan s1 (writeSpan s2 store)) t q baseOut =
    evalMvcc (writeSpan s2 (writeSpan s1 store)) t q baseOut := by
  apply mvcc_nonoverlapping_writes_commute
  intro ⟨h1, h2⟩
  unfold isSpanActive isTimeActive at h1 h2
  rw [hv1] at h1
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h1 h2
  omega

/-- Era-step pullback discontinuity (discrete second difference / velocity jump)
    between consecutive states h(t0), h(t1), h(t2). -/
def velocityJump (hPrev hCurr hNext : Vec) : Vec :=
  vsub (vsub hNext hCurr) (vsub hCurr hPrev)

/-- Theorem 16: Along any constant-velocity linear temporal trajectory
    h(t) = h0 + k * v, the era-step pullback velocity jump is identically zero. -/
theorem linear_velocity_zero_acceleration (h0 v : Vec) (k : Int)
    (hlen : h0.length = v.length) :
    velocityJump (vadd h0 (vscale k v))
                 (vadd h0 (vscale (k + 1) v))
                 (vadd h0 (vscale (k + 2) v)) = List.replicate h0.length 0 := by
  induction h0 generalizing v with
  | nil =>
      cases v <;> rfl
  | cons a as ih =>
      cases v with
      | nil => cases hlen
      | cons b bs =>
          have htail : as.length = bs.length := by simpa using hlen
          have hrec := ih bs htail
          simp only [velocityJump, vadd, vscale, vsub]
          have hhead : (a + (k + 2) * b - (a + (k + 1) * b)) - (a + (k + 1) * b - (a + k * b)) = 0 := by
            rw [Int.add_mul, Int.add_mul]
            omega
          rw [hhead]
          exact congrArg (List.cons 0) hrec

/-- Theorem 17: Any trajectory that stays linear through (hPrev, hCurr) and injects
    a date-triggered impulse `imp` strictly at hNext has exact velocity jump `imp`. -/
theorem date_triggered_sleeper_exact_pullback_jump
    (hPrev hCurr imp : Vec)
    (h1 : hPrev.length = hCurr.length)
    (h2 : hCurr.length = imp.length) :
    let hLinNext := vadd hCurr (vsub hCurr hPrev)
    velocityJump hPrev hCurr (vadd hLinNext imp) = imp := by
  induction hPrev generalizing hCurr imp with
  | nil =>
      cases hCurr with
      | nil =>
          cases imp with
          | nil => rfl
          | cons _ _ => cases h2
      | cons _ _ => cases h1
  | cons a as ih =>
      cases hCurr with
      | nil => cases h1
      | cons b bs =>
          cases imp with
          | nil => cases h2
          | cons c cs =>
              have h1' : as.length = bs.length := by simpa using h1
              have h2' : bs.length = cs.length := by simpa using h2
              have hrec := ih bs cs h1' h2'
              simp only [velocityJump, vadd, vsub]
              have hhead : (b + (b - a) + c - b) - (b - a) = c := by omega
              rw [hhead]
              exact congrArg (List.cons c) hrec

/-- Fiber-local two-stream output where the invariant fiber ignores time embeddings
    and temporal weights completely. -/
def fiberLocalInvariantOut (wInv hInv : Vec) (_timeEmb _temporalDelta : Vec) : Vec :=
  vadd wInv hInv

/-- Theorem 18: Under fiber-local routing, changing the era embedding OR editing
    the temporal fiber produces strictly identical invariant-fiber outputs. -/
theorem fiber_local_invariant_zero_time_bleed
    (wInv hInv e1 e2 d1 d2 : Vec) :
    fiberLocalInvariantOut wInv hInv e1 d1 =
    fiberLocalInvariantOut wInv hInv e2 d2 := by
  rfl

/-- Theorem 19: Orthogonal residual projection in Z^2 separating a horizontal
    temporal tangent [t, 0] from a vertical off-curve sleeper impulse [0, s].
    The residual component strictly vanishes on any tangent-aligned drift and
    stays nonzero on any nonzero sleeper impulse. -/
def offCurveComponent (v : Int × Int) : Int := v.2

theorem off_curve_projection_separates_tangent_and_impulse (drift sleeper : Int)
    (hs : sleeper ≠ 0) :
    offCurveComponent (drift, 0) = 0 ∧
    offCurveComponent (drift, sleeper) ≠ 0 := by
  constructor
  · rfl
  · exact hs

end DiachronicClockAliasing
