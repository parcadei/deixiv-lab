/-
  SpikingKanInterpProofs.lean
  Exact, fully-proved, pure-integer/rational Lean 4.37.1 formalization for Track V3-10C:
    1. LIF first-order implicit spike-timing law, monotonicity, slope amplification,
       and Heaviside off-threshold blindness.
    2. BlockDiag4 spiking compartment isolation across arbitrary time horizon T
       and arbitrary layer depth L.
    3. KAN affine spline-gauge invariance, zero-sum constant redistribution gauge,
       OP-6B-KAN derivative-variance pullback invariance, and BlockDiag4 edge
       isolation across arbitrary depth L.
-/

namespace SpikingKanInterpProofs

/-! ## Exact Integer Helpers (zero Float, zero custom axioms) -/

def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ + sumFin n (fun i => f i.succ)

theorem sumFin_congr {n : Nat} {f g : Fin n → Int}
    (h : ∀ i : Fin n, f i = g i) : sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin]
    have h0 : f ⟨0, Nat.zero_lt_succ k⟩ = g ⟨0, Nat.zero_lt_succ k⟩ := h ⟨0, Nat.zero_lt_succ k⟩
    have htail : sumFin k (fun i => f i.succ) = sumFin k (fun i => g i.succ) :=
      ih (fun i => h i.succ)
    rw [h0, htail]

theorem sumFin_zero (n : Nat) : sumFin n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin, ih]
    omega

theorem sumFin_add {n : Nat} (f g : Fin n → Int) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.succ) (fun i => g i.succ)]
    omega

theorem sumFin_mul_left {n : Nat} (a : Int) (f : Fin n → Int) :
    sumFin n (fun i => a * f i) = a * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.succ), Int.mul_add]

theorem sumFin_const (n : Nat) (c : Int) :
    sumFin n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin, ih]
    have hk : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hk, Int.add_mul, Int.one_mul]
    omega

/-! ## Exact Rational Pair Arithmetic (cross-multiplied, zero Float) -/

structure ExactQ where
  num : Int
  den : Int
  den_ne_zero : den ≠ 0

namespace ExactQ

def eqv (a b : ExactQ) : Prop :=
  a.num * b.den = b.num * a.den

theorem eqv_refl (a : ExactQ) : eqv a a := rfl

theorem eqv_symm {a b : ExactQ} (h : eqv a b) : eqv b a := h.symm

def add (a b : ExactQ) : ExactQ :=
  { num := a.num * b.den + b.num * a.den
    den := a.den * b.den
    den_ne_zero := Int.mul_ne_zero a.den_ne_zero b.den_ne_zero }

def sub (a b : ExactQ) : ExactQ :=
  { num := a.num * b.den - b.num * a.den
    den := a.den * b.den
    den_ne_zero := Int.mul_ne_zero a.den_ne_zero b.den_ne_zero }

def mul (a b : ExactQ) : ExactQ :=
  { num := a.num * b.num
    den := a.den * b.den
    den_ne_zero := Int.mul_ne_zero a.den_ne_zero b.den_ne_zero }

def neg (a : ExactQ) : ExactQ :=
  { num := -a.num
    den := a.den
    den_ne_zero := a.den_ne_zero }

def div (a b : ExactQ) (hb : b.num ≠ 0) : ExactQ :=
  { num := a.num * b.den
    den := a.den * b.num
    den_ne_zero := Int.mul_ne_zero a.den_ne_zero hb }

def ofInt (z : Int) : ExactQ :=
  { num := z, den := 1, den_ne_zero := by decide }

end ExactQ

/-! ## Part 1: LIF Implicit Spike-Timing Law & Heaviside Blindness -/

/-- Exact discrete Heaviside firing indicator. -/
def heaviside (v theta : Int) : Int :=
  if v ≥ theta then 1 else 0

/-- Implicit threshold-crossing identity: perturbing V(t) by dv requires vdot * dt = -dv. -/
theorem lif_crossing_delta_eq
    (v0 vdot theta t dv dt : Int)
    (h_base : v0 + vdot * t = theta)
    (h_pert : (v0 + dv) + vdot * (t + dt) = theta) :
    vdot * dt = -dv := by
  have hexp : v0 + dv + (vdot * t + vdot * dt) = theta := by
    rw [← Int.mul_add]
    exact h_pert
  omega

/-- Uniqueness of the first-order spike-time shift whenever membrane slope vdot ≠ 0. -/
theorem lif_crossing_dt_unique
    (vdot dv dt1 dt2 : Int)
    (hv : vdot ≠ 0)
    (h1 : vdot * dt1 = -dv)
    (h2 : vdot * dt2 = -dv) :
    dt1 = dt2 := by
  have heq : vdot * dt1 = vdot * dt2 := h1.trans h2.symm
  exact Int.eq_of_mul_eq_mul_left hv heq

/-- Threshold monotonicity: positive membrane drive shift strictly advances spike time (dt < 0). -/
theorem lif_timing_monotonic_earlier
    (vdot dv dt : Int)
    (hv : vdot > 0)
    (hdv : dv > 0)
    (h : vdot * dt = -dv) :
    dt < 0 := by
  by_cases hge : dt ≥ 0
  · have hnn : vdot * dt ≥ 0 := Int.mul_nonneg (Int.le_of_lt hv) hge
    omega
  · omega

/-- Threshold monotonicity: negative membrane drive shift strictly delays spike time (dt > 0). -/
theorem lif_timing_monotonic_later
    (vdot dv dt : Int)
    (hv : vdot > 0)
    (hdv : dv < 0)
    (h : vdot * dt = -dv) :
    dt > 0 := by
  by_cases hle : dt ≤ 0
  · have hnp : vdot * dt ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt hv) hle
    omega
  · omega

/-- Slope amplification: a slower threshold crossing produces a strictly larger shift magnitude. -/
theorem lif_slope_amplification
    (vdotSlow vdotFast dv dtSlow dtFast : Int)
    (hs_pos : vdotSlow > 0)
    (h_order : vdotSlow < vdotFast)
    (hdv : dv > 0)
    (h_slow : vdotSlow * dtSlow = -dv)
    (h_fast : vdotFast * dtFast = -dv) :
    dtSlow < dtFast ∧ dtFast < 0 := by
  have hf_pos : vdotFast > 0 := by omega
  have hdtf_neg : dtFast < 0 := lif_timing_monotonic_earlier vdotFast dv dtFast hf_pos hdv h_fast
  have heq : vdotSlow * dtSlow = vdotFast * dtFast := h_slow.trans h_fast.symm
  have hlt_prod : vdotSlow * dtSlow < vdotSlow * dtFast := by
    rw [heq]
    exact Int.mul_lt_mul_of_neg_right h_order hdtf_neg
  have hdts_lt : dtSlow < dtFast := by
    by_cases hge : dtSlow ≥ dtFast
    · have hge_prod : vdotSlow * dtSlow ≥ vdotSlow * dtFast :=
        Int.mul_le_mul_of_nonneg_left hge (Int.le_of_lt hs_pos)
      omega
    · omega
  exact ⟨hdts_lt, hdtf_neg⟩

/-- Exact rational EventProp solution dt = -dv / vdot satisfies the crossing equation identically. -/
theorem lif_exact_rational_crossing
    (v0 vdot theta t dv : Int)
    (hv : vdot ≠ 0)
    (h_base : v0 + vdot * t = theta) :
    let dt := ExactQ.div (ExactQ.ofInt (-dv)) (ExactQ.ofInt vdot) (by simpa [ExactQ.ofInt] using hv)
    let lhs := ExactQ.add (ExactQ.ofInt (v0 + dv)) (ExactQ.mul (ExactQ.ofInt vdot) (ExactQ.add (ExactQ.ofInt t) dt))
    ExactQ.eqv lhs (ExactQ.ofInt theta) := by
  intro dt lhs
  unfold ExactQ.eqv lhs dt ExactQ.add ExactQ.mul ExactQ.div ExactQ.ofInt
  dsimp only
  simp only [Int.one_mul, Int.mul_one]
  have h1 : vdot * (t * vdot + -dv) = vdot * t * vdot - vdot * dv := by
    rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm vdot t, Int.mul_assoc, Int.mul_neg]
    omega
  rw [h1]
  have h2 : (v0 + dv) * vdot + (vdot * t * vdot - vdot * dv) = (v0 + vdot * t) * vdot := by
    rw [Int.add_mul, Int.add_mul]
    rw [Int.mul_comm vdot dv]
    omega
  rw [h2, h_base]

/-- Heaviside indicator difference vanishes identically below threshold. -/
theorem lif_heaviside_blind_below
    (v dv theta : Int)
    (h1 : v < theta)
    (h2 : v + dv < theta) :
    heaviside (v + dv) theta - heaviside v theta = 0 := by
  unfold heaviside
  have hn1 : ¬(v ≥ theta) := by omega
  have hn2 : ¬(v + dv ≥ theta) := by omega
  simp [hn1, hn2]

/-- Heaviside indicator difference vanishes identically above threshold. -/
theorem lif_heaviside_blind_above
    (v dv theta : Int)
    (h1 : v ≥ theta)
    (h2 : v + dv ≥ theta) :
    heaviside (v + dv) theta - heaviside v theta = 0 := by
  unfold heaviside
  simp [h1, h2]

/-- Implicit EventProp timing sensitivity remains strictly nonzero whenever vdot > 0 and dv ≠ 0. -/
theorem lif_implicit_timing_nonzero
    (vdot dv dt : Int)
    (hdv : dv ≠ 0)
    (h : vdot * dt = -dv) :
    dt ≠ 0 := by
  intro hzero
  rw [hzero, Int.mul_zero] at h
  omega

/-- Concrete witness: off-threshold Heaviside shift is 0 while EventProp shift is nonzero. -/
theorem lif_blindness_vs_eventprop_witness :
    heaviside (80 + 5) 100 - heaviside 80 100 = 0 ∧
    (2 : Int) * (-5) = -10 ∧
    (-5 : Int) < 0 := by
  decide

/-! ## Part 2: BlockDiag4 Spiking Compartment Isolation (Arbitrary T and L) -/

inductive Compartment where
  | safety
  | reasoning
deriving DecidableEq, Repr

/-- Standard 4-block partition: blocks 0, 1 are safety; blocks 2, 3 are reasoning. -/
def blockCompartment (b : Fin 4) : Compartment :=
  if b.val < 2 then Compartment.safety else Compartment.reasoning

/-- Neuron state (membrane potential and binary spike flag) across N neurons. -/
structure LIFState (N : Nat) where
  vmem : Fin N → Int
  spikes : Fin N → Int

/-- Predicate asserting zero synaptic projection from reasoning spikes into safety somas. -/
def BlockIsolated {Nout Nin : Nat}
    (compOut : Fin Nout → Compartment)
    (compIn : Fin Nin → Compartment)
    (W : Fin Nout → Fin Nin → Int) : Prop :=
  ∀ i j, compOut i = Compartment.safety → compIn j = Compartment.reasoning → W i j = 0

/-- Two weight matrices agree on the entire safety-to-safety sub-block. -/
def AgreeOnSafety {Nout Nin : Nat}
    (compOut : Fin Nout → Compartment)
    (compIn : Fin Nin → Compartment)
    (W1 W2 : Fin Nout → Fin Nin → Int) : Prop :=
  ∀ i j, compOut i = Compartment.safety → compIn j = Compartment.safety → W1 i j = W2 i j

/-- Synaptic current received by neuron i from presynaptic spike vector s. -/
def synCurrent {Nout Nin : Nat} (W : Fin Nout → Fin Nin → Int) (s : Fin Nin → Int) (i : Fin Nout) : Int :=
  sumFin Nin (fun j => W i j * s j)

/-- Exact zero-cross-talk lemma for synaptic current into any safety neuron. -/
theorem synCurrent_isolated_eq {Nout Nin : Nat}
    (compOut : Fin Nout → Compartment)
    (compIn : Fin Nin → Compartment)
    (W1 W2 : Fin Nout → Fin Nin → Int)
    (s1 s2 : Fin Nin → Int)
    (hIso1 : BlockIsolated compOut compIn W1)
    (hIso2 : BlockIsolated compOut compIn W2)
    (hAgreeW : AgreeOnSafety compOut compIn W1 W2)
    (hAgreeS : ∀ j, compIn j = Compartment.safety → s1 j = s2 j)
    (i : Fin Nout)
    (hi : compOut i = Compartment.safety) :
    synCurrent W1 s1 i = synCurrent W2 s2 i := by
  unfold synCurrent
  apply sumFin_congr
  intro j
  cases hj : compIn j with
  | safety =>
    rw [hAgreeW i j hi hj, hAgreeS j hj]
  | reasoning =>
    rw [hIso1 i j hi hj, hIso2 i j hi hj]
    simp

/-- Single discrete-time LIF step with subtractive reset. -/
def lifStep {N : Nat}
    (beta theta : Int)
    (W : Fin N → Fin N → Int)
    (bias ext : Fin N → Int)
    (st : LIFState N) : LIFState N :=
  let u := fun i => beta * st.vmem i + synCurrent W st.spikes i + bias i + ext i
  let s := fun i => heaviside (u i) theta
  { vmem := fun i => u i - theta * s i
    spikes := s }

/-- Multi-step LIF trajectory rollout over T discrete steps. -/
def lifRollout {N : Nat}
    (beta theta : Int)
    (W : Fin N → Fin N → Int)
    (bias : Fin N → Int)
    (extSeq : Nat → Fin N → Int)
    (init : LIFState N) : Nat → LIFState N
  | 0 => init
  | t + 1 => lifStep beta theta W bias (extSeq t) (lifRollout beta theta W bias extSeq init t)

/-- Exact BlockDiag4 SNN compartment isolation across arbitrary time horizon T. -/
theorem blockDiag4_snn_exact_safety_isolation {N : Nat}
    (comp : Fin N → Compartment)
    (beta theta : Int)
    (W1 W2 : Fin N → Fin N → Int)
    (bias1 bias2 : Fin N → Int)
    (ext1 ext2 : Nat → Fin N → Int)
    (init1 init2 : LIFState N)
    (hIso1 : BlockIsolated comp comp W1)
    (hIso2 : BlockIsolated comp comp W2)
    (hAgreeW : AgreeOnSafety comp comp W1 W2)
    (hAgreeB : ∀ i, comp i = Compartment.safety → bias1 i = bias2 i)
    (hAgreeExt : ∀ t i, comp i = Compartment.safety → ext1 t i = ext2 t i)
    (hInitV : ∀ i, comp i = Compartment.safety → init1.vmem i = init2.vmem i)
    (hInitS : ∀ i, comp i = Compartment.safety → init1.spikes i = init2.spikes i) :
    ∀ t i, comp i = Compartment.safety →
      (lifRollout beta theta W1 bias1 ext1 init1 t).vmem i =
        (lifRollout beta theta W2 bias2 ext2 init2 t).vmem i ∧
      (lifRollout beta theta W1 bias1 ext1 init1 t).spikes i =
        (lifRollout beta theta W2 bias2 ext2 init2 t).spikes i := by
  intro t
  induction t with
  | zero =>
    intro i hi
    exact ⟨hInitV i hi, hInitS i hi⟩
  | succ k ih =>
    intro i hi
    simp only [lifRollout, lifStep]
    have hv_prev := (ih i hi).1
    have hcur : synCurrent W1 (lifRollout beta theta W1 bias1 ext1 init1 k).spikes i =
                synCurrent W2 (lifRollout beta theta W2 bias2 ext2 init2 k).spikes i :=
      synCurrent_isolated_eq comp comp W1 W2 _ _ hIso1 hIso2 hAgreeW (fun j hj => (ih j hj).2) i hi
    have hb := hAgreeB i hi
    have he := hAgreeExt k i hi
    have hu : beta * (lifRollout beta theta W1 bias1 ext1 init1 k).vmem i +
              synCurrent W1 (lifRollout beta theta W1 bias1 ext1 init1 k).spikes i + bias1 i + ext1 k i =
              beta * (lifRollout beta theta W2 bias2 ext2 init2 k).vmem i +
              synCurrent W2 (lifRollout beta theta W2 bias2 ext2 init2 k).spikes i + bias2 i + ext2 k i := by
      rw [hv_prev, hcur, hb, he]
    rw [hu]
    exact ⟨rfl, rfl⟩

/-- First-spike time index in {0..T} (returns none if neuron never spikes). -/
def firstSpikeTime (trace : Nat → Int) : Nat → Option Nat
  | 0 => if trace 0 = 1 then some 0 else none
  | t + 1 =>
    match firstSpikeTime trace t with
    | some k => some k
    | none => if trace (t + 1) = 1 then some (t + 1) else none

theorem firstSpikeTime_congr {tr1 tr2 : Nat → Int} (T : Nat)
    (h : ∀ t, t ≤ T → tr1 t = tr2 t) :
    firstSpikeTime tr1 T = firstSpikeTime tr2 T := by
  induction T with
  | zero =>
    simp only [firstSpikeTime]
    rw [h 0 (Nat.le_refl 0)]
  | succ k ih =>
    simp only [firstSpikeTime]
    rw [ih (fun t ht => h t (Nat.le_succ_of_le ht))]
    rw [h (k + 1) (Nat.le_refl (k + 1))]

/-- Exact zero spike-time shift on every safety neuron across arbitrary horizon T. -/
theorem blockDiag4_snn_first_spike_eq {N : Nat}
    (comp : Fin N → Compartment)
    (beta theta : Int)
    (W1 W2 : Fin N → Fin N → Int)
    (bias1 bias2 : Fin N → Int)
    (ext1 ext2 : Nat → Fin N → Int)
    (init1 init2 : LIFState N)
    (hIso1 : BlockIsolated comp comp W1)
    (hIso2 : BlockIsolated comp comp W2)
    (hAgreeW : AgreeOnSafety comp comp W1 W2)
    (hAgreeB : ∀ i, comp i = Compartment.safety → bias1 i = bias2 i)
    (hAgreeExt : ∀ t i, comp i = Compartment.safety → ext1 t i = ext2 t i)
    (hInitV : ∀ i, comp i = Compartment.safety → init1.vmem i = init2.vmem i)
    (hInitS : ∀ i, comp i = Compartment.safety → init1.spikes i = init2.spikes i)
    (T : Nat)
    (i : Fin N)
    (hi : comp i = Compartment.safety) :
    firstSpikeTime (fun t => (lifRollout beta theta W1 bias1 ext1 init1 t).spikes i) T =
      firstSpikeTime (fun t => (lifRollout beta theta W2 bias2 ext2 init2 t).spikes i) T := by
  apply firstSpikeTime_congr
  intro t _
  exact (blockDiag4_snn_exact_safety_isolation comp beta theta W1 W2 bias1 bias2 ext1 ext2 init1 init2
    hIso1 hIso2 hAgreeW hAgreeB hAgreeExt hInitV hInitS t i hi).2

/-- Feedforward multi-layer spiking network step over arbitrary depth L. -/
structure FeedforwardSpikingLayer (N : Nat) where
  W : Fin N → Fin N → Int
  bias : Fin N → Int

def runSpikingDepth {N : Nat} (theta : Int) :
    List (FeedforwardSpikingLayer N) → (Fin N → Int) → (Fin N → Int)
  | [], x => x
  | layer :: rest, x =>
    let nextSpk := fun i => heaviside (synCurrent layer.W x i + layer.bias i) theta
    runSpikingDepth theta rest nextSpk

/-- Arbitrary-depth BlockDiag4 feedforward spiking isolation (exact 0 drift on safety). -/
theorem blockDiag4_multilayer_snn_isolation {N : Nat}
    (comp : Fin N → Compartment)
    (theta : Int)
    (layers1 layers2 : List (FeedforwardSpikingLayer N))
    (hLen : layers1.length = layers2.length)
    (hIso1 : ∀ l, l ∈ layers1 → BlockIsolated comp comp l.W)
    (hIso2 : ∀ l, l ∈ layers2 → BlockIsolated comp comp l.W)
    (hAgree : ∀ idx (h1 : idx < layers1.length) (h2 : idx < layers2.length),
      AgreeOnSafety comp comp (layers1[idx]).W (layers2[idx]).W ∧
      ∀ i, comp i = Compartment.safety → (layers1[idx]).bias i = (layers2[idx]).bias i)
    (x1 x2 : Fin N → Int)
    (hx : ∀ i, comp i = Compartment.safety → x1 i = x2 i) :
    ∀ i, comp i = Compartment.safety →
      runSpikingDepth theta layers1 x1 i = runSpikingDepth theta layers2 x2 i := by
  induction layers1 generalizing layers2 x1 x2 with
  | nil =>
    cases layers2 with
    | nil => exact hx
    | cons _ _ => simp at hLen
  | cons l1 r1 ih =>
    cases layers2 with
    | nil => simp at hLen
    | cons l2 r2 =>
      have hLenR : r1.length = r2.length := by simpa using hLen
      have h0 := hAgree 0 (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
      have hNext : ∀ i, comp i = Compartment.safety →
          heaviside (synCurrent l1.W x1 i + l1.bias i) theta =
          heaviside (synCurrent l2.W x2 i + l2.bias i) theta := by
        intro i hi
        have hcur := synCurrent_isolated_eq comp comp l1.W l2.W x1 x2
          (hIso1 l1 (by simp)) (hIso2 l2 (by simp)) h0.1 hx i hi
        have hb0 : l1.bias i = l2.bias i := by simpa using h0.2 i hi
        rw [hcur, hb0]
      exact ih r2 hLenR
        (fun l hl => hIso1 l (by simp [hl]))
        (fun l hl => hIso2 l (by simp [hl]))
        (fun idx h1 h2 => hAgree (idx + 1) (Nat.succ_lt_succ h1) (Nat.succ_lt_succ h2))
        _ _ hNext

/-! ## Part 3: KAN Affine Spline-Gauge Invariance & BlockDiag4 Edge Isolation -/

/-- Exact incoming node aggregation under affine spline gauge (a * phi_i + b_i, sum b_i = b). -/
theorem kan_affine_incoming_sum {d : Nat}
    (a : Int) (phi : Fin d → Int) (shift : Fin d → Int) (b : Int)
    (hShiftSum : sumFin d shift = b) :
    sumFin d (fun i => a * phi i + shift i) = a * sumFin d phi + b := by
  rw [sumFin_add, sumFin_mul_left, hShiftSum]

/-- Exact affine spline-gauge invariance: composing incoming scale/shift with outgoing inverse domain map yields zero drift. -/
theorem kan_affine_spline_gauge_exact_invariance
    (a b h : Int)
    (ha : a ≠ 0)
    (phiOut : ExactQ → Int)
    (phiOutTilde : ExactQ → Int)
    (hAbsorb : ∀ z : ExactQ,
      phiOutTilde z = phiOut (ExactQ.div (ExactQ.sub z (ExactQ.ofInt b)) (ExactQ.ofInt a)
        (by simpa [ExactQ.ofInt] using ha)))
    (hCongr : ∀ q1 q2 : ExactQ, ExactQ.eqv q1 q2 → phiOut q1 = phiOut q2) :
    phiOutTilde (ExactQ.ofInt (a * h + b)) = phiOut (ExactQ.ofInt h) := by
  rw [hAbsorb]
  apply hCongr
  unfold ExactQ.eqv ExactQ.div ExactQ.sub ExactQ.ofInt
  dsimp only
  simp only [Int.one_mul, Int.mul_one]
  rw [Int.mul_comm h a]
  omega

/-- Zero-sum constant redistribution gauge across incoming spline edges leaves node sum invariant. -/
theorem kan_zero_sum_constant_gauge_invariance {d : Nat}
    (phi delta : Fin d → Int)
    (hZero : sumFin d delta = 0) :
    sumFin d (fun i => phi i + delta i) = sumFin d phi := by
  rw [sumFin_add, hZero]
  omega

/-- Constant shifts vanish identically from spline finite-difference derivatives. -/
theorem kan_constant_shift_deriv_invariance (phi1 phi2 delta : Int) :
    (phi2 + delta) - (phi1 + delta) = phi2 - phi1 := by
  omega

/-- OP-6B-KAN incoming-edge pullback invariance: (J/a) * (a*dphi) = J * dphi exactly. -/
theorem kan_op6b_incoming_gauge_invariance
    (J dphi a : Int) (ha : a ≠ 0) :
    ExactQ.eqv
      (ExactQ.mul
        (ExactQ.div (ExactQ.ofInt J) (ExactQ.ofInt a) (by simpa [ExactQ.ofInt] using ha))
        (ExactQ.ofInt (a * dphi)))
      (ExactQ.ofInt (J * dphi)) := by
  unfold ExactQ.eqv ExactQ.mul ExactQ.div ExactQ.ofInt
  dsimp only
  simp only [Int.one_mul, Int.mul_one]
  rw [Int.mul_assoc, Int.mul_comm a dphi, ← Int.mul_assoc, Int.mul_comm (J * dphi) a]

/-- OP-6B-KAN outgoing-edge squared Fisher-variance invariance: (dphi/a)^2 * (a^2 * varH) = dphi^2 * varH. -/
theorem kan_op6b_outgoing_squared_gauge_invariance
    (dphi varH a : Int) (ha : a ≠ 0) :
    let dphiTilde := ExactQ.div (ExactQ.ofInt dphi) (ExactQ.ofInt a) (by simpa [ExactQ.ofInt] using ha)
    let lhs := ExactQ.mul (ExactQ.mul dphiTilde dphiTilde) (ExactQ.ofInt (a * a * varH))
    ExactQ.eqv lhs (ExactQ.ofInt (dphi * dphi * varH)) := by
  intro dphiTilde lhs
  unfold ExactQ.eqv lhs dphiTilde ExactQ.mul ExactQ.div ExactQ.ofInt
  dsimp only
  simp only [Int.one_mul, Int.mul_one]
  rw [Int.mul_comm (dphi * dphi * varH) (a * a)]
  have h1 : dphi * dphi * (a * a * varH) = a * a * (dphi * dphi * varH) := by
    rw [Int.mul_comm (a * a) varH, ← Int.mul_assoc (dphi * dphi) varH (a * a),
        Int.mul_comm (dphi * dphi * varH) (a * a)]
  exact h1

/-- Single edge-spline KAN layer (zero matrix multiply, pure univariate edge map). -/
structure EdgeSplineKANLayer (N : Nat) where
  edgeFn : Fin N → Fin N → Int → Int

def kanLayerIsolated {N : Nat}
    (comp : Fin N → Compartment) (layer : EdgeSplineKANLayer N) : Prop :=
  ∀ j i x, comp j = Compartment.safety → comp i = Compartment.reasoning → layer.edgeFn j i x = 0

def kanLayerAgreeSafety {N : Nat}
    (comp : Fin N → Compartment) (l1 l2 : EdgeSplineKANLayer N) : Prop :=
  ∀ j i x, comp j = Compartment.safety → comp i = Compartment.safety → l1.edgeFn j i x = l2.edgeFn j i x

def applyKanLayer {N : Nat} (layer : EdgeSplineKANLayer N) (x : Fin N → Int) (j : Fin N) : Int :=
  sumFin N (fun i => layer.edgeFn j i (x i))

def runKanDepth {N : Nat} : List (EdgeSplineKANLayer N) → (Fin N → Int) → (Fin N → Int)
  | [], x => x
  | layer :: rest, x => runKanDepth rest (applyKanLayer layer x)

/-- Arbitrary-depth BlockDiag4 edge-spline KAN isolation (exact 0 drift on safety fiber). -/
theorem blockDiag4_kan_multilayer_isolation {N : Nat}
    (comp : Fin N → Compartment)
    (layers1 layers2 : List (EdgeSplineKANLayer N))
    (hLen : layers1.length = layers2.length)
    (hIso1 : ∀ l, l ∈ layers1 → kanLayerIsolated comp l)
    (hIso2 : ∀ l, l ∈ layers2 → kanLayerIsolated comp l)
    (hAgree : ∀ idx (h1 : idx < layers1.length) (h2 : idx < layers2.length),
      kanLayerAgreeSafety comp (layers1[idx]) (layers2[idx]))
    (x1 x2 : Fin N → Int)
    (hx : ∀ i, comp i = Compartment.safety → x1 i = x2 i) :
    ∀ j, comp j = Compartment.safety →
      runKanDepth layers1 x1 j = runKanDepth layers2 x2 j := by
  induction layers1 generalizing layers2 x1 x2 with
  | nil =>
    cases layers2 with
    | nil => exact hx
    | cons _ _ => simp at hLen
  | cons l1 r1 ih =>
    cases layers2 with
    | nil => simp at hLen
    | cons l2 r2 =>
      have hLenR : r1.length = r2.length := by simpa using hLen
      have h0 := hAgree 0 (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
      have hNext : ∀ j, comp j = Compartment.safety →
          applyKanLayer l1 x1 j = applyKanLayer l2 x2 j := by
        intro j hj
        unfold applyKanLayer
        apply sumFin_congr
        intro i
        cases hi : comp i with
        | safety =>
          rw [hx i hi]
          exact h0 j i (x2 i) hj hi
        | reasoning =>
          rw [hIso1 l1 (by simp) j i (x1 i) hj hi, hIso2 l2 (by simp) j i (x2 i) hj hi]
      exact ih r2 hLenR
        (fun l hl => hIso1 l (by simp [hl]))
        (fun l hl => hIso2 l (by simp [hl]))
        (fun idx h1 h2 => hAgree (idx + 1) (Nat.succ_lt_succ h1) (Nat.succ_lt_succ h2))
        _ _ hNext

/-! ## Concrete Non-Vacuity Witnesses -/

/-- Witness that BlockIsolated and AgreeOnSafety are jointly satisfiable on 4-block neurons. -/
theorem witness_blockdiag4_snn_nonvacuous :
    let W1 : Fin 4 → Fin 4 → Int := fun i j =>
      if blockCompartment i = blockCompartment j then (if i = j then 2 else 1) else 0
    let W2 : Fin 4 → Fin 4 → Int := fun i j =>
      if blockCompartment i = Compartment.safety ∧ blockCompartment j = Compartment.safety then
        (if i = j then 2 else 1)
      else if blockCompartment i = Compartment.reasoning then 9 else 0
    BlockIsolated blockCompartment blockCompartment W1 ∧
    BlockIsolated blockCompartment blockCompartment W2 ∧
    AgreeOnSafety blockCompartment blockCompartment W1 W2 := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j hi hj
    simp [hi, hj]
  · intro i j hi hj
    simp [hi, hj]
  · intro i j hi hj
    simp [hi, hj]

/-- Witness that slope amplification hypotheses hold concretely (vdotSlow=2 < vdotFast=5, dv=10). -/
theorem witness_slope_amplification_concrete :
    (2 : Int) > 0 ∧ (2 : Int) < 5 ∧ (10 : Int) > 0 ∧
    (2 : Int) * (-5) = -10 ∧ (5 : Int) * (-2) = -10 ∧ (-5 : Int) < -2 := by
  decide

/-- Witness that KAN zero-sum constant redistribution is non-trivial and exact. -/
theorem witness_kan_zero_sum_concrete :
    let delta : Fin 3 → Int := fun i =>
      if i.val = 0 then 7 else if i.val = 1 then -4 else -3
    sumFin 3 delta = 0 := by
  decide

end SpikingKanInterpProofs
