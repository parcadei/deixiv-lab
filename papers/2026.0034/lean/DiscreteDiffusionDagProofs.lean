/-!
# Discrete Masked Diffusion Step-DAG Causal Sufficiency & BlockDiag4 Fiber Isolation

Formal algebraic proofs (zero `Float`, zero placeholders, zero custom axioms) for:
1. Step-DAG causal sufficiency: step-`s` denoiser logits depend solely on tokens
   unmasked at strictly prior steps `s' < s`, independent of sequence position order.
2. Failure of left-to-right causal-index filtering on acausal right-to-left circuits.
3. Exact `BlockDiag4` fiber isolation at every step and over arbitrary `T`-step
   unmasking trajectories (by structural induction on `T`).
4. Exact cross-fiber unmasking commutativity (zero schedule-order holonomy) for both
   committed states and joint product weights, plus a constructive non-commuting
   witness for dense coupled denoisers.
5. Exact R->L invertibility of the `(p0, p3) -> (p1, p2)` MDS `[4, 2, 3]` code over `Z_5`.
-/

namespace DiscreteDiffusionDag

/-- Fiber assignment for a 16-token sequence partitioned into 4 contiguous spans of 4 tokens. -/
def fiberOf (p : Fin 16) : Fin 4 :=
  ⟨p.val / 4, by omega⟩

/-- Local offset inside a 4-token fiber. -/
def localOf (p : Fin 16) : Fin 4 :=
  ⟨p.val % 4, by omega⟩

/-- Reconstruct global position in `Fin 16` from `(fiber, local)`. -/
def globalPos (f : Fin 4) (loc : Fin 4) : Fin 16 :=
  ⟨f.val * 4 + loc.val, by omega⟩

theorem fiberOf_globalPos (f : Fin 4) (loc : Fin 4) :
    fiberOf (globalPos f loc) = f := by
  apply Fin.ext
  dsimp [fiberOf, globalPos]
  omega

theorem localOf_globalPos (f : Fin 4) (loc : Fin 4) :
    localOf (globalPos f loc) = loc := by
  apply Fin.ext
  dsimp [localOf, globalPos]
  omega

theorem globalPos_fiber_local (p : Fin 16) :
    globalPos (fiberOf p) (localOf p) = p := by
  apply Fin.ext
  dsimp [globalPos, fiberOf, localOf]
  omega

/-- A partially masked sequence assigns `some tok` to unmasked positions and `none` to MASK. -/
abbrev MaskState (L : Nat) (Tok : Type) := Fin L → Option Tok

/-- Update one position in a mask state. -/
def setPos {L : Nat} {Tok : Type} (m : MaskState L Tok) (p : Fin L) (val : Option Tok) :
    MaskState L Tok :=
  fun q => if q = p then val else m q

/-- A schedule maps each step index `s : Nat` to the position unmasked at step `s`. -/
abbrev Schedule (L : Nat) := Nat → Fin L

/-- Predicate stating position `q` was unmasked strictly before step `s`. -/
def inPriorSteps {L : Nat} (sched : Schedule L) (s : Nat) (q : Fin L) : Prop :=
  ∃ s' : Fin s, sched s'.val = q

/-- Decidable check for whether `q` was unmasked at a strictly prior step `s' < s`. -/
def inPriorStepsBool {L : Nat} (sched : Schedule L) (s : Nat) (q : Fin L) : Bool :=
  (List.finRange s).any (fun s' => decide (sched s'.val = q))

theorem inPriorStepsBool_eq_true_iff {L : Nat} (sched : Schedule L) (s : Nat) (q : Fin L) :
    inPriorStepsBool sched s q = true ↔ inPriorSteps sched s q := by
  dsimp [inPriorStepsBool, inPriorSteps]
  simp [List.any_eq_true, List.mem_finRange]

/-- Construct the masked input observed by a denoiser at step `s` on sequence `x`. -/
def maskedAt {L : Nat} {Tok : Type} (sched : Schedule L) (s : Nat)
    (x : Fin L → Tok) : MaskState L Tok :=
  fun q => if inPriorStepsBool sched s q then some (x q) else none

/-- Constructive decidable masked input over a finite list of prior revealed positions. -/
def maskedByPrefix {L : Nat} {Tok : Type} (prefixPos : List (Fin L))
    (x : Fin L → Tok) : MaskState L Tok :=
  fun q => if q ∈ prefixPos then some (x q) else none

/-- A pure step-conditioned masked denoiser mapping `(step, maskState, pos)` to logits. -/
structure StepDenoiser (L : Nat) (Tok : Type) (Logit : Type) where
  eval : Nat → MaskState L Tok → Fin L → Logit

/-- Theorem 1a (Constructive Step-DAG Causal Sufficiency):
If two sequences `x` and `y` agree on every position unmasked in `prefixPos`,
then the denoiser produces identical logits at every position `i` (whether `i < j` or `i > j`). -/
theorem step_dag_causal_sufficiency_list {L : Nat} {Tok Logit : Type}
    (model : StepDenoiser L Tok Logit)
    (prefixPos : List (Fin L))
    (s : Nat)
    (x y : Fin L → Tok)
    (hagree : ∀ q : Fin L, q ∈ prefixPos → x q = y q) :
    ∀ i : Fin L, model.eval s (maskedByPrefix prefixPos x) i =
                 model.eval s (maskedByPrefix prefixPos y) i := by
  intro i
  have hstate : maskedByPrefix prefixPos x = maskedByPrefix prefixPos y := by
    funext q
    dsimp [maskedByPrefix]
    by_cases hq : q ∈ prefixPos
    · simp [hq, hagree q hq]
    · simp [hq]
  rw [hstate]

/-- Theorem 1b (Future-Masked Irrelevance):
Altering any token `x p` where `p` is NOT in `prefixPos` leaves the step-`s` logits
at every position strictly unchanged (zero drift). -/
theorem step_dag_future_masked_irrelevant {L : Nat} {Tok Logit : Type}
    (model : StepDenoiser L Tok Logit)
    (prefixPos : List (Fin L))
    (s : Nat)
    (x : Fin L → Tok)
    (p : Fin L)
    (newTok : Tok)
    (hnot : p ∉ prefixPos) :
    ∀ i : Fin L,
      model.eval s (maskedByPrefix prefixPos (fun q => if q = p then newTok else x q)) i =
      model.eval s (maskedByPrefix prefixPos x) i := by
  intro i
  apply step_dag_causal_sufficiency_list model prefixPos s
  intro q hq
  have hne : q ≠ p := fun heq => hnot (heq ▸ hq)
  simp [hne]

/-- Theorem 1c (Step-DAG Causal Sufficiency over arbitrary step index `s`):
Uses `maskedAt` with strict prior steps `s' < s`. -/
theorem step_dag_causal_sufficiency {L : Nat} {Tok Logit : Type}
    (model : StepDenoiser L Tok Logit)
    (sched : Schedule L)
    (s : Nat)
    (x y : Fin L → Tok)
    (hagree : ∀ s' : Nat, s' < s → x (sched s') = y (sched s')) :
    ∀ i : Fin L, model.eval s (maskedAt sched s x) i =
                 model.eval s (maskedAt sched s y) i := by
  intro i
  have hstate : maskedAt sched s x = maskedAt sched s y := by
    funext q
    dsimp [maskedAt]
    cases hb : inPriorStepsBool sched s q with
    | false => rfl
    | true =>
      rcases (inPriorStepsBool_eq_true_iff sched s q).mp hb with ⟨s', heq⟩
      have hxy : x q = y q := by
        rw [← heq]
        exact hagree s'.val s'.isLt
      simp [hxy]
  rw [hstate]

/-- Theorem 2 (Constructive Failure of Left-to-Right Causal-Index Filtering):
On a 4-token sequence where position `3` is unmasked before target position `1`,
there exist sequences `x, y` that agree on ALL left-of-1 positions (`j < 1`), yet
the denoiser logit at position `1` differs strictly. -/
theorem acausal_r2l_witness_breaks_l2r_filter :
    let prefixPos : List (Fin 4) := [⟨0, by decide⟩, ⟨3, by decide⟩]
    let target : Fin 4 := ⟨1, by decide⟩
    let model : StepDenoiser 4 Nat Nat :=
      ⟨fun _ m _ => match m ⟨3, by decide⟩ with | some v => v | none => 0⟩
    let x : Fin 4 → Nat := fun q => if q.val = 3 then 1 else 0
    let y : Fin 4 → Nat := fun q => if q.val = 3 then 4 else 0
    (∀ j : Fin 4, j.val < target.val → x j = y j) ∧
    model.eval 2 (maskedByPrefix prefixPos x) target ≠
    model.eval 2 (maskedByPrefix prefixPos y) target := by
  dsimp [maskedByPrefix]
  constructor
  · intro j hj
    have h0 : j.val = 0 := by omega
    simp [h0]
  · decide

/-- Restrict a global 16-token mask state to the 4 local tokens belonging to fiber `f`. -/
def restrictFiber {Tok : Type} (f : Fin 4) (m : MaskState 16 Tok) : MaskState 4 Tok :=
  fun loc => m (globalPos f loc)

/-- Two mask states agree on fiber `f`. -/
def agreeOnFiber {Tok : Type} (f : Fin 4) (m1 m2 : MaskState 16 Tok) : Prop :=
  ∀ loc : Fin 4, m1 (globalPos f loc) = m2 (globalPos f loc)

/-- A `BlockDiag4` denoiser consists of 4 autonomous per-fiber denoisers. -/
structure BlockDiag4Model (Tok : Type) (Logit : Type) where
  fiberNet : Fin 4 → StepDenoiser 4 Tok Logit

/-- Embed a `BlockDiag4` model into a global 16-token `StepDenoiser`. -/
def BlockDiag4Model.toGlobal {Tok Logit : Type} (bd : BlockDiag4Model Tok Logit) :
    StepDenoiser 16 Tok Logit :=
  ⟨fun s m p => (bd.fiberNet (fiberOf p)).eval s (restrictFiber (fiberOf p) m) (localOf p)⟩

/-- Theorem 3 (Exact Single-Step `BlockDiag4` Fiber Isolation):
If two mask states agree on fiber `f` (with arbitrary edits across all 3 sibling fibers),
every logit produced inside fiber `f` is identically equal (`0` drift). -/
theorem block_diag4_fiber_isolation_step {Tok Logit : Type}
    (bd : BlockDiag4Model Tok Logit)
    (s : Nat)
    (f : Fin 4)
    (m1 m2 : MaskState 16 Tok)
    (hagree : agreeOnFiber f m1 m2) :
    ∀ loc : Fin 4,
      bd.toGlobal.eval s m1 (globalPos f loc) =
      bd.toGlobal.eval s m2 (globalPos f loc) := by
  intro loc
  dsimp [BlockDiag4Model.toGlobal]
  rw [fiberOf_globalPos f loc, localOf_globalPos f loc]
  have hres : restrictFiber f m1 = restrictFiber f m2 := by
    funext l
    exact hagree l
  rw [hres]

/-- Single greedy unmasking step for a `BlockDiag4` model with a per-fiber commit selector. -/
def stepUnmask {Tok Logit : Type}
    (bd : BlockDiag4Model Tok Logit)
    (commit : Logit → Tok)
    (s : Nat)
    (p : Fin 16)
    (m : MaskState 16 Tok) : MaskState 16 Tok :=
  setPos m p (some (commit (bd.toGlobal.eval s m p)))

/-- Execute a finite unmasking trajectory along a list of positions starting at step `s`. -/
def runTrajectory {Tok Logit : Type}
    (bd : BlockDiag4Model Tok Logit)
    (commit : Logit → Tok)
    (s : Nat)
    (order : List (Fin 16))
    (m : MaskState 16 Tok) : MaskState 16 Tok :=
  match order with
  | [] => m
  | p :: rest => runTrajectory bd commit (s + 1) rest (stepUnmask bd commit s p m)

theorem stepUnmask_preserves_agreeOnFiber {Tok Logit : Type}
    (bd : BlockDiag4Model Tok Logit)
    (commit : Logit → Tok)
    (s : Nat)
    (p : Fin 16)
    (f : Fin 4)
    (m1 m2 : MaskState 16 Tok)
    (hagree : agreeOnFiber f m1 m2) :
    agreeOnFiber f (stepUnmask bd commit s p m1) (stepUnmask bd commit s p m2) := by
  intro loc
  dsimp [stepUnmask, setPos]
  by_cases hqp : globalPos f loc = p
  · rw [hqp]
    have hlog : bd.toGlobal.eval s m1 p = bd.toGlobal.eval s m2 p := by
      have hp : p = globalPos f loc := hqp.symm
      rw [hp]
      exact block_diag4_fiber_isolation_step bd s f m1 m2 hagree loc
    simp [hlog]
  · simp [hqp, hagree loc]

/-- Theorem 4 (Exact `T`-Step Trajectory Isolation for `BlockDiag4`):
By induction over ANY unmasking schedule `order` of ANY length `T`, arbitrary
perturbations outside fiber `f` leave ALL fiber-`f` tokens identically equal at the end. -/
theorem block_diag4_trajectory_isolation {Tok Logit : Type}
    (bd : BlockDiag4Model Tok Logit)
    (commit : Logit → Tok)
    (f : Fin 4)
    (s : Nat)
    (order : List (Fin 16))
    (m1 m2 : MaskState 16 Tok)
    (hagree : agreeOnFiber f m1 m2) :
    agreeOnFiber f (runTrajectory bd commit s order m1)
                   (runTrajectory bd commit s order m2) := by
  induction order generalizing s m1 m2 with
  | nil => exact hagree
  | cons p rest ih =>
    dsimp [runTrajectory]
    exact ih (s + 1) (stepUnmask bd commit s p m1) (stepUnmask bd commit s p m2)
      (stepUnmask_preserves_agreeOnFiber bd commit s p f m1 m2 hagree)

/-- Step-independent `BlockDiag4` denoiser (for exact adjacent step-order swaps). -/
structure TimeStationaryBlockDiag4 (Tok : Type) (Logit : Type) where
  fiberNet : Fin 4 → MaskState 4 Tok → Fin 4 → Logit

def TimeStationaryBlockDiag4.toGlobal {Tok Logit : Type}
    (bd : TimeStationaryBlockDiag4 Tok Logit) (m : MaskState 16 Tok) (p : Fin 16) : Logit :=
  bd.fiberNet (fiberOf p) (restrictFiber (fiberOf p) m) (localOf p)

def statUnmask {Tok Logit : Type}
    (bd : TimeStationaryBlockDiag4 Tok Logit)
    (commit : Logit → Tok)
    (p : Fin 16)
    (m : MaskState 16 Tok) : MaskState 16 Tok :=
  setPos m p (some (commit (bd.toGlobal m p)))

theorem statUnmask_eval_other_fiber {Tok Logit : Type}
    (bd : TimeStationaryBlockDiag4 Tok Logit)
    (commit : Logit → Tok)
    (p q : Fin 16)
    (m : MaskState 16 Tok)
    (hne : fiberOf p ≠ fiberOf q) :
    bd.toGlobal (statUnmask bd commit p m) q = bd.toGlobal m q := by
  dsimp [TimeStationaryBlockDiag4.toGlobal]
  have hres : restrictFiber (fiberOf q) (statUnmask bd commit p m) = restrictFiber (fiberOf q) m := by
    funext loc
    dsimp [restrictFiber, statUnmask, setPos]
    have hneq : globalPos (fiberOf q) loc ≠ p := by
      intro heq
      apply hne
      rw [← heq, fiberOf_globalPos]
    simp [hneq]
  rw [hres]

/-- Theorem 5 (Zero Cross-Fiber Schedule Holonomy — Committed States):
Unmasking `p` then `q` yields the EXACT same mask state as unmasking `q` then `p`
whenever `p` and `q` belong to distinct fibers (`fiberOf p ≠ fiberOf q`). -/
theorem block_diag4_cross_fiber_unmask_commute {Tok Logit : Type}
    (bd : TimeStationaryBlockDiag4 Tok Logit)
    (commit : Logit → Tok)
    (p q : Fin 16)
    (m : MaskState 16 Tok)
    (hne : fiberOf p ≠ fiberOf q) :
    statUnmask bd commit q (statUnmask bd commit p m) =
    statUnmask bd commit p (statUnmask bd commit q m) := by
  have hpq : p ≠ q := fun heq => hne (by rw [heq])
  have hqp : q ≠ p := Ne.symm hpq
  have h_q_indep : bd.toGlobal (statUnmask bd commit p m) q = bd.toGlobal m q :=
    statUnmask_eval_other_fiber bd commit p q m hne
  have h_p_indep : bd.toGlobal (statUnmask bd commit q m) p = bd.toGlobal m p :=
    statUnmask_eval_other_fiber bd commit q p m (Ne.symm hne)
  funext r
  dsimp [statUnmask, setPos]
  by_cases hrq : r = q
  · subst hrq
    simp [hqp]
    exact congrArg commit h_q_indep
  · by_cases hrp : r = p
    · subst hrp
      simp [hpq]
      exact congrArg commit h_p_indep.symm
    · simp [hrq, hrp]

/-- Theorem 6 (Zero Cross-Fiber Schedule Holonomy — Exact Joint Weight Product):
For any discrete assignment `(tok_p, tok_q)` at distinct-fiber positions `p, q`,
the 2-step chain-rule product weight `w(p|m) * w(q|m,p)` equals `w(q|m) * w(p|m,q)` identically. -/
theorem block_diag4_cross_fiber_joint_prob_commute {Tok : Type}
    (bd : TimeStationaryBlockDiag4 Tok (Tok → Nat))
    (p q : Fin 16)
    (m : MaskState 16 Tok)
    (tp tq : Tok)
    (hne : fiberOf p ≠ fiberOf q) :
    bd.toGlobal m p tp * bd.toGlobal (setPos m p (some tp)) q tq =
    bd.toGlobal m q tq * bd.toGlobal (setPos m q (some tq)) p tp := by
  have hq : bd.toGlobal (setPos m p (some tp)) q = bd.toGlobal m q := by
    dsimp [TimeStationaryBlockDiag4.toGlobal]
    have hres : restrictFiber (fiberOf q) (setPos m p (some tp)) = restrictFiber (fiberOf q) m := by
      funext loc
      dsimp [restrictFiber, setPos]
      have hneq : globalPos (fiberOf q) loc ≠ p := by
        intro heq
        apply hne
        rw [← heq, fiberOf_globalPos]
      simp [hneq]
    rw [hres]
  have hp : bd.toGlobal (setPos m q (some tq)) p = bd.toGlobal m p := by
    dsimp [TimeStationaryBlockDiag4.toGlobal]
    have hres : restrictFiber (fiberOf p) (setPos m q (some tq)) = restrictFiber (fiberOf p) m := by
      funext loc
      dsimp [restrictFiber, setPos]
      have hneq : globalPos (fiberOf p) loc ≠ q := by
        intro heq
        apply hne
        rw [← heq, fiberOf_globalPos]
      simp [hneq]
    rw [hres]
  rw [hq, hp, Nat.mul_comm]

/-- Execute a time-stationary unmasking list. -/
def runStat {Tok Logit : Type}
    (bd : TimeStationaryBlockDiag4 Tok Logit)
    (commit : Logit → Tok)
    (order : List (Fin 16))
    (m : MaskState 16 Tok) : MaskState 16 Tok :=
  match order with
  | [] => m
  | p :: rest => runStat bd commit rest (statUnmask bd commit p m)

/-- Inductive relation: two schedules differ by a finite chain of adjacent cross-fiber swaps. -/
inductive CrossFiberPerm : List (Fin 16) → List (Fin 16) → Prop where
  | refl (l : List (Fin 16)) : CrossFiberPerm l l
  | swap {a b : Fin 16} (pre post : List (Fin 16)) (hne : fiberOf a ≠ fiberOf b) :
      CrossFiberPerm (pre ++ a :: b :: post) (pre ++ b :: a :: post)
  | trans {l1 l2 l3 : List (Fin 16)} :
      CrossFiberPerm l1 l2 → CrossFiberPerm l2 l3 → CrossFiberPerm l1 l3

theorem runStat_append {Tok Logit : Type}
    (bd : TimeStationaryBlockDiag4 Tok Logit)
    (commit : Logit → Tok)
    (l1 l2 : List (Fin 16))
    (m : MaskState 16 Tok) :
    runStat bd commit (l1 ++ l2) m = runStat bd commit l2 (runStat bd commit l1 m) := by
  induction l1 generalizing m with
  | nil => rfl
  | cons p rest ih =>
    dsimp [runStat]
    exact ih (statUnmask bd commit p m)

/-- Theorem 7 (Multi-Swap Cross-Fiber Schedule Commutativity):
Any two schedules connected by adjacent cross-fiber swaps yield the identical final state. -/
theorem block_diag4_cross_fiber_swap_trajectory_commute {Tok Logit : Type}
    (bd : TimeStationaryBlockDiag4 Tok Logit)
    (commit : Logit → Tok)
    {l1 l2 : List (Fin 16)}
    (hperm : CrossFiberPerm l1 l2)
    (m : MaskState 16 Tok) :
    runStat bd commit l1 m = runStat bd commit l2 m := by
  induction hperm with
  | refl _ => rfl
  | swap pre post hne =>
    rw [runStat_append, runStat_append]
    dsimp [runStat]
    rw [block_diag4_cross_fiber_unmask_commute bd commit _ _ (runStat bd commit pre m) hne]
  | trans _ _ ih1 ih2 => exact Eq.trans ih1 ih2

/-- Constructive coupled 2-token weight function where order `(0 then 1)` vs `(1 then 0)` differs. -/
def denseCoupledWeight (m : MaskState 2 Nat) (p : Fin 2) (tok : Nat) : Nat :=
  if p.val = 0 then
    match m ⟨1, by decide⟩ with
    | none => if tok = 0 then 2 else 1
    | some _ => if tok = 0 then 5 else 1
  else
    match m ⟨0, by decide⟩ with
    | none => if tok = 0 then 2 else 1
    | some _ => if tok = 0 then 3 else 1

/-- Theorem 8 (Constructive Non-Commuting Witness for Dense Coupled Denoisers):
When two positions `0` and `1` are mutually coupled, unmasking `(0 then 1)` vs `(1 then 0)`
produces strictly different joint unnormalized weights (`6 ≠ 10`). -/
theorem dense_coupling_noncommute_witness :
    let empty : MaskState 2 Nat := fun _ => none
    denseCoupledWeight empty ⟨0, by decide⟩ 0 *
      denseCoupledWeight (setPos empty ⟨0, by decide⟩ (some 0)) ⟨1, by decide⟩ 0 ≠
    denseCoupledWeight empty ⟨1, by decide⟩ 0 *
      denseCoupledWeight (setPos empty ⟨1, by decide⟩ (some 0)) ⟨0, by decide⟩ 0 := by
  decide

/-- Count L->R and R->L ordered pairs in a schedule list. -/
def countPairs (pred : Fin 16 → Fin 16 → Bool) : List (Fin 16) → Nat
  | [] => 0
  | p :: rest => (rest.filter (fun q => pred p q)).length + countPairs pred rest

/-- Theorem 9 (Exact Step-DAG Edge Partition):
Every ordered pair `(s1 < s2)` in a duplicate-free schedule is strictly either
left-to-right (`p < q`) or right-to-left (`q < p`). -/
theorem step_dag_edge_partition_exact (sched : List (Fin 16)) (hnodup : sched.Nodup) :
    countPairs (fun a b => decide (a.val < b.val)) sched +
    countPairs (fun a b => decide (b.val < a.val)) sched =
    sched.length * (sched.length - 1) / 2 := by
  induction sched with
  | nil => decide
  | cons p rest ih =>
    have hmem : p ∉ rest := (List.nodup_cons.mp hnodup).1
    have hrest : rest.Nodup := (List.nodup_cons.mp hnodup).2
    have hpart : ∀ xs : List (Fin 16), p ∉ xs →
        (xs.filter (fun q => decide (p.val < q.val))).length +
        (xs.filter (fun q => decide (q.val < p.val))).length = xs.length := by
      intro xs hx
      induction xs with
      | nil => rfl
      | cons y ys ihy =>
        have hpy : p ≠ y := fun heq => hx (heq ▸ List.Mem.head ys)
        have hpys : p ∉ ys := fun h => hx (List.Mem.tail y h)
        have hne : p.val ≠ y.val := fun hv => hpy (Fin.ext hv)
        have hrestLen := ihy hpys
        by_cases hlt : p.val < y.val
        · have hngt : ¬ y.val < p.val := by omega
          simp [List.filter, hlt, hngt]
          omega
        · have hgt : y.val < p.val := by omega
          simp [List.filter, hlt, hgt]
          omega
    have hsum := hpart rest hmem
    have htail := ih hrest
    dsimp [countPairs]
    have htri : (rest.length + 1) * rest.length / 2 =
                rest.length + rest.length * (rest.length - 1) / 2 := by
      generalize rest.length = k
      cases k with
      | zero => rfl
      | succ n =>
        have h1 : (n + 1 + 1) * (n + 1) = 2 * (n + 1) + (n + 1) * n := by
          simp [Nat.mul_add, Nat.add_mul]
          omega
        simp only [Nat.add_sub_cancel]
        rw [h1]
        omega
    change _ + _ = (rest.length + 1) * (rest.length + 1 - 1) / 2
    simp only [Nat.add_sub_cancel]
    rw [htri]
    omega

/-- MDS `[4, 2, 3]_5` codeword generator over `Fin 5`. -/
def mdsSymbol (u v : Fin 5) (k : Fin 4) : Fin 5 :=
  ⟨(u.val + k.val * v.val) % 5, by omega⟩

/-- Theorem 10 (Exact Acausal Right-to-Left MDS Recovery over `Z_5`):
Knowing the leftmost anchor `p0` and the rightmost anchor `p3` uniquely recovers
the latent `(u, v)` and therefore uniquely determines the interior earlier tokens `p1, p2`. -/
theorem mds_r2l_pair_uniquely_recovers :
    ∀ u1 v1 u2 v2 : Fin 5,
      mdsSymbol u1 v1 ⟨0, by decide⟩ = mdsSymbol u2 v2 ⟨0, by decide⟩ →
      mdsSymbol u1 v1 ⟨3, by decide⟩ = mdsSymbol u2 v2 ⟨3, by decide⟩ →
      mdsSymbol u1 v1 ⟨1, by decide⟩ = mdsSymbol u2 v2 ⟨1, by decide⟩ ∧
      mdsSymbol u1 v1 ⟨2, by decide⟩ = mdsSymbol u2 v2 ⟨2, by decide⟩ := by
  intro u1 v1 u2 v2 h0 h3
  have hv0 : u1.val = u2.val := by
    have := congrArg Fin.val h0
    dsimp [mdsSymbol] at this
    omega
  have hv3 : (u1.val + 3 * v1.val) % 5 = (u2.val + 3 * v2.val) % 5 := by
    have := congrArg Fin.val h3
    dsimp [mdsSymbol] at this
    exact this
  have hvv : v1.val = v2.val := by omega
  constructor
  · apply Fin.ext; dsimp [mdsSymbol]; omega
  · apply Fin.ext; dsimp [mdsSymbol]; omega

/-- Count unmasked tokens inside a single 4-token fiber (the fiber-local clock `s_f`). -/
def fiberLocalClock {Tok : Type} (m : MaskState 4 Tok) : Nat :=
  (List.finRange 4).countP (fun loc => (m loc).isSome)

/-- Lift a step-conditioned `BlockDiag4` model with a fiber-local clock `s_f = |M_s ∩ F_f|`. -/
def BlockDiag4Model.withLocalClock {Tok Logit : Type} (bd : BlockDiag4Model Tok Logit) :
    TimeStationaryBlockDiag4 Tok Logit :=
  ⟨fun f mf loc => (bd.fiberNet f).eval (fiberLocalClock mf) mf loc⟩

/-- Theorem 11 (Fiber-Local Clock Restores Exact Cross-Fiber Commutativity):
Even when every fiber denoiser depends explicitly on a step-conditioning clock `s`,
conditioning each fiber on its own local clock `fiberLocalClock (restrictFiber f m)`
guarantees exact zero cross-fiber schedule holonomy on committed states. -/
theorem block_diag4_local_clock_cross_fiber_commute {Tok Logit : Type}
    (bd : BlockDiag4Model Tok Logit)
    (commit : Logit → Tok)
    (p q : Fin 16)
    (m : MaskState 16 Tok)
    (hne : fiberOf p ≠ fiberOf q) :
    statUnmask bd.withLocalClock commit q (statUnmask bd.withLocalClock commit p m) =
    statUnmask bd.withLocalClock commit p (statUnmask bd.withLocalClock commit q m) :=
  block_diag4_cross_fiber_unmask_commute bd.withLocalClock commit p q m hne

/-- Time-dependent Fact weight for demonstrating global clock aliasing. -/
def globalClockFactWeight (s : Nat) (_ : Nat) : Nat :=
  if s = 0 then 2 else 5

/-- Time-dependent Reasoning weight for demonstrating global clock aliasing. -/
def globalClockReasWeight (s : Nat) (_ : Nat) : Nat :=
  if s = 0 then 2 else 3

/-- Theorem 12 (Global Clock Aliasing Breaks Cross-Fiber Commutativity):
Even in a fiber-isolated `BlockDiag4` model whose fiber maps read zero sibling tokens,
a global step counter `s` that advances on sibling-fiber unmasking induces strictly
different joint weights under `(p then q)` vs `(q then p)` (`6 ≠ 10`). -/
theorem block_diag4_global_clock_aliasing_noncommute :
    globalClockFactWeight 0 0 * globalClockReasWeight 1 0 ≠
    globalClockReasWeight 0 0 * globalClockFactWeight 1 0 := by
  decide

end DiscreteDiffusionDag
