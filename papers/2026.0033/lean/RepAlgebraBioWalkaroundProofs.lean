import Init

/-!
# V3-8G Representation-Algebra Bio Boundary Walk-Around — Formal Proofs
Lean 4.37.1, `import Init` only (zero Mathlib, no floating-point, no incomplete proofs).

Three Representation-Algebra pillars plus composition law:
1. Track A / B: Organ-task cone lift separates distinct clinical phenotypes erased by the
   collapsed biomass quotient, and tissue-specific isozyme fibers expose dominant isoforms.
2. Track B: Empirical in vivo k_app chart lift eliminates eta_thermo * eta_sat double-counting,
   restoring cytosolic feasibility so inner-membrane crowding emerges as the binding limit.
3. Track A / C: Parent-safe regulatory-metabolic fibers contract the stoichiometric cone,
   preserving single-KO viability while monotonically exposing latent double-KO synthetic
   lethality and bounding uncosted redox transhydrogenase cheating.
-/

namespace RepAlgebraBioWalkaround

/-! ## Pillar 1: Organ-Task Cone Lift & Tissue-Specific Isozyme Fiber -/

/-- Minimal physiological organ-task flux tuple:
    biomass growth, heme synthesis (HMBS), cysteine transsulfuration (CBS),
    thiamine pyrophosphate synthesis (TPK1), and hepatic glycogen storage (GCK). -/
structure OrganFlux where
  vBio : Nat
  vHeme : Nat
  vCyst : Nat
  vTpp : Nat
  vGlyg : Nat
  deriving Repr, DecidableEq

/-- Collapsed biomass quotient projection used by generic whole-cell models. -/
def bioQuotient (x : OrganFlux) : Nat := x.vBio

/-- 1. The biomass quotient is lossy: it identifies a healthy cell with an organ-task KO state. -/
theorem biomass_quotient_erases_organ_tasks :
    ∃ wt ko : OrganFlux, bioQuotient wt = bioQuotient ko ∧ wt.vHeme > 0 ∧ ko.vHeme = 0 := by
  exact ⟨⟨1, 1, 1, 1, 1⟩, ⟨1, 0, 1, 1, 1⟩, rfl, by decide, rfl⟩

/-- 2. Lifting the objective to the task vector strictly separates WT from any single-task KO. -/
theorem organ_task_lift_recovers_distinction (wt ko : OrganFlux)
    (h_drop : ko.vHeme = 0) (h_wt : wt.vHeme > 0) :
    wt ≠ ko := by
  intro heq
  rw [heq, h_drop] at h_wt
  exact Nat.lt_irrefl 0 h_wt

/-- 3. Unpruned multi-isozyme OR-logic buffers single-gene KO when a paralog remains active. -/
def hexRxnActive (gckActive paralogActive : Bool) : Bool :=
  gckActive || paralogActive

theorem isozyme_fiber_buffers_generic_gpr :
    hexRxnActive false true = true := by
  rfl

/-- 4. Silencing the non-expressed paralog in a tissue fiber exposes the dominant isoform KO. -/
theorem tissue_fiber_exposes_dominant_isoform :
    hexRxnActive true false = true ∧ hexRxnActive false false = false := by
  exact ⟨rfl, rfl⟩

/-- 5. Strictly higher tissue expression share induces strictly higher scaled damage risk
    for any positive intrinsic sequence damage score `d > 0`. -/
theorem hpa_share_strictly_monotone_context (sLiver sMuscle d : Nat)
    (h_share : sMuscle < sLiver) (h_d : d > 0) :
    sMuscle * d < sLiver * d :=
  Nat.mul_lt_mul_of_pos_right h_share h_d

/-! ## Pillar 2: In Vivo `k_app` Chart Lift & No-Double-Counting -/

/-- 6. For fixed positive protein mass `m > 0`, a strictly larger effective rate denominator
    (`dApp > dEcm`) forces a strictly smaller per-flux enzyme cost (`cApp < cEcm`). -/
theorem enzyme_cost_strictly_decreases_under_kapp_chart
    (dEcm dApp cEcm cApp mass : Nat)
    (h_lt : dEcm < dApp)
    (h_mass : mass > 0)
    (h_ecm : dEcm * cEcm = mass)
    (h_app : dApp * cApp = mass) :
    cApp < cEcm := by
  have h_pos_c : cApp > 0 := by
    cases cApp with
    | zero =>
      simp at h_app
      exact False.elim (Nat.ne_of_gt h_mass h_app.symm)
    | succ k => exact Nat.succ_pos k
  have h_mul : dEcm * cApp < dEcm * cEcm := by
    rw [h_ecm, ← h_app]
    exact Nat.mul_lt_mul_of_pos_right h_lt h_pos_c
  exact Nat.lt_of_mul_lt_mul_left h_mul

/-- 7. Double-counting an attenuation factor (`etaNum < etaDen`, i.e., multiplying `k_app`
    again by `eta_thermo * eta_sat < 1`) strictly inflates predicted enzyme mass (`mass > 0`). -/
theorem double_counting_strictly_inflates_cost (mass etaNum etaDen : Nat)
    (h_mass : mass > 0) (h_att : etaNum < etaDen) :
    mass * etaNum < mass * etaDen :=
  Nat.mul_lt_mul_of_pos_left h_att h_mass

/-- 8. Removing double-counting flips a blocked state from cytosolic-infeasible to feasible
    whenever `cApp * j ≤ cap < cEcm * j`. -/
theorem kapp_rescue_restores_pool_feasibility (cApp cEcm j cap : Nat)
    (h_ok : cApp * j ≤ cap) (h_fail : cap < cEcm * j) :
    (cApp * j ≤ cap) ∧ ¬(cEcm * j ≤ cap) :=
  ⟨h_ok, Nat.not_le_of_gt h_fail⟩

/-- 9. Once cytosolic cost fits within the proteome ceiling, inner-membrane crowding binds
    uniquely whenever respiratory ATP demand exceeds the membrane ceiling. -/
theorem membrane_crowding_binds_after_cytosolic_lift
    (cApp cap mR j memCap vR : Nat)
    (h_cyto : cApp * j ≤ cap)
    (h_mem_over : memCap < mR * j)
    (h_mem_feas : mR * vR ≤ memCap) :
    (cApp * j ≤ cap) ∧ vR < j := by
  have h_lt : mR * vR < mR * j := Nat.lt_of_le_of_lt h_mem_feas h_mem_over
  exact ⟨h_cyto, Nat.lt_of_mul_lt_mul_left h_lt⟩

/-! ## Pillar 3: Fibered Regulatory-Metabolic Lift & Synthetic Lethality -/

/-- Minimal 3-pathway flux vector modeling a backup bypass (e.g. POR5/POX/ACS or unexpressed isozyme). -/
structure FiberFlux where
  vA : Nat
  vB : Nat
  vBackup : Nat
  deriving Repr, DecidableEq

/-- Total growth output. -/
def growth (f : FiberFlux) : Nat :=
  f.vA + f.vB + f.vBackup

/-- Unconstrained stoichiometric cone: backup branch open. -/
def feasibleBase (koA koB : Bool) (f : FiberFlux) : Prop :=
  f.vA ≤ (if koA then 0 else 1) ∧
  f.vB ≤ (if koB then 0 else 1) ∧
  f.vBackup ≤ 1

/-- Parent-safe regulatory fiber cone: backup branch closed (`vBackup = 0`). -/
def feasibleFiber (koA koB : Bool) (f : FiberFlux) : Prop :=
  feasibleBase koA koB f ∧ f.vBackup = 0

/-- 10. Every fiber-feasible flux belongs to the unconstrained stoichiometric cone. -/
theorem fiber_cone_contraction (koA koB : Bool) (f : FiberFlux)
    (h : feasibleFiber koA koB f) : feasibleBase koA koB f :=
  h.1

/-- 11. Closing an inactive/O2-sensitive backup preserves both single-KO parent viabilities
    while turning a hidden double KO into a certified synthetic lethal (`growth = 0`). -/
theorem parent_safe_fiber_exposes_latent_sl :
    (∃ f, feasibleBase true true f ∧ growth f ≥ 1) ∧
    (∃ f1, feasibleFiber true false f1 ∧ growth f1 = 1) ∧
    (∃ f2, feasibleFiber false true f2 ∧ growth f2 = 1) ∧
    (∀ f12, feasibleFiber true true f12 → growth f12 = 0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact ⟨⟨0, 0, 1⟩, ⟨by decide, by decide, by decide⟩, by decide⟩
  · exact ⟨⟨0, 1, 0⟩, ⟨⟨by decide, by decide, by decide⟩, rfl⟩, rfl⟩
  · exact ⟨⟨1, 0, 0⟩, ⟨⟨by decide, by decide, by decide⟩, rfl⟩, rfl⟩
  · intro f h
    have hA : f.vA = 0 := Nat.eq_zero_of_le_zero h.1.1
    have hB : f.vB = 0 := Nat.eq_zero_of_le_zero h.1.2.1
    have hBk : f.vBackup = 0 := h.2
    simp [growth, hA, hB, hBk]

/-- 12. Clamping transhydrogenase flux forbids uncosted redox cheating above `capTh`. -/
theorem transhyd_clamp_prevents_unbounded_redox_swap (vTh capTh : Nat)
    (h_clamp : vTh ≤ capTh) (h_cheat : capTh < vTh) : False :=
  Nat.not_lt_of_ge h_clamp h_cheat

/-- 13. Stacked fibers preserve synthetic lethality monotonically whenever `F2 ⊆ F1`. -/
theorem stacked_fibers_monotone_recall {α : Type}
    (F1 F2 : α → Prop) (g : α → Nat) (thr : Nat)
    (h_sub : ∀ x, F2 x → F1 x)
    (h_sl1 : ∀ x, F1 x → g x ≤ thr) :
    ∀ x, F2 x → g x ≤ thr :=
  fun x hx => h_sl1 x (h_sub x hx)

/-- 14. Binary viability thresholding collapses distinct continuous growth drops above `thr`. -/
theorem binary_viability_cutoff_lossy_vs_continuous (v1 v2 thr : Nat)
    (h1 : thr < v1) (h2 : v1 < v2) :
    (decide (v1 ≤ thr) = decide (v2 ≤ thr)) ∧ v1 ≠ v2 := by
  have h1' : ¬(v1 ≤ thr) := Nat.not_le_of_gt h1
  have h2' : ¬(v2 ≤ thr) := Nat.not_le_of_gt (Nat.lt_trans h1 h2)
  exact ⟨by simp [h1', h2'], Nat.ne_of_lt h2⟩

/-! ## Pillar 4: Representation-Algebra Dual-Bound Composition Law -/

/-- 15. Tightening a flux envelope by composing two independent bounds (`cap1`, `cap2`)
    is commutative and monotonically no looser than either bound alone. -/
theorem rep_algebra_dual_bound_comm_mono (cap1 cap2 : Nat) :
    min cap1 cap2 = min cap2 cap1 ∧
    min cap1 cap2 ≤ cap1 ∧
    min cap1 cap2 ≤ cap2 :=
  ⟨Nat.min_comm cap1 cap2, Nat.min_le_left cap1 cap2, Nat.min_le_right cap1 cap2⟩

end RepAlgebraBioWalkaround
