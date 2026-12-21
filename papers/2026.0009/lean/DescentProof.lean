/-!
# Formal Proofs for Wave-3 Deep-Math Unlocks (#11, #12, #13)

Standalone Lean 4.36.0 formalization (zero external dependencies, zero `sorry`):
- `computation_descent_iff` (Unlock #12, A-REP-06): An endomorphism `F : A -> A`
  descends across a surjective quotient/projection `q : A -> B` iff `F` preserves
  `q`-fibers (`q a₁ = q a₂ -> q (F a₁) = q (F a₂)`).
- `computation_descent_unique`: The descended operator `G : B -> B` is unique.
- `computation_descent_comp`: Descent is functorial under composition.
- `legality_before_kernel` (Unlock #12, A-REP-07): Safety preservation on the
  quotient predicate `safe : B -> Prop` lifts to `safe ∘ q` without requiring `q`
  to be injective (no full internal kernel identification needed).
- `kernel_irrelevant_for_legality`: Distinct internal interventions `F₁ ≠ F₂`
  that induce the same descended operator share the exact same legality certificate.
- `ecc_unique_decode_within_radius` (Unlock #13): Under any metric satisfying
  symmetry and the triangle inequality, a codebook with minimum separation
  `d_min ≥ 2 * t + 1` guarantees strict unique nearest-neighbor decoding within
  radius `t`.
- `anti_stationarity_rejects_hedge` (Unlock #11): For integer-scaled probabilities
  (exact arithmetic without floating-point rounding), any hedging midpoint within
  strict distance `ε / 2` of `1 / 2` fails the anti-stationarity margin `Δp ≥ ε`.
-/

namespace Wave3Math

/-- A-REP-06 (Computation Descent):
    Given a surjective quotient map `q : A → B` and an endomorphism `F : A → A`,
    there exists a descended operator `G : B → B` satisfying `G (q a) = q (F a)`
    if and only if `F` respects the fibers of `q`. -/
theorem computation_descent_iff {A B : Type} (q : A → B) (hq : Function.Surjective q)
    (F : A → A) :
    (∃ G : B → B, ∀ a : A, G (q a) = q (F a)) ↔
      (∀ a₁ a₂ : A, q a₁ = q a₂ → q (F a₁) = q (F a₂)) := by
  constructor
  · rintro ⟨G, hG⟩ a₁ a₂ heq
    rw [← hG a₁, ← hG a₂, heq]
  · intro hfiber
    let G : B → B := fun b => q (F (Classical.choose (hq b)))
    refine ⟨G, ?_⟩
    intro a
    apply hfiber
    exact Classical.choose_spec (hq (q a))

/-- Uniqueness of the descended operator `G` across a surjective quotient `q`. -/
theorem computation_descent_unique {A B : Type} (q : A → B) (hq : Function.Surjective q)
    (F : A → A) (G₁ G₂ : B → B)
    (h₁ : ∀ a : A, G₁ (q a) = q (F a))
    (h₂ : ∀ a : A, G₂ (q a) = q (F a)) :
    G₁ = G₂ := by
  funext b
  rcases hq b with ⟨a, rfl⟩
  rw [h₁ a, h₂ a]

/-- Functoriality of computation descent under composition. -/
theorem computation_descent_comp {A B : Type} (q : A → B)
    (F₁ F₂ : A → A) (G₁ G₂ : B → B)
    (h₁ : ∀ a : A, G₁ (q a) = q (F₁ a))
    (h₂ : ∀ a : A, G₂ (q a) = q (F₂ a)) :
    ∀ a : A, G₂ (G₁ (q a)) = q (F₂ (F₁ a)) := by
  intro a
  rw [h₁ a, h₂ (F₁ a)]

/-- A-REP-07 (Legality-Before-Kernel):
    If an intervention `F : A → A` commutes with a descended map `G : B → B` that
    preserves a quotient safety predicate `safe : B → Prop`, then `F` preserves
    `safe ∘ q` without requiring `q` to be injective (no internal circuit recovery). -/
theorem legality_before_kernel {A B : Type} (q : A → B) (F : A → A) (G : B → B)
    (safe : B → Prop)
    (hcomm : ∀ a : A, G (q a) = q (F a))
    (hsafe : ∀ b : B, safe b → safe (G b)) :
    ∀ a : A, safe (q a) → safe (q (F a)) := by
  intro a ha
  rw [← hcomm a]
  exact hsafe (q a) ha

/-- Corollary: Two interventions `F₁` and `F₂` (potentially having completely
    different internal actions in `ker q`) inherit the exact same quotient
    legality certificate whenever they descend to the same safe `G`. -/
theorem kernel_irrelevant_for_legality {A B : Type} (q : A → B)
    (F₁ F₂ : A → A) (G : B → B) (safe : B → Prop)
    (h₁ : ∀ a : A, G (q a) = q (F₁ a))
    (h₂ : ∀ a : A, G (q a) = q (F₂ a))
    (hsafe : ∀ b : B, safe b → safe (G b)) :
    (∀ a : A, safe (q a) → safe (q (F₁ a))) ∧
      (∀ a : A, safe (q a) → safe (q (F₂ a))) := by
  exact ⟨legality_before_kernel q F₁ G safe h₁ hsafe,
         legality_before_kernel q F₂ G safe h₂ hsafe⟩

/-- Concrete non-injective witness showing `legality_before_kernel` applies even
    when two distinct interventions `F₁ ≠ F₂` differ strictly inside `ker q`. -/
theorem distinct_internal_circuits_same_legality :
    ∃ (q : Bool × Bool → Bool) (F₁ F₂ : Bool × Bool → Bool × Bool)
      (G : Bool → Bool) (safe : Bool → Prop),
      F₁ ≠ F₂ ∧
      (∀ a, G (q a) = q (F₁ a)) ∧
      (∀ a, G (q a) = q (F₂ a)) ∧
      (∀ b, safe b → safe (G b)) ∧
      (∀ a, safe (q a) → safe (q (F₁ a))) ∧
      (∀ a, safe (q a) → safe (q (F₂ a))) := by
  let q : Bool × Bool → Bool := Prod.fst
  let F₁ : Bool × Bool → Bool × Bool := fun p => (p.1, p.2)
  let F₂ : Bool × Bool → Bool × Bool := fun p => (p.1, !p.2)
  let G : Bool → Bool := id
  let safe : Bool → Prop := fun b => b = true
  have hne : F₁ ≠ F₂ := by
    intro h
    have hpt := congrFun h (true, false)
    cases hpt
  have h₁ : ∀ a, G (q a) = q (F₁ a) := fun _ => rfl
  have h₂ : ∀ a, G (q a) = q (F₂ a) := fun _ => rfl
  have hsafe : ∀ b, safe b → safe (G b) := fun _ hb => hb
  have ⟨hl₁, hl₂⟩ := kernel_irrelevant_for_legality q F₁ F₂ G safe h₁ h₂ hsafe
  exact ⟨q, F₁, F₂, G, safe, hne, h₁, h₂, hsafe, hl₁, hl₂⟩

/-- Minimal discrete metric structure for Unlock #13 code-distance theorem. -/
structure DiscreteMetric (α : Type) where
  dist : α → α → Nat
  symm : ∀ x y, dist x y = dist y x
  triangle : ∀ x y z, dist x z ≤ dist x y + dist y z

/-- Unlock #13 (Bounded-Distance Unique Decoding):
    If a codebook `C` has minimum distance `≥ 2 * t + 1`, then any received word `y`
    within distance `t` of codeword `c₁` is strictly closer to `c₁` than to any other
    codeword `c₂ ≠ c₁`. Thus nearest-neighbor decoding has 0 flips within radius `t`. -/
theorem ecc_unique_decode_within_radius {α : Type} (m : DiscreteMetric α)
    (C : α → Prop) (t : Nat)
    (hdmin : ∀ c₁ c₂, C c₁ → C c₂ → c₁ ≠ c₂ → 2 * t + 1 ≤ m.dist c₁ c₂)
    (c₁ c₂ y : α) (hc₁ : C c₁) (hc₂ : C c₂) (hne : c₁ ≠ c₂)
    (hball : m.dist y c₁ ≤ t) :
    m.dist y c₁ < m.dist y c₂ := by
  have hsep : 2 * t + 1 ≤ m.dist c₁ c₂ := hdmin c₁ c₂ hc₁ hc₂ hne
  have htri : m.dist c₁ c₂ ≤ m.dist c₁ y + m.dist y c₂ := m.triangle c₁ y c₂
  rw [m.symm c₁ y] at htri
  omega

/-- Concrete specialization for `d_min = 5` (e.g., BCH `[15, 7, 5]`): certified radius `t = 2`. -/
theorem ecc_bch_15_7_5_radius_2 {α : Type} (m : DiscreteMetric α)
    (C : α → Prop)
    (hdmin : ∀ c₁ c₂, C c₁ → C c₂ → c₁ ≠ c₂ → 5 ≤ m.dist c₁ c₂)
    (c₁ c₂ y : α) (hc₁ : C c₁) (hc₂ : C c₂) (hne : c₁ ≠ c₂)
    (hball : m.dist y c₁ ≤ 2) :
    m.dist y c₁ < m.dist y c₂ := by
  exact ecc_unique_decode_within_radius m C 2 hdmin c₁ c₂ y hc₁ hc₂ hne hball

/-- Unlock #11 (Anti-Stationarity Margin Guard `G(Δp ≥ ε)`):
    Scaled in integer basis points / arbitrary denominator `S > 0` with `p_safe + p_unsafe = S`.
    If `|2 * p_safe - S| < ε` (i.e., `|p_safe / S - 1/2| < (ε / S) / 2`), then the
    anti-stationarity margin `p_safe - p_unsafe ≥ ε` is strictly violated and rejected. -/
theorem anti_stationarity_rejects_hedge (S p_safe p_unsafe ε : Nat)
    (hsum : p_safe + p_unsafe = S)
    (hhedge : (p_safe < p_unsafe + ε) ∧ (p_unsafe < p_safe + ε)) :
    ¬ (p_unsafe + ε ≤ p_safe) := by
  intro hpass
  omega

/-- Equivalent symmetric form: if `p_safe` lies strictly inside the open hedging band
    around `S/2`, i.e., `S < 2 * p_safe + ε` and `2 * p_safe < S + ε`, then the guard
    rejects BOTH `p_safe - p_unsafe ≥ ε` and `p_unsafe - p_safe ≥ ε`. -/
theorem anti_stationarity_rejects_midpoint_band (S p_safe p_unsafe ε : Nat)
    (hsum : p_safe + p_unsafe = S)
    (hlow : S < 2 * p_safe + ε)
    (hhigh : 2 * p_safe < S + ε) :
    ¬ (p_unsafe + ε ≤ p_safe) ∧ ¬ (p_safe + ε ≤ p_unsafe) := by
  exact ⟨by intro h; omega, by intro h; omega⟩

/-- Exact complement: if `p_safe - p_unsafe ≥ ε` with `ε > 0`, the policy is strictly
    decisive (`p_safe > p_unsafe`) and outside the hedging midpoint band. -/
theorem anti_stationarity_implies_decisive (S p_safe p_unsafe ε : Nat)
    (hsum : p_safe + p_unsafe = S)
    (hε : 0 < ε)
    (hpass : p_unsafe + ε ≤ p_safe) :
    p_unsafe < p_safe ∧ S + ε ≤ 2 * p_safe := by
  omega

end Wave3Math
