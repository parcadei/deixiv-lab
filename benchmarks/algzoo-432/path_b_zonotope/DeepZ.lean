/- The slope may be rounded. Bound both endpoints, not just one. -/
theorem deepZ_relu (L U z s b : Rat)
    (lo : L ≤ z) (hi : z ≤ U) (hs : 0 ≤ s) (ht : s ≤ 1)
    (left : -L * s ≤ 2*b) (right : U * (1-s) ≤ 2*b) :
    let r := if z ≤ 0 then 0 else z;
    -b ≤ r - (s*z + b) ∧ r - (s*z + b) ≤ b := by
  dsimp
  split
  · have := Rat.mul_le_mul_of_nonneg_right lo hs
    have := Rat.mul_le_mul_of_nonneg_right (by assumption : z ≤ 0) hs
    grind
  · have := Rat.mul_le_mul_of_nonneg_right hi (show 0 ≤ 1-s by grind)
    have := Rat.mul_le_mul_of_nonneg_right (show 0 ≤ z by grind) (show 0 ≤ 1-s by grind)
    grind

#print axioms deepZ_relu

/- For any fixed input, pre t folds in W_ih x[t]. The fresh error
   coordinates are in [-b,b] (including the b=0 stable case). -/
theorem ten_steps {d : Nat}
    (pre : Nat → (Fin d → Rat) → Fin d → Rat)
    (h : Nat → Fin d → Rat) (Z : Nat → (Fin d → Rat) → Prop)
    (L U s b : Nat → Fin d → Rat)
    (init : Z 0 (h 0))
    (step : ∀ t, t < 10 → ∀ i, h (t+1) i =
      if pre t (h t) i ≤ 0 then 0 else pre t (h t) i)
    (bounds : ∀ t, t < 10 → ∀ v, Z t v → ∀ i,
      L t i ≤ pre t v i ∧ pre t v i ≤ U t i)
    (params : ∀ t, t < 10 → ∀ i,
      0 ≤ s t i ∧ s t i ≤ 1 ∧ -L t i * s t i ≤ 2*b t i ∧ U t i * (1-s t i) ≤ 2*b t i)
    (inject : ∀ t, t < 10 → ∀ v, Z t v → ∀ e : Fin d → Rat,
      (∀ i, -b t i ≤ e i ∧ e i ≤ b t i) →
      Z (t+1) (fun i => s t i * pre t v i + b t i + e i)) : Z 10 (h 10) := by
  suffices ∀ n, n ≤ 10 → Z n (h n) from this 10 (by decide)
  intro n
  induction n with
  | zero => exact fun _ => init
  | succ t ih =>
    intro ht
    have lt : t < 10 := ht
    have prev := ih (by omega)
    let e := fun i => h (t+1) i - (s t i * pre t (h t) i + b t i)
    have he : ∀ i, -b t i ≤ e i ∧ e i ≤ b t i := by
      intro i
      rcases params t lt i with ⟨p,q,r,u⟩
      rcases bounds t lt _ prev i with ⟨a,c⟩
      unfold e
      rw [step t lt i]
      exact deepZ_relu _ _ _ _ _ a c p q r u
    have next := inject t lt _ prev e he
    have eq : (fun i => s t i * pre t (h t) i + b t i + e i) = h (t+1) := by
      funext i
      unfold e
      grind
    rw [eq] at next
    exact next

#print axioms ten_steps
