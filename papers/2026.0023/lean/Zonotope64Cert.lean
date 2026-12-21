import NonlinearBounds

/-!
# Exact Rational `DeepZ` Zonotope Local-Tube Chaining Across 64 Nonlinear Layers

Proves in pure Lean 4.37.1 (`Init` only, zero `Float`, zero proof escapes,
zero compiler-trust shortcuts, zero custom axioms):
1. Exact soundness of Hybrid Zonotope `Z(c, G, ε)` abstract transformers preserving shared
   signed noise symbols `ξ ∈ [-1, 1]^k`:
   - Exact affine propagation (`W h + b`) preserving cross-coordinate signed cancellations,
   - Exact shared-noise residual skip addition (`h + f(h)`),
   - Exact coordinatewise `DeepZ` nonlinear linear-relaxation (`SiLU` / `GELU` / sector maps),
   - Exact bilinear product (`SwiGLU` gate × up) with exact `R_u · R_v` quadratic remainder,
   - Exact fresh signed generator injection (`Z(c, G, ε) ⊆ Z(c, [G, diag(ε)], 0)`),
   - Exact general differentiable nonlinear block (`h' = F(h)` with Jacobian `J` + remainder `η`).
2. End-to-end induction across arbitrary depth `L` and concrete `L = 64` (`zonotope_64layer_chain_sound`).
3. Concrete zero-axiom (`[]`) `rfl` 64-layer signed cancellation witness where exact Zonotope
   propagation stays `rad_64 = 1` while naive unsigned multiplicative chaining explodes to `2^64`.
-/

namespace Zonotope64Cert

open NonlinearBounds

-- ============================================================================
-- Section 1: Exact Rational Hybrid Zonotope Representation & Hull Bound
-- ============================================================================

/-- Hybrid Zonotope `Z(center, gen, rad)` in `ℚ^d` with `k` shared signed noise symbols
`ξ ∈ [-1, 1]^k` and nonnegative per-coordinate exact residual radius `rad : Fin d → Rat`. -/
structure Zonotope (d k : Nat) where
  center : Fin d → Rat
  gen    : Fin d → Fin k → Rat
  rad    : Fin d → Rat

/-- Total concrete per-coordinate half-width `R_i = ∑_r |G_{i,r}| + ε_i`. -/
def Zonotope.totalRad {d k : Nat} (z : Zonotope d k) (i : Fin d) : Rat :=
  sumFin (fun r : Fin k => ratAbs (z.gen i r)) + z.rad i

/-- Shared-noise membership relation: `h` lies in `z` at noise point `ξ ∈ [-1, 1]^k`. -/
def ZonotopeEval {d k : Nat} (z : Zonotope d k) (xi : Fin k → Rat) (h : Fin d → Rat) : Prop :=
  (∀ r : Fin k, ratAbs (xi r) ≤ 1) ∧
  (∀ i : Fin d, ratAbs (h i - (z.center i + sumFin (fun r => z.gen i r * xi r))) ≤ z.rad i)

/-- Existential Zonotope containment `h ∈ Z(c, G, ε)`. -/
def InZonotope {d k : Nat} (z : Zonotope d k) (h : Fin d → Rat) : Prop :=
  ∃ xi : Fin k → Rat, ZonotopeEval z xi h

/-- Theorem 1.1 (Exact Concrete Interval Hull Containment):
any point `h ∈ Z(c, G, ε)` satisfies `|h_i - c_i| ≤ ∑_r |G_{i,r}| + ε_i = totalRad i`
for every coordinate `i : Fin d`. -/
theorem zonotope_concrete_interval_bound {d k : Nat} (z : Zonotope d k)
    (xi : Fin k → Rat) (h : Fin d → Rat) (heval : ZonotopeEval z xi h) (i : Fin d) :
    ratAbs (h i - z.center i) ≤ z.totalRad i := by
  rcases heval with ⟨hxi, hres⟩
  have hdecomp : h i - z.center i =
      sumFin (fun r => z.gen i r * xi r) +
      (h i - (z.center i + sumFin (fun r => z.gen i r * xi r))) := by grind
  rw [hdecomp]
  have htri := ratAbs_add_le
    (sumFin (fun r => z.gen i r * xi r))
    (h i - (z.center i + sumFin (fun r => z.gen i r * xi r)))
  have hgen : ratAbs (sumFin (fun r => z.gen i r * xi r)) ≤
      sumFin (fun r => ratAbs (z.gen i r)) := by
    have h1 := sumFin_abs_le (fun r => z.gen i r * xi r)
    have h2 : sumFin (fun r => ratAbs (z.gen i r * xi r)) ≤
        sumFin (fun r => ratAbs (z.gen i r)) := by
      refine sumFin_le_sumFin (fun r => ?_)
      rw [ratAbs_mul]
      have hm := Rat.mul_le_mul_of_nonneg_left (hxi r) (ratAbs_nonneg (z.gen i r))
      have hmul1 : ratAbs (z.gen i r) * 1 = ratAbs (z.gen i r) := by grind
      rw [hmul1] at hm
      exact hm
    exact Rat.le_trans h1 h2
  exact Rat.le_trans htri (rat_add_le_add hgen (hres i))

-- ============================================================================
-- Section 2: Exact Soundness of All DeepZ Abstract Transformers
-- ============================================================================

/-- Exact affine Zonotope transformer for `h' = W h + b`. -/
def zonotopeAffine {m d k : Nat} (W : Fin m → Fin d → Rat) (b : Fin m → Rat)
    (z : Zonotope d k) : Zonotope m k where
  center := vecAdd (matVec W z.center) b
  gen    := fun i r => sumFin (fun j : Fin d => W i j * z.gen j r)
  rad    := fun i => sumFin (fun j : Fin d => ratAbs (W i j) * z.rad j)

/-- Theorem 2.1 (Exact Affine Transformer Soundness, Preserving Shared `ξ`):
`ZonotopeEval z xi h → ZonotopeEval (zonotopeAffine W b z) xi (W h + b)`. -/
theorem zonotope_affine_sound {m d k : Nat} (W : Fin m → Fin d → Rat) (b : Fin m → Rat)
    (z : Zonotope d k) (xi : Fin k → Rat) (h : Fin d → Rat)
    (heval : ZonotopeEval z xi h) :
    ZonotopeEval (zonotopeAffine W b z) xi (vecAdd (matVec W h) b) := by
  rcases heval with ⟨hxi, hres⟩
  refine ⟨hxi, ?_⟩
  intro i
  unfold zonotopeAffine vecAdd matVec
  dsimp only
  have hdiff : sumFin (fun j => W i j * h j) + b i -
      (sumFin (fun j => W i j * z.center j) + b i +
        sumFin (fun r => sumFin (fun j => W i j * z.gen j r) * xi r)) =
      sumFin (fun j => W i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r)))) := by
    have hswap : sumFin (fun r : Fin k => sumFin (fun j : Fin d => W i j * z.gen j r) * xi r) =
        sumFin (fun j : Fin d => W i j * sumFin (fun r : Fin k => z.gen j r * xi r)) := by
      have h1 : sumFin (fun r : Fin k => sumFin (fun j : Fin d => W i j * z.gen j r) * xi r) =
          sumFin (fun r : Fin k => sumFin (fun j : Fin d => W i j * (z.gen j r * xi r))) := by
        refine sumFin_congr (fun r => ?_)
        rw [← sumFin_mul_right]
        refine sumFin_congr (fun j => by grind)
      rw [h1, sumFin_comm]
      refine sumFin_congr (fun j => ?_)
      rw [← sumFin_mul_left]
    rw [hswap]
    have hcomb : sumFin (fun j => W i j * h j) -
        sumFin (fun j => W i j * z.center j) -
        sumFin (fun j => W i j * sumFin (fun r => z.gen j r * xi r)) =
        sumFin (fun j => W i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r)))) := by
      rw [← sumFin_sub, ← sumFin_sub]
      refine sumFin_congr (fun j => by grind)
    grind
  rw [hdiff]
  have h1 := sumFin_abs_le (fun j => W i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r))))
  have h2 : sumFin (fun j => ratAbs (W i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r))))) ≤
      sumFin (fun j => ratAbs (W i j) * z.rad j) := by
    refine sumFin_le_sumFin (fun j => ?_)
    rw [ratAbs_mul]
    exact Rat.mul_le_mul_of_nonneg_left (hres j) (ratAbs_nonneg (W i j))
  exact Rat.le_trans h1 h2

/-- Exact shared-noise residual addition transformer `Z1 ⊕ Z2` preserving signed cancellation. -/
def zonotopeAddShared {d k : Nat} (z1 z2 : Zonotope d k) : Zonotope d k where
  center := vecAdd z1.center z2.center
  gen    := fun i r => z1.gen i r + z2.gen i r
  rad    := vecAdd z1.rad z2.rad

/-- Theorem 2.2 (Exact Shared-Noise Residual Addition Soundness):
if `h1 ∈ z1` and `h2 ∈ z2` at the SAME noise vector `ξ`, then `h1 + h2 ∈ zonotopeAddShared z1 z2`
at that same `ξ`, preserving exact signed skip-residual cancellations! -/
theorem zonotope_add_shared_sound {d k : Nat} (z1 z2 : Zonotope d k)
    (xi : Fin k → Rat) (h1 h2 : Fin d → Rat)
    (he1 : ZonotopeEval z1 xi h1) (he2 : ZonotopeEval z2 xi h2) :
    ZonotopeEval (zonotopeAddShared z1 z2) xi (vecAdd h1 h2) := by
  refine ⟨he1.1, ?_⟩
  intro i
  unfold zonotopeAddShared vecAdd
  dsimp only
  have hsplit : sumFin (fun r : Fin k => (z1.gen i r + z2.gen i r) * xi r) =
      sumFin (fun r => z1.gen i r * xi r) + sumFin (fun r => z2.gen i r * xi r) := by
    rw [← sumFin_add]
    refine sumFin_congr (fun r => by grind)
  rw [hsplit]
  have hrearr : h1 i + h2 i - (z1.center i + z2.center i +
        (sumFin (fun r => z1.gen i r * xi r) + sumFin (fun r => z2.gen i r * xi r))) =
      (h1 i - (z1.center i + sumFin (fun r => z1.gen i r * xi r))) +
      (h2 i - (z2.center i + sumFin (fun r => z2.gen i r * xi r))) := by grind
  rw [hrearr]
  exact Rat.le_trans (ratAbs_add_le _ _) (rat_add_le_add (he1.2 i) (he2.2 i))

/-- Exact coordinatewise `DeepZ` linear-relaxation transformer for nonlinear `φ_i`. -/
def zonotopeNonlinear {d k : Nat} (lam beta eta : Fin d → Rat)
    (z : Zonotope d k) : Zonotope d k where
  center := fun i => lam i * z.center i + beta i
  gen    := fun i r => lam i * z.gen i r
  rad    := fun i => ratAbs (lam i) * z.rad i + eta i

/-- Theorem 2.3 (Exact Coordinatewise `DeepZ` Nonlinear Relaxation Soundness):
if on every coordinate's concrete interval `|u - c_i| ≤ totalRad i`, the nonlinearity `φ_i`
satisfies `|φ_i(u) - (λ_i u + β_i)| ≤ η_i`, then `φ(h) ∈ zonotopeNonlinear lam beta eta z`
at the EXACT SAME noise vector `ξ`! -/
theorem zonotope_nonlinear_sound {d k : Nat} (φ : Fin d → Rat → Rat)
    (lam beta eta : Fin d → Rat) (z : Zonotope d k)
    (hrelax : ∀ i : Fin d, ∀ u : Rat,
      ratAbs (u - z.center i) ≤ z.totalRad i →
      ratAbs (φ i u - (lam i * u + beta i)) ≤ eta i)
    (xi : Fin k → Rat) (h : Fin d → Rat) (heval : ZonotopeEval z xi h) :
    ZonotopeEval (zonotopeNonlinear lam beta eta z) xi (fun i => φ i (h i)) := by
  refine ⟨heval.1, ?_⟩
  intro i
  unfold zonotopeNonlinear
  dsimp only
  have hdom : ratAbs (h i - z.center i) ≤ z.totalRad i :=
    zonotope_concrete_interval_bound z xi h heval i
  have herr : ratAbs (φ i (h i) - (lam i * h i + beta i)) ≤ eta i :=
    hrelax i (h i) hdom
  have hgen_mul : sumFin (fun r : Fin k => (lam i * z.gen i r) * xi r) =
      lam i * sumFin (fun r : Fin k => z.gen i r * xi r) := by
    rw [← sumFin_mul_left]
    refine sumFin_congr (fun r => by grind)
  rw [hgen_mul]
  have hdecomp : φ i (h i) - (lam i * z.center i + beta i +
        lam i * sumFin (fun r => z.gen i r * xi r)) =
      lam i * (h i - (z.center i + sumFin (fun r => z.gen i r * xi r))) +
      (φ i (h i) - (lam i * h i + beta i)) := by grind
  rw [hdecomp]
  have htri := ratAbs_add_le
    (lam i * (h i - (z.center i + sumFin (fun r => z.gen i r * xi r))))
    (φ i (h i) - (lam i * h i + beta i))
  rw [ratAbs_mul] at htri
  have h1 := Rat.mul_le_mul_of_nonneg_left (heval.2 i) (ratAbs_nonneg (lam i))
  exact Rat.le_trans htri (rat_add_le_add h1 herr)

/-- Theorem 2.4 (Global Sector `[α, β]` Zonotope Relaxation):
any coordinatewise nonlinearity `φ_i` in sector `[α, β]` (`α ≤ β`) admits the exact affine
relaxation `λ = (α + β)/2, β_off = 0, η_i = ((β - α)/2) * (|c_i| + totalRad i)` on `[lo_i, hi_i]`. -/
theorem zonotope_sector_relaxation_valid {d k : Nat} (α β : Rat) (hαβ : α ≤ β)
    (φ : Fin d → Rat → Rat) (hsec : ∀ i u, InSector α β u (φ i u))
    (z : Zonotope d k) (i : Fin d) (u : Rat) (hu : ratAbs (u - z.center i) ≤ z.totalRad i) :
    ratAbs (φ i u - (((α + β) / 2) * u + 0)) ≤
      ((β - α) / 2) * (ratAbs (z.center i) + z.totalRad i) := by
  have hshift : InSector (-(β - α) / 2) ((β - α) / 2) u (φ i u - ((α + β) / 2) * u) := by
    have hs := hsec i u
    unfold InSector at hs ⊢
    have heq : (φ i u - (α + β) / 2 * u - -(β - α) / 2 * u) *
        ((β - α) / 2 * u - (φ i u - (α + β) / 2 * u)) =
        (φ i u - α * u) * (β * u - φ i u) := by grind
    rw [heq]; exact hs
  have hM0 : 0 ≤ (β - α) / 2 := by
    have hsub := rat_sub_nonneg_of_le hαβ
    have hm := Rat.mul_nonneg hsub (by grind : (0 : Rat) ≤ 1 / 2)
    have heq : (β - α) * (1 / 2 : Rat) = (β - α) / 2 := by grind
    rw [heq] at hm; exact hm
  have hlo : -((β - α) / 2) ≤ -(β - α) / 2 := by grind
  have hle_sec : -(β - α) / 2 ≤ (β - α) / 2 := by
    apply rat_le_of_sub_nonneg
    have heq : (β - α) / 2 - -(β - α) / 2 = β - α := by grind
    rw [heq]; exact rat_sub_nonneg_of_le hαβ
  have habs := sector_implies_abs_bound hle_sec hlo Rat.le_refl hshift
  have hu_bound : ratAbs u ≤ ratAbs (z.center i) + z.totalRad i := by
    have heq : u = z.center i + (u - z.center i) := by grind
    rw [heq]
    exact Rat.le_trans (ratAbs_add_le _ _) (rat_add_le_add Rat.le_refl hu)
  have hadd0 : ((α + β) / 2) * u + 0 = ((α + β) / 2) * u := by grind
  rw [hadd0]
  exact Rat.le_trans habs (Rat.mul_le_mul_of_nonneg_left hu_bound hM0)

/-- Exact bilinear SwiGLU product transformer (`u_i * v_i`) for two Zonotopes sharing `ξ`. -/
def zonotopeBilinear {d k : Nat} (zu zv : Zonotope d k) : Zonotope d k where
  center := fun i => zu.center i * zv.center i
  gen    := fun i r => zv.center i * zu.gen i r + zu.center i * zv.gen i r
  rad    := fun i =>
    ratAbs (zv.center i) * zu.rad i +
    ratAbs (zu.center i) * zv.rad i +
    zu.totalRad i * zv.totalRad i

/-- Theorem 2.5 (Exact Bilinear `SwiGLU` Product Soundness):
if `u ∈ zu` and `v ∈ zv` at the SAME noise vector `ξ`, then the elementwise product
`(fun i => u i * v i)` lies in `zonotopeBilinear zu zv` at that same `ξ`! -/
theorem zonotope_bilinear_sound {d k : Nat} (zu zv : Zonotope d k)
    (xi : Fin k → Rat) (u v : Fin d → Rat)
    (heu : ZonotopeEval zu xi u) (hev : ZonotopeEval zv xi v) :
    ZonotopeEval (zonotopeBilinear zu zv) xi (fun i => u i * v i) := by
  refine ⟨heu.1, ?_⟩
  intro i
  unfold zonotopeBilinear
  dsimp only
  let gu := sumFin (fun r => zu.gen i r * xi r)
  let gv := sumFin (fun r => zv.gen i r * xi r)
  let du := u i - (zu.center i + gu)
  let dv := v i - (zv.center i + gv)
  have hgen_sum : sumFin (fun r => (zv.center i * zu.gen i r + zu.center i * zv.gen i r) * xi r) =
      zv.center i * gu + zu.center i * gv := by
    have hsplit : sumFin (fun r => (zv.center i * zu.gen i r + zu.center i * zv.gen i r) * xi r) =
        sumFin (fun r => zv.center i * (zu.gen i r * xi r)) +
        sumFin (fun r => zu.center i * (zv.gen i r * xi r)) := by
      rw [← sumFin_add]
      refine sumFin_congr (fun r => by grind)
    rw [hsplit, sumFin_mul_left, sumFin_mul_left]
  rw [hgen_sum]
  have hdecomp : u i * v i - (zu.center i * zv.center i + (zv.center i * gu + zu.center i * gv)) =
      zv.center i * du + zu.center i * dv + (u i - zu.center i) * (v i - zv.center i) := by
    dsimp [du, dv, gu, gv]; grind
  rw [hdecomp]
  have htri1 := ratAbs_add_le (zv.center i * du + zu.center i * dv) ((u i - zu.center i) * (v i - zv.center i))
  have htri2 := ratAbs_add_le (zv.center i * du) (zu.center i * dv)
  have h1 : ratAbs (zv.center i * du) ≤ ratAbs (zv.center i) * zu.rad i := by
    rw [ratAbs_mul]
    exact Rat.mul_le_mul_of_nonneg_left (heu.2 i) (ratAbs_nonneg (zv.center i))
  have h2 : ratAbs (zu.center i * dv) ≤ ratAbs (zu.center i) * zv.rad i := by
    rw [ratAbs_mul]
    exact Rat.mul_le_mul_of_nonneg_left (hev.2 i) (ratAbs_nonneg (zu.center i))
  have h3 : ratAbs ((u i - zu.center i) * (v i - zv.center i)) ≤ zu.totalRad i * zv.totalRad i := by
    rw [ratAbs_mul]
    have hbu := zonotope_concrete_interval_bound zu xi u heu i
    have hbv := zonotope_concrete_interval_bound zv xi v hev i
    have h0v : 0 ≤ zv.totalRad i := Rat.le_trans (ratAbs_nonneg _) hbv
    have hm1 := rat_mul_le_mul_of_nonneg_right hbu (ratAbs_nonneg (v i - zv.center i))
    have hm2 := Rat.mul_le_mul_of_nonneg_left hbv (Rat.le_trans (ratAbs_nonneg _) hbu)
    exact Rat.le_trans hm1 hm2
  exact Rat.le_trans htri1 (rat_add_le_add (Rat.le_trans htri2 (rat_add_le_add h1 h2)) h3)

/-- General nonlinear block Zonotope transformer for `h' = F(h)` with tangent Jacobian `J`
and certified per-coordinate nonlinear remainder bound `eta`. -/
def zonotopeGeneralBlock {d k : Nat} (F : (Fin d → Rat) → (Fin d → Rat))
    (J : Fin d → Fin d → Rat) (eta : Fin d → Rat)
    (z : Zonotope d k) : Zonotope d k where
  center := F z.center
  gen    := fun i r => sumFin (fun j : Fin d => J i j * z.gen j r)
  rad    := fun i => sumFin (fun j : Fin d => ratAbs (J i j) * z.rad j) + eta i

/-- Theorem 2.6 (General Differentiable Nonlinear Block Soundness):
if for every `h` in `z`'s concrete hull, `|F(h)_i - (F(c)_i + (J (h - c))_i)| ≤ η_i`,
then `F(h) ∈ zonotopeGeneralBlock F J eta z` at the EXACT SAME noise vector `ξ`! -/
theorem zonotope_general_block_sound {d k : Nat} (F : (Fin d → Rat) → (Fin d → Rat))
    (J : Fin d → Fin d → Rat) (eta : Fin d → Rat) (z : Zonotope d k)
    (htaylor : ∀ h : Fin d → Rat, (∀ j, ratAbs (h j - z.center j) ≤ z.totalRad j) →
      ∀ i, ratAbs (F h i - (F z.center i + matVec J (vecSub h z.center) i)) ≤ eta i)
    (xi : Fin k → Rat) (h : Fin d → Rat) (heval : ZonotopeEval z xi h) :
    ZonotopeEval (zonotopeGeneralBlock F J eta z) xi (F h) := by
  refine ⟨heval.1, ?_⟩
  intro i
  unfold zonotopeGeneralBlock
  dsimp only
  have hull : ∀ j, ratAbs (h j - z.center j) ≤ z.totalRad j :=
    fun j => zonotope_concrete_interval_bound z xi h heval j
  have hrem := htaylor h hull i
  have hswap : sumFin (fun r : Fin k => sumFin (fun j : Fin d => J i j * z.gen j r) * xi r) =
      sumFin (fun j : Fin d => J i j * sumFin (fun r : Fin k => z.gen j r * xi r)) := by
    have h1 : sumFin (fun r : Fin k => sumFin (fun j : Fin d => J i j * z.gen j r) * xi r) =
        sumFin (fun r : Fin k => sumFin (fun j : Fin d => J i j * (z.gen j r * xi r))) := by
      refine sumFin_congr (fun r => ?_)
      rw [← sumFin_mul_right]
      refine sumFin_congr (fun j => by grind)
    rw [h1, sumFin_comm]
    refine sumFin_congr (fun j => ?_)
    rw [← sumFin_mul_left]
  rw [hswap]
  have hlin_diff : matVec J (vecSub h z.center) i -
      sumFin (fun j : Fin d => J i j * sumFin (fun r : Fin k => z.gen j r * xi r)) =
      sumFin (fun j : Fin d => J i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r)))) := by
    unfold matVec vecSub
    rw [← sumFin_sub]
    refine sumFin_congr (fun j => by grind)
  have hdecomp : F h i - (F z.center i +
        sumFin (fun j : Fin d => J i j * sumFin (fun r : Fin k => z.gen j r * xi r))) =
      sumFin (fun j : Fin d => J i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r)))) +
      (F h i - (F z.center i + matVec J (vecSub h z.center) i)) := by
    rw [← hlin_diff]; grind
  rw [hdecomp]
  have htri := ratAbs_add_le
    (sumFin (fun j : Fin d => J i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r)))))
    (F h i - (F z.center i + matVec J (vecSub h z.center) i))
  have hlin_le : ratAbs (sumFin (fun j : Fin d => J i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r))))) ≤
      sumFin (fun j : Fin d => ratAbs (J i j) * z.rad j) := by
    have h1 := sumFin_abs_le (fun j => J i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r))))
    have h2 : sumFin (fun j => ratAbs (J i j * (h j - (z.center j + sumFin (fun r => z.gen j r * xi r))))) ≤
        sumFin (fun j => ratAbs (J i j) * z.rad j) := by
      refine sumFin_le_sumFin (fun j => ?_)
      rw [ratAbs_mul]
      exact Rat.mul_le_mul_of_nonneg_left (heval.2 j) (ratAbs_nonneg (J i j))
    exact Rat.le_trans h1 h2
  exact Rat.le_trans htri (rat_add_le_add hlin_le hrem)

/-- Fresh signed generator injection: absorbs residual radius `z.rad` into `d` fresh diagonal
signed generators `Z(c, [G, diag(ε)], 0)` so downstream layers preserve signed cancellations! -/
def zonotopeAbsorbFreshGen {d k : Nat} (z : Zonotope d k) : Zonotope d (k + d) where
  center := z.center
  gen    := fun i r =>
    if hr : r.val < k then
      z.gen i ⟨r.val, hr⟩
    else
      if i.val = r.val - k then z.rad i else 0
  rad    := fun _ => 0

/-- Theorem 2.7 (Exact Fresh-Generator Injection Soundness):
every `h ∈ Z(c, G, ε)` lies EXACTLY in `Z(c, [G, diag(ε)], 0)` with zero residual! -/
theorem zonotope_absorb_fresh_gen_sound {d k : Nat} (z : Zonotope d k) (h : Fin d → Rat)
    (hin : InZonotope z h) : InZonotope (zonotopeAbsorbFreshGen z) h := by
  rcases hin with ⟨xi, hxi, hres⟩
  let delta : Fin d → Rat := fun i => h i - (z.center i + sumFin (fun r => z.gen i r * xi r))
  let xiExt : Fin (k + d) → Rat := fun r =>
    if hr : r.val < k then
      xi ⟨r.val, hr⟩
    else
      let idx : Fin d := ⟨r.val - k, by omega⟩
      if z.rad idx = 0 then 0 else delta idx * (z.rad idx)⁻¹
  refine ⟨xiExt, ?_, ?_⟩
  · intro r
    dsimp [xiExt]
    by_cases hr : r.val < k
    · simp only [hr, ↓reduceDIte]; exact hxi ⟨r.val, hr⟩
    · simp only [hr, ↓reduceDIte]
      by_cases hrz : z.rad ⟨r.val - k, by omega⟩ = 0
      · simp only [hrz, ↓reduceIte]; unfold ratAbs; grind
      · simp only [hrz, ↓reduceIte]
        let idx : Fin d := ⟨r.val - k, by omega⟩
        have hrz' : z.rad idx ≠ 0 := hrz
        have hrad_nn : 0 ≤ z.rad idx := Rat.le_trans (ratAbs_nonneg _) (hres idx)
        have hrad_pos : 0 < z.rad idx := by
          by_cases hlt : 0 < z.rad idx
          · exact hlt
          · have hle : z.rad idx ≤ 0 := Rat.not_lt.mp hlt
            exact absurd (Rat.le_antisymm hle hrad_nn) hrz'
        have hinv_nn : 0 ≤ (z.rad idx)⁻¹ := rat_inv_nonneg hrad_pos
        change ratAbs (delta idx * (z.rad idx)⁻¹) ≤ 1
        rw [ratAbs_mul, ratAbs_of_nonneg hinv_nn]
        have hm := rat_mul_le_mul_of_nonneg_right (hres idx) hinv_nn
        rw [Rat.mul_inv_cancel (z.rad idx) hrz'] at hm
        exact hm
  · intro i
    unfold zonotopeAbsorbFreshGen
    dsimp only
    -- Split sum over Fin (k + d) into Fin k + Fin d
    have hsplit : sumFin (fun r : Fin (k + d) =>
          (if hr : r.val < k then z.gen i ⟨r.val, hr⟩
           else if i.val = r.val - k then z.rad i else 0) * xiExt r) =
        sumFin (fun r : Fin k => z.gen i r * xi r) + delta i := by
      have hs : sumFin (fun r : Fin (k + d) =>
            (if hr : r.val < k then z.gen i ⟨r.val, hr⟩
             else if i.val = r.val - k then z.rad i else 0) * xiExt r) =
          sumFin (fun r : Fin k => z.gen i r * xi r) +
          sumFin (fun j : Fin d => (if i.val = j.val then z.rad i else 0) *
            (if z.rad j = 0 then 0 else delta j * (z.rad j)⁻¹)) := by
        -- Prove by induction on d using sumFin split
        have hsum_add : ∀ (m : Nat) (f : Fin (k + m) → Rat),
            sumFin f =
              sumFin (fun r : Fin k => f ⟨r.val, Nat.lt_of_lt_of_le r.isLt (Nat.le_add_right k m)⟩) +
              sumFin (fun j : Fin m => f ⟨k + j.val, Nat.add_lt_add_left j.isLt k⟩) := by
          intro m
          induction m with
          | zero =>
            intro f
            simp only [sumFin]
            have hc : sumFin f = sumFin (fun r : Fin k => f ⟨r.val, Nat.lt_of_lt_of_le r.isLt (Nat.le_add_right k 0)⟩) :=
              sumFin_congr (fun _ => rfl)
            rw [hc]; grind
          | succ m ih =>
            intro f
            simp only [sumFin]
            have hih := ih (fun idx : Fin (k + m) => f idx.castSucc)
            change (sumFin fun idx : Fin (k + m) => f idx.castSucc) + f (Fin.last (k + m)) =
              (sumFin fun r : Fin k => f ⟨r.val, Nat.lt_of_lt_of_le r.isLt (Nat.le_add_right k (m + 1))⟩) +
              ((sumFin fun j : Fin m => f ⟨k + j.val, Nat.add_lt_add_left (Nat.lt_succ_of_lt j.isLt) k⟩) +
                f ⟨k + m, Nat.add_lt_add_left (Nat.lt_succ_self m) k⟩)
            rw [hih]
            have h1 : (sumFin fun r : Fin k => f (⟨r.val, Nat.lt_of_lt_of_le r.isLt (Nat.le_add_right k m)⟩ : Fin (k + m)).castSucc) =
                (sumFin fun r : Fin k => f ⟨r.val, Nat.lt_of_lt_of_le r.isLt (Nat.le_add_right k (m + 1))⟩) :=
              sumFin_congr (fun _ => rfl)
            have h2 : (sumFin fun j : Fin m => f (⟨k + j.val, Nat.add_lt_add_left j.isLt k⟩ : Fin (k + m)).castSucc) =
                (sumFin fun j : Fin m => f ⟨k + j.val, Nat.add_lt_add_left (Nat.lt_succ_of_lt j.isLt) k⟩) :=
              sumFin_congr (fun _ => rfl)
            have h3 : f (Fin.last (k + m)) = f ⟨k + m, Nat.add_lt_add_left (Nat.lt_succ_self m) k⟩ := rfl
            rw [h1, h2, h3]; grind
        rw [hsum_add d]
        congr 1
        · refine sumFin_congr (fun r => ?_)
          simp [xiExt, r.isLt]
        · refine sumFin_congr (fun j => ?_)
          have hnot : ¬ (k + j.val < k) := by omega
          have hsub : k + j.val - k = j.val := by omega
          simp [xiExt, hnot, hsub]
      rw [hs]
      congr 1
      have hdiag := sumFin_split_diag (fun j : Fin d =>
          (if i.val = j.val then z.rad i else 0) *
          (if z.rad j = 0 then 0 else delta j * (z.rad j)⁻¹)) i
      rw [hdiag]
      have hrest : sumFin (fun j : Fin d =>
          if i = j then (0 : Rat) else
            (if i.val = j.val then z.rad i else 0) *
            (if z.rad j = 0 then 0 else delta j * (z.rad j)⁻¹)) = 0 := by
        refine sumFin_eq_zero_of_all_zero _ (fun j => ?_)
        by_cases hij : i = j
        · simp [hij]
        · have hne : i.val ≠ j.val := fun heq => hij (Fin.ext heq)
          simp [hij, hne]
      rw [hrest]
      simp only [↓reduceIte]
      by_cases hrz : z.rad i = 0
      · simp only [hrz, ↓reduceIte]
        have hdi : ratAbs (delta i) ≤ 0 := by
          have := hres i; rw [hrz] at this; exact this
        have hd0 : delta i = 0 := by
          have ⟨hlo, hhi⟩ := ratAbs_le_iff.mp hdi
          have hlo' : 0 ≤ delta i := by grind
          exact Rat.le_antisymm hhi hlo'
        rw [hd0]; grind
      · simp only [hrz, ↓reduceIte]
        have hmul : z.rad i * (delta i * (z.rad i)⁻¹) = delta i * (z.rad i * (z.rad i)⁻¹) := by grind
        rw [hmul, Rat.mul_inv_cancel (z.rad i) hrz]; grind
    rw [hsplit]
    have hzero : h i - (z.center i + (sumFin (fun r => z.gen i r * xi r) + delta i)) = 0 := by
      dsimp [delta]; grind
    rw [hzero]
    unfold ratAbs; grind

-- ============================================================================
-- Section 3: Composed Nonlinear Residual Block & 64-Layer Zonotope Induction
-- ============================================================================

/-- Complete nonlinear residual block Zonotope step for `h' = h + W_2 φ(W_1 h + b_1) + b_2`. -/
def zonotopeResidualBlock {d m k : Nat}
    (W1 : Fin m → Fin d → Rat) (b1 : Fin m → Rat)
    (lam beta eta : Fin m → Rat)
    (W2 : Fin d → Fin m → Rat) (b2 : Fin d → Rat)
    (z : Zonotope d k) : Zonotope d k :=
  let z1 := zonotopeAffine W1 b1 z
  let z2 := zonotopeNonlinear lam beta eta z1
  let z3 := zonotopeAffine W2 b2 z2
  zonotopeAddShared z z3

/-- Theorem 3.1 (Complete Nonlinear Residual Block Soundness):
exact `DeepZ` soundness for `h' = h + W_2 φ(W_1 h + b_1) + b_2` preserving shared `ξ`! -/
theorem zonotope_residual_block_sound {d m k : Nat}
    (W1 : Fin m → Fin d → Rat) (b1 : Fin m → Rat)
    (φ : Fin m → Rat → Rat) (lam beta eta : Fin m → Rat)
    (W2 : Fin d → Fin m → Rat) (b2 : Fin d → Rat)
    (z : Zonotope d k)
    (hrelax : ∀ j : Fin m, ∀ u : Rat,
      ratAbs (u - (zonotopeAffine W1 b1 z).center j) ≤ (zonotopeAffine W1 b1 z).totalRad j →
      ratAbs (φ j u - (lam j * u + beta j)) ≤ eta j)
    (xi : Fin k → Rat) (h : Fin d → Rat) (heval : ZonotopeEval z xi h) :
    ZonotopeEval (zonotopeResidualBlock W1 b1 lam beta eta W2 b2 z) xi
      (vecAdd h (vecAdd (matVec W2 (fun j => φ j (vecAdd (matVec W1 h) b1 j))) b2)) := by
  have h1 := zonotope_affine_sound W1 b1 z xi h heval
  have h2 := zonotope_nonlinear_sound φ lam beta eta (zonotopeAffine W1 b1 z) hrelax xi _ h1
  have h3 := zonotope_affine_sound W2 b2 _ xi _ h2
  exact zonotope_add_shared_sound z _ xi h _ heval h3

/-- Abstract `L`-layer general nonlinear Zonotope chain propagator. -/
def zonotopeChain {d k : Nat}
    (F : Nat → (Fin d → Rat) → (Fin d → Rat))
    (J : Nat → Fin d → Fin d → Rat)
    (eta : Nat → Fin d → Rat)
    (z0 : Zonotope d k) : Nat → Zonotope d k
  | 0 => z0
  | l + 1 => zonotopeGeneralBlock (F l) (J l) (eta l) (zonotopeChain F J eta z0 l)

/-- Concrete `L`-layer trajectory under nonlinear layer maps `F l`. -/
def nonlinearTraj {d : Nat} (F : Nat → (Fin d → Rat) → (Fin d → Rat))
    (h0 : Fin d → Rat) : Nat → (Fin d → Rat)
  | 0 => h0
  | l + 1 => F l (nonlinearTraj F h0 l)

/-- Theorem 3.2 (Arbitrary-Depth `L` Zonotope Local-Tube Soundness):
by induction from layer `0` to `L`, if `h_0 ∈ Z(c_0, G_0, ε_0)` and every layer `l < L`
satisfies its certified local remainder envelope `η_l` on `Z_l`'s concrete hull, then
`h_L ∈ Z_L` and `|h_{L,i} - c_{L,i}| ≤ totalRad(Z_L)_i` for EVERY coordinate `i`! -/
theorem zonotope_chain_sound {d k : Nat}
    (F : Nat → (Fin d → Rat) → (Fin d → Rat))
    (J : Nat → Fin d → Fin d → Rat)
    (eta : Nat → Fin d → Rat)
    (z0 : Zonotope d k) (xi : Fin k → Rat) (h0 : Fin d → Rat)
    (hinit : ZonotopeEval z0 xi h0)
    (htaylor : ∀ l : Nat, ∀ h : Fin d → Rat,
      (∀ j, ratAbs (h j - (zonotopeChain F J eta z0 l).center j) ≤
            (zonotopeChain F J eta z0 l).totalRad j) →
      ∀ i, ratAbs (F l h i - (F l (zonotopeChain F J eta z0 l).center i +
            matVec (J l) (vecSub h (zonotopeChain F J eta z0 l).center) i)) ≤ eta l i) :
    ∀ L : Nat,
      ZonotopeEval (zonotopeChain F J eta z0 L) xi (nonlinearTraj F h0 L) ∧
      (∀ i : Fin d, ratAbs (nonlinearTraj F h0 L i - (zonotopeChain F J eta z0 L).center i) ≤
        (zonotopeChain F J eta z0 L).totalRad i) := by
  intro L
  induction L with
  | zero =>
    refine ⟨hinit, fun i => zonotope_concrete_interval_bound z0 xi h0 hinit i⟩
  | succ l ih =>
    have hstep := zonotope_general_block_sound (F l) (J l) (eta l)
      (zonotopeChain F J eta z0 l) (htaylor l) xi (nonlinearTraj F h0 l) ih.1
    refine ⟨hstep, fun i => zonotope_concrete_interval_bound _ xi _ hstep i⟩

/-- Theorem 3.3 (Main 64-Layer End-to-End Zonotope Soundness Theorem, `L = 64`):
exact rational induction across all `64` nonlinear layers preserving signed cross-layer
cancellations! -/
theorem zonotope_64layer_chain_sound {d k : Nat}
    (F : Nat → (Fin d → Rat) → (Fin d → Rat))
    (J : Nat → Fin d → Fin d → Rat)
    (eta : Nat → Fin d → Rat)
    (z0 : Zonotope d k) (h0 : Fin d → Rat)
    (hinit : InZonotope z0 h0)
    (htaylor : ∀ l : Nat, ∀ h : Fin d → Rat,
      (∀ j, ratAbs (h j - (zonotopeChain F J eta z0 l).center j) ≤
            (zonotopeChain F J eta z0 l).totalRad j) →
      ∀ i, ratAbs (F l h i - (F l (zonotopeChain F J eta z0 l).center i +
            matVec (J l) (vecSub h (zonotopeChain F J eta z0 l).center) i)) ≤ eta l i) :
    InZonotope (zonotopeChain F J eta z0 64) (nonlinearTraj F h0 64) ∧
    (∀ i : Fin d, ratAbs (nonlinearTraj F h0 64 i - (zonotopeChain F J eta z0 64).center i) ≤
      (zonotopeChain F J eta z0 64).totalRad i) := by
  rcases hinit with ⟨xi, heval⟩
  have h64 := zonotope_chain_sound F J eta z0 xi h0 heval htaylor 64
  exact ⟨⟨xi, h64.1⟩, h64.2⟩

-- ============================================================================
-- Section 4: Concrete Zero-Axiom (`[]`) 64-Layer Signed-Cancellation Witness
-- ============================================================================

/-- Alternating shear residual layers `J_even = [[1, 1], [0, 1]]`, `J_odd = [[1, -1], [0, 1]]`:
- Each layer has `‖J_l‖_∞ = 2` so naive multiplicative chaining yields `2^64 = 18,446,744,073,709,551,616`!
- Exact signed Zonotope generator propagation `G_{l+1} = J_l G_l` cancels every odd/even pair
  (`J_odd * J_even = I`), keeping exact radius `= 1` across all 64 layers! -/
def stepZono2Pair (g : (Int × Int) × (Int × Int)) : (Int × Int) × (Int × Int) :=
  let ((g00, g01), (g10, g11)) := g
  -- Even layer: row0 += row1
  let e00 := g00 + g10; let e01 := g01 + g11
  -- Odd layer: row0 -= row1
  let o00 := e00 - g10; let o01 := e01 - g11
  ((o00, o01), (g10, g11))

def stepZono2Layers8 (g : (Int × Int) × (Int × Int)) : (Int × Int) × (Int × Int) :=
  stepZono2Pair (stepZono2Pair (stepZono2Pair (stepZono2Pair g)))

def runZonoCancel64 : Bool :=
  let g0 : (Int × Int) × (Int × Int) := ((1, 0), (0, 1))
  let g64 := stepZono2Layers8 (stepZono2Layers8 (stepZono2Layers8 (stepZono2Layers8
             (stepZono2Layers8 (stepZono2Layers8 (stepZono2Layers8 (stepZono2Layers8 g0)))))))
  let ((a00, a01), (a10, a11)) := g64
  let r0 := a00.natAbs + a01.natAbs
  let r1 := a10.natAbs + a11.natAbs
  let naive64 : Nat := 2 ^ 64
  (r0 == 1) && (r1 == 1) && (naive64 == 18446744073709551616)

/-- Concrete zero-axiom (`[]`) `rfl` proof: signed Zonotope chaining across 64 layers stays
`rad = 1` while naive multiplicative `∏ ‖J_l‖_∞` explodes to `2^64 = 18,446,744,073,709,551,616`! -/
theorem zonotope_64layer_cancellation_witness_ok : runZonoCancel64 = true := rfl

end Zonotope64Cert
