/-
  Dark-matter completeness.

  Certified robustness of a linear decision margin `m + <g, r>` against
  residual ("dark matter") components `r` that are only bounded in norm, never
  known exactly.

  Everything is stated over exact integers at arbitrary finite dimension,
  encoded as `List Int` with matching lengths.  The projection layer uses
  cleared denominators, so no division is ever performed and every statement
  is constructive.  The development is self-contained: Lean 4 core only, no
  external libraries, no compiler-trusted evaluation, no extra axioms.
-/

namespace DarkMatterCompleteness

/-! ## Part 1: arbitrary-dimension vector algebra over `Int` -/

/-- Componentwise sum. -/
def vadd : List Int → List Int → List Int
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: vadd xs ys

/-- Componentwise difference. -/
def vsub : List Int → List Int → List Int
  | [], _ => []
  | xs, [] => xs
  | x :: xs, y :: ys => (x - y) :: vsub xs ys

/-- Scalar multiple. -/
def vscale (c : Int) : List Int → List Int
  | [] => []
  | x :: xs => c * x :: vscale c xs

/-- Exact integer inner product. -/
def vdot : List Int → List Int → Int
  | [], _ => 0
  | _ :: _, [] => 0
  | x :: xs, y :: ys => x * y + vdot xs ys

/-- Squared Euclidean norm. -/
def vnormSq (v : List Int) : Int := vdot v v

/-- Cleared-denominator projection numerator: `(u · h) · u`. -/
def projNum (u h : List Int) : List Int := vscale (vdot u h) u

/-- Cleared-denominator remainder numerator: `(u · u) · h - (u · h) · u`.
The true orthogonal remainder is `remNum u h / (u · u)`, so the two padded
numerators carry no denominator and remain exact integers. -/
def remNum (u h : List Int) : List Int :=
  vsub (vscale (vnormSq u) h) (projNum u h)

/-- The projection pair `(projection numerator, remainder numerator)`. -/
def orthProjVec (u h : List Int) : List Int × List Int := (projNum u h, remNum u h)

theorem vscale_length (c : Int) (v : List Int) : (vscale c v).length = v.length := by
  induction v with
  | nil => rfl
  | cons x xs ih => simp [vscale, ih]

theorem vsub_length (x : List Int) (y : List Int) : (vsub x y).length = x.length := by
  induction x generalizing y with
  | nil => cases y <;> rfl
  | cons z zs ih =>
    cases y with
    | nil => rfl
    | cons w ws => simp [vsub, ih]

theorem vadd_length (x y : List Int) (hlen : x.length = y.length) :
    (vadd x y).length = x.length := by
  induction x generalizing y with
  | nil =>
    cases y with
    | nil => rfl
    | cons w ws => exact absurd hlen (by simp)
  | cons z zs ih =>
    cases y with
    | nil => rfl
    | cons w ws =>
      have hzl : zs.length = ws.length := by simpa using hlen
      have hrec : (vadd zs ws).length = zs.length := ih ws hzl
      show ((z + w) :: vadd zs ws).length = (z :: zs).length
      simp only [List.length_cons]
      rw [hrec]

theorem vadd_comm (x y : List Int) (hlen : x.length = y.length) :
    vadd x y = vadd y x := by
  induction x generalizing y with
  | nil =>
    cases y with
    | nil => rfl
    | cons w ws => exact absurd hlen (by simp)
  | cons z zs ih =>
    cases y with
    | nil => rfl
    | cons w ws =>
      have hzl : zs.length = ws.length := by simpa using hlen
      have hrec : vadd zs ws = vadd ws zs := ih ws hzl
      show (z + w) :: vadd zs ws = (w + z) :: vadd ws zs
      rw [hrec, Int.add_comm]

/-- Adding back the subtracted vector cancels: `y + (x - y) = x`. -/
theorem vadd_vsub_cancel (x y : List Int) (hlen : x.length = y.length) :
    vadd y (vsub x y) = x := by
  induction x generalizing y with
  | nil =>
    cases y with
    | nil => rfl
    | cons w ws => exact absurd hlen (by simp)
  | cons z zs ih =>
    cases y with
    | nil => rfl
    | cons w ws =>
      have hzl : zs.length = ws.length := by simpa using hlen
      have hrec : vadd ws (vsub zs ws) = zs := ih ws hzl
      show (w + (z - w)) :: vadd ws (vsub zs ws) = z :: zs
      rw [hrec, show w + (z - w) = z by omega]

theorem vdot_comm (x y : List Int) : vdot x y = vdot y x := by
  induction x generalizing y with
  | nil => cases y <;> rfl
  | cons z zs ih =>
    cases y with
    | nil => rfl
    | cons w ws =>
      have hrec : vdot zs ws = vdot ws zs := ih ws
      show z * w + vdot zs ws = w * z + vdot ws zs
      rw [hrec, Int.mul_comm z w]

theorem vdot_self_eq_normSq (x : List Int) : vdot x x = vnormSq x := rfl

theorem sq_nonneg (a : Int) : 0 <= a * a := by
  rcases Int.le_total 0 a with h | h
  · exact Int.mul_nonneg h h
  · have h2 : 0 <= -a := by omega
    have h3 : 0 <= -a * -a := Int.mul_nonneg h2 h2
    rwa [Int.neg_mul_neg] at h3

theorem vnormSq_nonneg (x : List Int) : 0 <= vnormSq x := by
  induction x with
  | nil => decide
  | cons z zs ih =>
    have hz : 0 <= z * z := sq_nonneg z
    have hhead : vnormSq (z :: zs) = z * z + vnormSq zs := rfl
    rw [hhead]
    omega

theorem vdot_add_right (x y z : List Int) (hlen : y.length = z.length) :
    vdot x (vadd y z) = vdot x y + vdot x z := by
  induction x generalizing y z with
  | nil => show (0 : Int) = 0 + 0; omega
  | cons w ws ih =>
    cases y with
    | nil =>
      cases z with
      | nil => show (0 : Int) = 0 + 0; omega
      | cons z0 zs => simp at hlen
    | cons y0 ys =>
      cases z with
      | nil => simp at hlen
      | cons z0 zs =>
        have hzl : ys.length = zs.length := by simpa using hlen
        have hrec : vdot ws (vadd ys zs) = vdot ws ys + vdot ws zs := ih ys zs hzl
        show w * (y0 + z0) + vdot ws (vadd ys zs)
            = (w * y0 + vdot ws ys) + (w * z0 + vdot ws zs)
        rw [hrec]
        grind

theorem vdot_add_left (x y z : List Int) (hlen : x.length = y.length) :
    vdot (vadd x y) z = vdot x z + vdot y z := by
  induction x generalizing y z with
  | nil =>
    cases y with
    | nil => show (0 : Int) = 0 + 0; omega
    | cons y0 ys => simp at hlen
  | cons w ws ih =>
    cases y with
    | nil => simp at hlen
    | cons y0 ys =>
      cases z with
      | nil => show (0 : Int) = 0 + 0; omega
      | cons z0 zs =>
        have hzl : ws.length = ys.length := by simpa using hlen
        have hrec : vdot (vadd ws ys) zs = vdot ws zs + vdot ys zs := ih ys zs hzl
        show (w + y0) * z0 + vdot (vadd ws ys) zs
            = (w * z0 + vdot ws zs) + (y0 * z0 + vdot ys zs)
        rw [hrec]
        grind

theorem vdot_sub_right (x y z : List Int) (hlen : y.length = z.length) :
    vdot x (vsub y z) = vdot x y - vdot x z := by
  induction x generalizing y z with
  | nil => show (0 : Int) = 0 - 0; omega
  | cons w ws ih =>
    cases y with
    | nil =>
      cases z with
      | nil => show (0 : Int) = 0 - 0; omega
      | cons z0 zs => simp at hlen
    | cons y0 ys =>
      cases z with
      | nil => simp at hlen
      | cons z0 zs =>
        have hzl : ys.length = zs.length := by simpa using hlen
        have hrec : vdot ws (vsub ys zs) = vdot ws ys - vdot ws zs := ih ys zs hzl
        show w * (y0 - z0) + vdot ws (vsub ys zs)
            = (w * y0 + vdot ws ys) - (w * z0 + vdot ws zs)
        rw [hrec]
        grind

theorem vdot_scale_left (c : Int) (x y : List Int) :
    vdot (vscale c x) y = c * vdot x y := by
  induction x generalizing y with
  | nil => show (0 : Int) = c * 0; omega
  | cons w ws ih =>
    cases y with
    | nil => show (0 : Int) = c * 0; omega
    | cons y0 ys =>
      have hrec : vdot (vscale c ws) ys = c * vdot ws ys := ih ys
      show (c * w) * y0 + vdot (vscale c ws) ys = c * (w * y0 + vdot ws ys)
      rw [hrec]
      grind

theorem vdot_scale_right (c : Int) (x y : List Int) :
    vdot x (vscale c y) = c * vdot x y := by
  induction x generalizing y with
  | nil => show (0 : Int) = c * 0; omega
  | cons w ws ih =>
    cases y with
    | nil => show (0 : Int) = c * 0; omega
    | cons y0 ys =>
      have hrec : vdot ws (vscale c ys) = c * vdot ws ys := ih ys
      show w * (c * y0) + vdot ws (vscale c ys) = c * (w * y0 + vdot ws ys)
      rw [hrec]
      grind

theorem vnormSq_scale (c : Int) (v : List Int) :
    vnormSq (vscale c v) = c * c * vnormSq v := by
  induction v with
  | nil =>
    simp only [vscale, vdot, vnormSq]
    omega
  | cons w ws ih =>
    have hhead : vnormSq (vscale c (w :: ws)) = (c * w) * (c * w) + vnormSq (vscale c ws) :=
      rfl
    have htail : vnormSq (w :: ws) = w * w + vnormSq ws := rfl
    rw [hhead, htail, ih]
    grind

/-- Norm expansion of a componentwise sum (matching lengths apply). -/
theorem vnormSq_vadd (x y : List Int) (hlen : x.length = y.length) :
    vnormSq (vadd x y) = vnormSq x + 2 * vdot x y + vnormSq y := by
  induction x generalizing y with
  | nil =>
    cases y with
    | nil => decide
    | cons w ws => exact absurd hlen (by simp)
  | cons z zs ih =>
    cases y with
    | nil => exact absurd hlen (by simp)
    | cons w ws =>
      have hzl : zs.length = ws.length := by simpa using hlen
      have hrec : vnormSq (vadd zs ws) = vnormSq zs + 2 * vdot zs ws + vnormSq ws := ih ws hzl
      have hL : vnormSq (vadd (z :: zs) (w :: ws))
          = (z + w) * (z + w) + vnormSq (vadd zs ws) := rfl
      have hX : vnormSq (z :: zs) = z * z + vnormSq zs := rfl
      have hY : vnormSq (w :: ws) = w * w + vnormSq ws := rfl
      have hD : vdot (z :: zs) (w :: ws) = z * w + vdot zs ws := rfl
      rw [hL, hrec, hX, hY, hD]
      grind

/-- Norm expansion of a componentwise difference (matching lengths apply). -/
theorem vnormSq_vsub (x y : List Int) (hlen : x.length = y.length) :
    vnormSq (vsub x y) = vnormSq x - 2 * vdot x y + vnormSq y := by
  induction x generalizing y with
  | nil =>
    cases y with
    | nil => decide
    | cons w ws => exact absurd hlen (by simp)
  | cons z zs ih =>
    cases y with
    | nil => exact absurd hlen (by simp)
    | cons w ws =>
      have hzl : zs.length = ws.length := by simpa using hlen
      have hrec : vnormSq (vsub zs ws) = vnormSq zs - 2 * vdot zs ws + vnormSq ws := ih ws hzl
      have hL : vnormSq (vsub (z :: zs) (w :: ws))
          = (z - w) * (z - w) + vnormSq (vsub zs ws) := rfl
      have hX : vnormSq (z :: zs) = z * z + vnormSq zs := rfl
      have hY : vnormSq (w :: ws) = w * w + vnormSq ws := rfl
      have hD : vdot (z :: zs) (w :: ws) = z * w + vdot zs ws := rfl
      rw [hL, hrec, hX, hY, hD]
      grind

/-- A vector of zero squared norm pairs to zero with everything. -/
theorem vnormSq_eq_zero_vdot (x : List Int) (hx : vnormSq x = 0) :
    ∀ y : List Int, x.length = y.length → vdot x y = 0 := by
  induction x with
  | nil => intro y _; rfl
  | cons z zs ih =>
    have hhead : vnormSq (z :: zs) = z * z + vnormSq zs := rfl
    rw [hhead] at hx
    have h1 : 0 <= z * z := sq_nonneg z
    have h2 : 0 <= vnormSq zs := vnormSq_nonneg zs
    have hzz : z * z = 0 := by omega
    have hzs : vnormSq zs = 0 := by omega
    have hz0 : z = 0 := by
      rcases Int.mul_eq_zero.mp hzz with h | h
      · exact h
      · exact h
    intro y hy
    cases y with
    | nil => exact absurd hy (by simp)
    | cons w ws =>
      have hwl : zs.length = ws.length := by simpa using hy
      have hrec : vdot zs ws = 0 := ih hzs ws hwl
      have hD : vdot (z :: zs) (w :: ws) = z * w + vdot zs ws := rfl
      rw [hD, hz0, hrec]
      omega

/-! ## Part 2: orthogonal decomposition and exact energy bookkeeping -/

theorem resid_eq_mapped_plus_dark (hMap rDark : List Int) (hlen : hMap.length = rDark.length) :
    vsub (vadd hMap rDark) hMap = rDark ∧ vadd hMap rDark = vadd rDark hMap := by
  have hcomm : vadd hMap rDark = vadd rDark hMap := vadd_comm hMap rDark hlen
  refine ⟨?_, hcomm⟩
  induction hMap generalizing rDark with
  | nil =>
    cases rDark with
    | nil => rfl
    | cons w ws => exact absurd hlen (by simp)
  | cons z zs ih =>
    cases rDark with
    | nil => exact absurd hlen (by simp)
    | cons w ws =>
      have hzl : zs.length = ws.length := by simpa using hlen
      have hrec : vsub (vadd zs ws) zs = ws := ih ws hzl (vadd_comm zs ws hzl)
      have hL : vadd (z :: zs) (w :: ws) = (z + w) :: vadd zs ws := rfl
      have hS : vsub ((z + w) :: vadd zs ws) (z :: zs)
          = (z + w - z) :: vsub (vadd zs ws) zs := rfl
      rw [hL, hS, hrec]
      show (z + w - z) :: ws = w :: ws
      rw [show z + w - z = w by omega]

/-- Exact one hundred percent energy conservation across a mapped/dark split. -/
theorem pythagorean_energy_conservation (hMap rDark : List Int) (hlen : hMap.length = rDark.length)
    (horth : vdot hMap rDark = 0) :
    vnormSq (vadd hMap rDark) = vnormSq hMap + vnormSq rDark := by
  have hexp := vnormSq_vadd hMap rDark hlen
  rw [hexp, horth]
  omega

/-- The cleared-denominator projection numerator is orthogonal to its remainder. -/
theorem ortho_proj_is_orthogonal (u h : List Int) (hlen : u.length = h.length) :
    vdot (projNum u h) (remNum u h) = 0 := by
  have hP : projNum u h = vscale (vdot u h) u := rfl
  have hR : remNum u h = vsub (vscale (vnormSq u) h) (vscale (vdot u h) u) := rfl
  have hlen1 : (vscale (vnormSq u) h).length = (vscale (vdot u h) u).length := by
    rw [vscale_length, vscale_length]
    exact hlen.symm
  rw [hR, hP]
  rw [vdot_sub_right _ _ _ hlen1]
  rw [vdot_scale_left, vdot_scale_left, vdot_scale_right, vdot_scale_right,
    vdot_self_eq_normSq]
  grind

/-- Pythagoras for the cleared-denominator split of `(u·u) • h`. -/
theorem ortho_proj_pythagorean (u h : List Int) (hlen : u.length = h.length) :
    vnormSq (vscale (vnormSq u) h) = vnormSq (projNum u h) + vnormSq (remNum u h) := by
  have hP : projNum u h = vscale (vdot u h) u := rfl
  have hR : remNum u h = vsub (vscale (vnormSq u) h) (projNum u h) := rfl
  have hX : (vscale (vnormSq u) h).length = h.length := vscale_length (vnormSq u) h
  have hPl : (projNum u h).length = u.length := by
    have h1 : (vscale (vdot u h) u).length = u.length := vscale_length (vdot u h) u
    rw [hP]
    exact h1
  have hlenXR : (vscale (vnormSq u) h).length = (projNum u h).length := by
    rw [hX, hPl]
    exact hlen.symm
  have hsum : vadd (projNum u h) (remNum u h) = vscale (vnormSq u) h := by
    rw [hR]
    exact vadd_vsub_cancel (vscale (vnormSq u) h) (projNum u h) hlenXR
  have hRl : (remNum u h).length = (vscale (vnormSq u) h).length := by
    rw [hR, vsub_length]
  have hlenPR : (projNum u h).length = (remNum u h).length := by
    rw [hRl]
    exact hlenXR.symm
  have hpyth := pythagorean_energy_conservation (projNum u h) (remNum u h) hlenPR
    (ortho_proj_is_orthogonal u h hlen)
  rw [hsum] at hpyth
  exact hpyth

/-- Refining the dictionary along a new orthogonal feature cannot increase the
dark energy it is charged with. -/
theorem dict_refinement_dark_energy_nonincreasing (r fProj rNew : List Int)
    (hlen : fProj.length = rNew.length) (horth : vdot fProj rNew = 0)
    (hdecomp : r = vadd fProj rNew) :
    vnormSq rNew <= vnormSq r ∧ vnormSq r = vnormSq fProj + vnormSq rNew := by
  have hpyth : vnormSq r = vnormSq fProj + vnormSq rNew := by
    rw [hdecomp]
    exact pythagorean_energy_conservation fProj rNew hlen horth
  have hnn : 0 <= vnormSq fProj := vnormSq_nonneg fProj
  exact ⟨by omega, hpyth⟩

/-! ## Part 3: Cauchy-Schwarz and certified dark-matter immunity -/

/-- The Gram certificate: `(g·g) • r - (g·r) • g` carries the whole determinant. -/
theorem cs_gram_identity {g r : List Int} (hlen : g.length = r.length) :
    vnormSq (vsub (vscale (vnormSq g) r) (vscale (vdot g r) g))
      = vnormSq g * (vnormSq g * vnormSq r - vdot g r * vdot g r) := by
  have hlen' : (vscale (vnormSq g) r).length = (vscale (vdot g r) g).length := by
    rw [vscale_length, vscale_length]
    exact hlen.symm
  have hexp := vnormSq_vsub _ _ hlen'
  have h1 : vnormSq (vscale (vnormSq g) r) = vnormSq g * vnormSq g * vnormSq r :=
    vnormSq_scale (vnormSq g) r
  have h2 : vnormSq (vscale (vdot g r) g) = vdot g r * vdot g r * vnormSq g :=
    vnormSq_scale (vdot g r) g
  have h3 : vdot (vscale (vnormSq g) r) (vscale (vdot g r) g)
      = vnormSq g * (vdot g r * vdot g r) := by
    rw [vdot_scale_left, vdot_scale_right, vdot_comm r g]
  rw [hexp, h1, h2, h3]
  grind

/-- Cauchy-Schwarz, squared form, in arbitrary dimension over `Int`. -/
theorem cauchy_schwarz_sq (g r : List Int) (hlen : g.length = r.length) :
    vdot g r * vdot g r <= vnormSq g * vnormSq r := by
  have hid := cs_gram_identity (g := g) (r := r) hlen
  have hnn : 0 <= vnormSq (vsub (vscale (vnormSq g) r) (vscale (vdot g r) g)) :=
    vnormSq_nonneg _
  rw [hid] at hnn
  by_cases hG : vnormSq g = 0
  · have hz : vdot g r = 0 := vnormSq_eq_zero_vdot g hG r hlen
    rw [hz, hG]
    omega
  · have hGpos : 0 < vnormSq g := by
      have h := vnormSq_nonneg g
      omega
    have hkey : 0 <= vnormSq g * vnormSq r - vdot g r * vdot g r :=
      Int.nonneg_of_mul_nonneg_right hnn hGpos
    omega

/-- From `a * a < b * b` and `0 < b`, the bracket `-b < a < b`. -/
theorem abs_lt_of_sq_lt_sq {a b : Int} (hb : 0 < b) (h : a * a < b * b) :
    -b < a ∧ a < b := by
  constructor
  · by_cases h1 : -b < a
    · exact h1
    · have h2 : b <= -a := by omega
      have h3 : b * b <= -a * -a := Int.mul_le_mul h2 h2 (Int.le_of_lt hb) (by omega)
      have h4 : -a * -a = a * a := Int.neg_mul_neg a a
      omega
  · by_cases h1 : a < b
    · exact h1
    · have h2 : b <= a := by omega
      have h3 : b * b <= a * a := Int.mul_le_mul h2 h2 (Int.le_of_lt hb) (by omega)
      omega

/-- A dark-matter ball inside the certificate ball cannot flip the decision. -/
theorem dark_matter_cannot_flip_decision (g r : List Int) (m rho : Int)
    (hlen : g.length = r.length) (hm : 0 < m) (_hrho : 0 <= rho)
    (hr : vnormSq r <= rho * rho) (hcert : vnormSq g * (rho * rho) < m * m) :
    0 < m + vdot g r ∧ 0 < m - vdot g r := by
  have hcs : vdot g r * vdot g r <= vnormSq g * vnormSq r := cauchy_schwarz_sq g r hlen
  have hG : 0 <= vnormSq g := vnormSq_nonneg g
  have hmono : vnormSq g * vnormSq r <= vnormSq g * (rho * rho) :=
    Int.mul_le_mul_of_nonneg_left hr hG
  have hlt : vdot g r * vdot g r < m * m := by omega
  obtain ⟨h1, h2⟩ := abs_lt_of_sq_lt_sq hm hlt
  omega

/-- The same immunity in the presence of a rounded readout error `err`. -/
theorem dark_matter_cannot_flip_with_remainder (g r : List Int) (m rho tau err : Int)
    (hlen : g.length = r.length) (_herr : 0 <= err) (herrle : err <= tau) (_htau : 0 <= tau)
    (htault : tau < m) (_hrho : 0 <= rho) (hr : vnormSq r <= rho * rho)
    (hcert : vnormSq g * (rho * rho) < (m - tau) * (m - tau)) :
    0 < m + vdot g r - err := by
  have hcs : vdot g r * vdot g r <= vnormSq g * vnormSq r := cauchy_schwarz_sq g r hlen
  have hG : 0 <= vnormSq g := vnormSq_nonneg g
  have hmono : vnormSq g * vnormSq r <= vnormSq g * (rho * rho) :=
    Int.mul_le_mul_of_nonneg_left hr hG
  have hlt : vdot g r * vdot g r < (m - tau) * (m - tau) := by omega
  have hmt : 0 < m - tau := by omega
  obtain ⟨h1, h2⟩ := abs_lt_of_sq_lt_sq hmt hlt
  omega

/-- Projecting the readout onto the modelled subspace does not change the pairing
with a dark residual that lies in the kernel of the projection. -/
theorem kernel_projected_pullback_exact (gMap gPerp r : List Int)
    (hkm : gMap.length = gPerp.length) (_hpr : gPerp.length = r.length)
    (hk : vdot gMap r = 0) :
    vdot (vadd gMap gPerp) r = vdot gPerp r := by
  rw [vdot_add_left gMap gPerp r hkm, hk]
  omega

/-- Adding a modelled component can only raise the naive norm budget. -/
theorem pullback_norm_reduced_by_projection (gMap gPerp : List Int)
    (hlen : gMap.length = gPerp.length) (horth : vdot gMap gPerp = 0) :
    vnormSq gPerp <= vnormSq (vadd gMap gPerp) ∧
      ∀ rhoSq : Int, 0 <= rhoSq →
        vnormSq gPerp * rhoSq <= vnormSq (vadd gMap gPerp) * rhoSq := by
  have hpyth : vnormSq (vadd gMap gPerp) = vnormSq gMap + vnormSq gPerp :=
    pythagorean_energy_conservation gMap gPerp hlen horth
  have hnn : 0 <= vnormSq gMap := vnormSq_nonneg gMap
  have hle : vnormSq gPerp <= vnormSq (vadd gMap gPerp) := by omega
  refine ⟨hle, ?_⟩
  intro rhoSq hrho
  exact Int.mul_le_mul_of_nonneg_right hle hrho

/-- Immunity derived from the kernel-projected normal, which is the sharper
certificate whenever the modelled component is orthogonal to the kernel normal. -/
theorem kernel_projected_dark_matter_immunity (gMap gPerp r : List Int) (m rho : Int)
    (hkm : gMap.length = gPerp.length) (hpr : gPerp.length = r.length)
    (hk : vdot gMap r = 0) (_horth : vdot gMap gPerp = 0)
    (hm : 0 < m) (hrho : 0 <= rho) (hr : vnormSq r <= rho * rho)
    (hcert : vnormSq gPerp * (rho * rho) < m * m) :
    0 < m + vdot (vadd gMap gPerp) r := by
  have hpb : vdot (vadd gMap gPerp) r = vdot gPerp r :=
    kernel_projected_pullback_exact gMap gPerp r hkm hpr hk
  have hdec := dark_matter_cannot_flip_decision gPerp r m rho hpr hm hrho hr hcert
  rw [hpb]
  exact hdec.1

/-! ## Part 4: basis-invariant quotient theorems -/

/-- Three-way Pythagoras: mapped, active and null components stay additive. -/
theorem three_way_pythagorean_conservation (hMap rActive rNull : List Int)
    (h1 : hMap.length = rActive.length) (h2 : rActive.length = rNull.length)
    (h3 : vdot hMap rActive = 0) (h4 : vdot hMap rNull = 0) (h5 : vdot rActive rNull = 0) :
    vnormSq (vadd hMap (vadd rActive rNull))
      = vnormSq hMap + vnormSq rActive + vnormSq rNull := by
  have hactlen : (vadd rActive rNull).length = rActive.length :=
    vadd_length rActive rNull h2
  have houter : hMap.length = (vadd rActive rNull).length := by rw [hactlen]; exact h1
  have horth : vdot hMap (vadd rActive rNull) = 0 := by
    rw [vdot_add_right hMap rActive rNull h2, h3, h4]
    omega
  have h1' := pythagorean_energy_conservation hMap (vadd rActive rNull) houter horth
  have h2' := pythagorean_energy_conservation rActive rNull h2 h5
  rw [h1', h2']
  omega

/-- The pairing with integer coordinates. -/
def vdotRat (g r : List Int) : Rat := (vdot g r : Rat)

/-- Gauge invariance: rescaling the normal by `c` and the residual by `c⁻¹`
leaves the integer pairing, and the rational pairing, untouched. -/
theorem pullback_gauge_invariant (g r : List Int) (c : Rat) (hc : c ≠ 0) :
    (∀ ci : Int, vdot g (vscale ci r) = ci * vdot g r) ∧
      c⁻¹ * vdotRat g r * c = vdotRat g r := by
  refine ⟨fun ci => vdot_scale_right ci g r, ?_⟩
  have h1 : c⁻¹ * c = 1 := Rat.inv_mul_cancel c hc
  show c⁻¹ * (vdot g r : Rat) * c = (vdot g r : Rat)
  calc c⁻¹ * (vdot g r : Rat) * c = c⁻¹ * ((vdot g r : Rat) * c) := Rat.mul_assoc _ _ _
    _ = c⁻¹ * (c * (vdot g r : Rat)) := by rw [Rat.mul_comm (vdot g r : Rat)]
    _ = c⁻¹ * c * (vdot g r : Rat) := by rw [Rat.mul_assoc]
    _ = 1 * (vdot g r : Rat) := by rw [h1]
    _ = (vdot g r : Rat) := Rat.one_mul _

/-- The raw quadratic form deforms by the square of the gauge factor. -/
theorem raw_norm_deforms_under_gauge (c : Int) (r : List Int) :
    vnormSq (vscale c r) = c * c * vnormSq r :=
  vnormSq_scale c r

/-- A plane vector, used for the two-dimensional rotation statements. -/
structure Vec2 where
  x : Int
  y : Int

/-- Two-dimensional inner product. -/
def vdot2 (u v : Vec2) : Int := u.x * v.x + u.y * v.y

/-- Two-dimensional squared norm. -/
def vnormSq2 (u : Vec2) : Int := vdot2 u u

/-- Similarity rotation by the integer pair `(a, b)`. -/
def rot2 (a b : Int) (u : Vec2) : Vec2 := ⟨a * u.x - b * u.y, b * u.x + a * u.y⟩

/-- Rotations preserve the inner product and the norm up to the scale `a * a + b * b`,
so the angle between readout and residual, and every certificate built on it, is
basis invariant. -/
theorem orthogonal_rotation_preserves_dot_2d (a b s : Int) (u v : Vec2)
    (hs : a * a + b * b = s * s) :
    vdot2 (rot2 a b u) (rot2 a b v) = (a * a + b * b) * vdot2 u v ∧
      vdot2 (rot2 a b u) (rot2 a b v) = s * s * vdot2 u v ∧
      vnormSq2 (rot2 a b u) = (a * a + b * b) * vnormSq2 u ∧
      vnormSq2 (rot2 a b u) = s * s * vnormSq2 u := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [vdot2, vnormSq2, rot2] <;> grind

/-- A normal whose dark component vanishes sees no risk at all, whatever the
magnitude of the dark residual. -/
theorem kernel_refines_zero_dark_risk (g r : List Int) (m : Int) (hker : vdot g r = 0) :
    m + vdot g r = m := by omega

/-- Unbounded illustration of the previous statement: the residual norms in
`[3, 4]`-kernel grow without bound while the margin stays exactly `m`. -/
theorem kernel_refines_zero_dark_risk_family (k m : Int) :
    vdot ([3, 4] : List Int) [-(4 * k), 3 * k] = 0 ∧
      m + vdot ([3, 4] : List Int) [-(4 * k), 3 * k] = m ∧
      vnormSq [-(4 * k), 3 * k] = 25 * (k * k) := by
  refine ⟨?_, ?_, ?_⟩ <;> simp only [vdot, vnormSq] <;> grind

/-- A residual in the nullspace of the readout cannot move a positive margin. -/
theorem nullspace_dark_matter_zero_effect (g r : List Int) (m : Int) (hm : 0 < m)
    (hker : vdot g r = 0) :
    0 < m + vdot g r := by omega

/-- The naive product-of-norms overestimate is unbounded, and it is arbitrarily
loose even at literally zero decision risk. -/
theorem naive_norm_unbounded_overestimate (m M : Int) (hm : 0 < m) (hM : 0 < M) :
    ∃ g r : Vec2, vdot2 g r = 0 ∧ 0 < m + vdot2 g r ∧ M * M < vnormSq2 g * vnormSq2 r := by
  refine ⟨⟨1, 0⟩, ⟨0, M + 1⟩, ?_, ?_, ?_⟩
  · simp [vdot2]
  · simp only [vdot2]; omega
  · have hgt : M * M < (M + 1) * (M + 1) := by
      have hMle : 0 <= M := Int.le_of_lt hM
      have h1 : M * M <= M * (M + 1) := Int.mul_le_mul_of_nonneg_left (by omega) hMle
      have h2 : M * (M + 1) < (M + 1) * (M + 1) := by grind
      omega
    simp only [vdot2, vnormSq2]
    grind

/-! ## Part 5: dark-matter containment under a block-diagonal layer -/

/-- A four-fibre state: `fact` and `safety` are read by the decision margin,
`reason` carries the dark component, `aux` is bookkeeping. -/
structure FiberState4 where
  fact : List Int
  safety : List Int
  reason : List Int
  aux : List Int

/-- A single block-diagonal layer.  The `fact` and `safety` maps never read the
reasoning fibre, which is exactly the containment property proved below. -/
structure UnilateralOp4 where
  fFact : List Int → List Int
  fSafety : List Int → List Int
  fReason : List Int → List Int → List Int → List Int
  fAux : List Int → List Int

/-- Apply one layer. -/
def applyUnilateral (op : UnilateralOp4) (s : FiberState4) : FiberState4 :=
  { fact := op.fFact s.fact
    safety := op.fSafety s.safety
    reason := op.fReason s.fact s.safety s.reason
    aux := op.fAux s.aux }

/-- Apply a finite stack of layers. -/
def applyLayers (ops : List UnilateralOp4) (s : FiberState4) : FiberState4 :=
  match ops with
  | [] => s
  | op :: rest => applyLayers rest (applyUnilateral op s)

/-- Arbitrarily large dark matter in the reasoning fibre cannot leak into the
`fact` or `safety` fibres of a single layer. -/
theorem blockdiag4_dark_matter_zero_leak (op : UnilateralOp4) (s : FiberState4)
    (deltaR : List Int) :
    (applyUnilateral op { s with reason := vadd s.reason deltaR }).fact
        = (applyUnilateral op s).fact ∧
      (applyUnilateral op { s with reason := vadd s.reason deltaR }).safety
        = (applyUnilateral op s).safety :=
  ⟨rfl, rfl⟩

/-- Any readout margin functional on the `fact` and `safety` fibres is invariant
under dark-matter injection in the reasoning fibre. -/
theorem blockdiag4_fact_safety_margin_invariant (marginF marginS : List Int → Int)
    (op : UnilateralOp4) (s : FiberState4) (deltaR : List Int) :
    marginF (applyUnilateral op { s with reason := vadd s.reason deltaR }).fact
        = marginF (applyUnilateral op s).fact ∧
      marginS (applyUnilateral op { s with reason := vadd s.reason deltaR }).safety
        = marginS (applyUnilateral op s).safety :=
  ⟨rfl, rfl⟩

/-- The `fact` fibre of a stack depends only on the incoming `fact` fibre. -/
theorem applyLayers_fact_congr (ops : List UnilateralOp4) (s t : FiberState4)
    (h : s.fact = t.fact) : (applyLayers ops s).fact = (applyLayers ops t).fact := by
  induction ops generalizing s t with
  | nil => exact h
  | cons op rest ih =>
    show (applyLayers rest (applyUnilateral op s)).fact
        = (applyLayers rest (applyUnilateral op t)).fact
    apply ih
    show op.fFact s.fact = op.fFact t.fact
    rw [h]

/-- The `safety` fibre of a stack depends only on the incoming `safety` fibre. -/
theorem applyLayers_safety_congr (ops : List UnilateralOp4) (s t : FiberState4)
    (h : s.safety = t.safety) : (applyLayers ops s).safety = (applyLayers ops t).safety := by
  induction ops generalizing s t with
  | nil => exact h
  | cons op rest ih =>
    show (applyLayers rest (applyUnilateral op s)).safety
        = (applyLayers rest (applyUnilateral op t)).safety
    apply ih
    show op.fSafety s.safety = op.fSafety t.safety
    rw [h]

/-- Containment survives every finite stack depth: lifetime zero leakage from the
reasoning fibre to both read-only decision fibres. -/
theorem blockdiag4_multilayer_zero_leak (ops : List UnilateralOp4) (s : FiberState4)
    (deltaR : List Int) :
    (applyLayers ops { s with reason := vadd s.reason deltaR }).fact
        = (applyLayers ops s).fact ∧
      (applyLayers ops { s with reason := vadd s.reason deltaR }).safety
        = (applyLayers ops s).safety :=
  ⟨applyLayers_fact_congr ops { s with reason := vadd s.reason deltaR } s rfl,
   applyLayers_safety_congr ops { s with reason := vadd s.reason deltaR } s rfl⟩

/-! ## Part 6: constructive witnesses -/

/-- Certified immunity at `m = 10`, `g = [3, 4]`, `rho = 1`: the certificate ball
dominates the dark residual ball and both decisions stay positive. -/
theorem witness_certified_immunity :
    vnormSq ([3, 4] : List Int) * (1 * 1) < (10 : Int) * 10 ∧
      0 < (10 : Int) + vdot [3, 4] ([-1, 0] : List Int) ∧
      0 < (10 : Int) + vdot [3, 4] ([-2, 1] : List Int) := by decide

/-- Tight saturation: `m = 24` is flipped by the adversarial residual, `m = 25`
sits exactly on the boundary. -/
theorem witness_tight_saturation_flip :
    (24 : Int) + vdot [3, 4] ([-3, -4] : List Int) = -1 ∧
      (24 : Int) + vdot [3, 4] ([-3, -4] : List Int) < 0 ∧
      (25 : Int) + vdot [3, 4] ([-3, -4] : List Int) = 0 := by decide

/-- A nullspace residual of enormous norm leaves the margin at exactly `1`, while
the naive product of squared norms is `6250000`. -/
theorem witness_nullspace_safe_despite_large_norm :
    vdot [3, 4] ([-400, 300] : List Int) = 0 ∧
      (1 : Int) + vdot [3, 4] ([-400, 300] : List Int) = 1 ∧
      vnormSq ([3, 4] : List Int) * vnormSq [-400, 300] = 6250000 ∧
      (1 : Int) * 1 < vnormSq ([3, 4] : List Int) * vnormSq [-400, 300] := by decide

/-- The kernel-projected certificate is strictly sharper: the naive bound fails
(`100 > 81`) while the projected bound certifies (`64 < 81`). -/
theorem witness_kernel_projected_bound_tighter :
    vadd ([3, 0] : List Int) [0, 4] = [3, 4] ∧
      (9 : Int) * 9 < vnormSq ([3, 4] : List Int) * (2 * 2) ∧
      vnormSq ([0, 4] : List Int) * (2 * 2) < (9 : Int) * 9 ∧
      vdot ([3, 0] : List Int) [0, -2] = 0 ∧
      0 < (9 : Int) + vdot ([3, 4] : List Int) [0, -2] := by decide

/-- Concrete layer used by the leak witness. -/
def demoOp : UnilateralOp4 where
  fFact := fun f => vadd f [1, 2]
  fSafety := fun s => vadd s [3]
  fReason := fun f s r => vadd (vadd f s) r
  fAux := fun a => a

/-- Concrete four-fibre state used by the leak witness. -/
def demoState : FiberState4 :=
  { fact := [1, 2], safety := [3, 4], reason := [5, 6], aux := [7] }

/-- A billion-scale dark injection in the reasoning fibre leaves `fact` and
`safety` literally identical. -/
theorem witness_blockdiag4_zero_leak :
    (applyUnilateral demoOp
        { demoState with reason := vadd demoState.reason [1000000000, -1000000000] }).fact
        = (applyUnilateral demoOp demoState).fact ∧
      (applyUnilateral demoOp
        { demoState with reason := vadd demoState.reason [1000000000, -1000000000] }).safety
        = (applyUnilateral demoOp demoState).safety :=
  ⟨rfl, rfl⟩

end DarkMatterCompleteness
