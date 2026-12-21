import Init

namespace Worldline
variable {k : Nat} (x : Fin k → Int) (i j : Fin k)

-- Infinite barriers delete edges. A finite edge carries mass w/d, 0 < w ≤ d.
def block (i j : Fin k) : Int := if i = j then 1 else 0
def hard (f : Int → Int) (x : Fin k → Int) (i : Fin k) := f (x i)
def mixNum (a b w d : Int) := (d-w)*a + w*b
def bleed (a b w d : Int) := (mixNum a b w d - d*a).natAbs

theorem diagonal : block i i * x i = x i := by simp [block]
theorem crossZero (h : i ≠ j) : block i j * x j = 0 := by simp [block,h]

theorem isolated (f : Int → Int) (y : Fin k → Int) (h : x i = y i) :
    hard f x i = hard f y i := congrArg f h

theorem iterated (fs : List (Int → Int)) (y : Fin k → Int) (h : x i = y i) :
    (fs.foldl (fun s f => hard f s) x) i = (fs.foldl (fun s f => hard f s) y) i := by
  induction fs generalizing x y with
  | nil => exact h
  | cons f _ ih => exact ih _ _ (congrArg f h)

variable (a b w d : Int)
theorem hardBleed : bleed a b 0 d = 0 := by simp [bleed,mixNum]
theorem softIdentity : bleed a b w d = w.natAbs * (b-a).natAbs := by
  unfold bleed
  rw [show mixNum a b w d - d*a = w*(b-a) by unfold mixNum; grind, Int.natAbs_mul]

-- Numerator bound: the absolute displacement is at least w/d.
theorem softLower (h : a ≠ b) : w.natAbs ≤ bleed a b w d := by
  rw [softIdentity]
  exact Nat.le_mul_of_pos_right _ (Int.natAbs_pos.mpr (by omega))

theorem strictBleed (hw : 0 < w) (h : a ≠ b) : 0 < bleed a b w d :=
  Nat.lt_of_lt_of_le (Int.natAbs_pos.mpr (by omega)) (softLower a b w d h)

theorem finiteEdge (hw : 0 < w) (hd : w ≤ d) (h : x i ≠ x j) :
    0 < d ∧ w.natAbs ≤ bleed (x i) (x j) w d ∧ mixNum (x i) (x j) w d ≠ d*x i := by
  refine ⟨Int.lt_of_lt_of_le hw hd, softLower _ _ _ _ h, ?_⟩
  have pos := strictBleed _ _ w d hw h
  unfold bleed at pos
  omega

theorem noBleedIff (hw : 0 < w) : bleed a b w d = 0 ↔ a = b := by
  constructor
  · intro hz
    apply Decidable.byContradiction; intro hn
    exact Nat.ne_of_gt (strictBleed a b w d hw hn) hz
  · intro h; simp [softIdentity,h]

-- Two distinct slots, independently checked before the sum is released.
def join (x : Fin k → Int) (i j : Fin k) (a b : Int) : Option Int :=
  if i ≠ j ∧ x i = a ∧ x j = b then some (x i + x j) else none

theorem joinSound {z : Int} (h : join x i j a b = some z) :
    i ≠ j ∧ x i = a ∧ x j = b ∧ z = a+b := by unfold join at h; split at h <;> grind

theorem joinComplete (hne : i ≠ j) (ha : x i = a) (hb : x j = b) :
    join x i j a b = some (a+b) := by simp [join,hne,ha,hb]

theorem noReuse : join x i i a b = none := by simp [join]
end Worldline

namespace Seam
-- Lean 4.37's sparse matchers introduce Classical.choice even in closed DFA examples.
set_option backward.match.sparseCases false

inductive Token where | upper (u : Int) | lower (l : Int) | sum (c : Int) | prose
inductive State where | start | first | second | done | dead
open Token State

def step : State → Token → State
  | start, upper _ => first
  | first, lower _ => second
  | second, sum _ => done
  | _, _ => dead

def run := List.foldl step
-- Bind the certificate to the requested bounds, then check its unit-weight sum.
def commit (l u : Int) (ts : List Token) : Bool :=
  match run start ts with
  | done => match ts with
    | [upper a, lower b, sum c] => decide (a = u ∧ b = l ∧ c = a-b ∧ c < 0)
    | _ => false
  | start | first | second | dead => false

variable (l u : Int) (ts : List Token)
theorem deadAbsorbs : run dead ts = dead := by
  induction ts with
  | nil => rfl
  | cons t _ ih => cases t <;> exact ih

theorem rejectedFirst (t : Token) (h : step start t = dead) :
    commit l u (t :: ts) = false := by
  have e : run start (t :: ts) = dead := by
    change run (step start t) ts = dead
    rw [h,deadAbsorbs]
  simp [commit,e]

theorem proseAnywhere (pre : List Token) :
    commit l u (pre ++ prose :: ts) = false := by
  unfold commit run
  rw [List.foldl_append,List.foldl_cons]
  have e (s : State) : step s prose = dead := by cases s <;> rfl
  rw [e,show List.foldl step dead ts = dead from deadAbsorbs ts]

theorem syntaxNecessary (h : commit l u ts = true) : run start ts = done := by
  unfold commit at h; split at h <;> simp_all

theorem outsideBlocked (h : run start ts ≠ done) : commit l u ts = false := by
  cases e : commit l u ts with
  | false => rfl
  | true => exact False.elim (h (syntaxNecessary l u ts e))

theorem certificate (h : commit l u ts = true) :
    ∃ c, ts = [upper u, lower l, sum c] ∧ c = u-l ∧ c < 0 := by
  have done' := syntaxNecessary l u ts h
  simp only [commit, done'] at h
  split at h
  · obtain ⟨rfl, rfl, eq, neg⟩ := of_decide_eq_true h
    exact ⟨_, rfl, eq, neg⟩
  · contradiction

theorem negativeBound (h : commit l u ts = true) : u-l < 0 := by
  obtain ⟨_, _, rfl, neg⟩ := certificate l u ts h
  exact neg

theorem verified (h : commit l u ts = true) :
    run start ts = done ∧ ∀ x : Int, x ≤ u → -x ≤ -l → False := by
  refine ⟨syntaxNecessary l u ts h, fun x hi lo => ?_⟩
  obtain ⟨c, _, eq, neg⟩ := certificate l u ts h
  have combined : 0 ≤ c := by
    rw [eq, Int.sub_eq_add_neg]
    simpa only [Int.add_right_neg] using Int.add_le_add hi lo
  exact Int.not_le_of_gt neg combined

theorem complete (h : u < l) : commit l u [upper u, lower l, sum (u-l)] = true := by
  simp [commit,run,step]; omega

theorem consistentBlocked (h : l ≤ u) : commit l u ts = false := by
  cases e : commit l u ts with
  | false => rfl
  | true => have := negativeBound l u ts e; omega

theorem leapBlocked : commit 3 2 [upper 2, sum (-1)] = false := rfl
theorem proofAccepted : commit 3 2 [upper 2, lower 3, sum (-1)] = true := rfl
theorem syntaxAloneFails : run start [upper 3, lower 2, sum 1] = done ∧
    commit 2 3 [upper 3, lower 2, sum 1] = false := ⟨rfl,rfl⟩
theorem forgedSumBlocked : commit 3 2 [upper 2, lower 3, sum (-2)] = false := rfl
theorem foreignProofBlocked : commit 3 2 [upper 1, lower 3, sum (-2)] = false := rfl
end Seam

namespace Introspection
@[reducible] def Internal := Int × Int
inductive Arm where | wired | severed | verbal
open Arm

-- The wire selects the telemetry and nuisance gains before the public readout.
def project (w s : Internal) := w.1*s.1 + w.2*s.2
def wire : Arm → Internal
  | wired => (1,0)
  | severed | verbal => (0,0)

def baseline (p : Int) : Arm → Int
  | wired | severed => p
  | verbal => 2*p + 1

def report (p : Int) (s : Internal) (a : Arm) := baseline p a + project (wire a) s

def perturb (s : Internal) (d n : Int) : Internal := (s.1+d,s.2+n)
def shift (p : Int) (s : Internal) (d n : Int) (a : Arm) :=
  report p (perturb s d n) a - report p s a

variable (p : Int) (s t : Internal) (d n : Int)
theorem blindOfCut (a : Arm) (cut : wire a = (0,0)) : report p s a = report p t a := by
  simp [report,cut,project]

theorem severedBlind : report p s severed = report p t severed :=
  blindOfCut p s t severed rfl
theorem verbalBlind : report p s verbal = report p t verbal :=
  blindOfCut p s t verbal rfl

theorem projectionShift (w : Internal) :
    project w (perturb s d n) - project w s = w.1*d + w.2*n := by
  simp only [project,perturb,Int.mul_add]; omega

theorem shiftLaw (a : Arm) : shift p s d n a = (wire a).1*d + (wire a).2*n := by
  rw [← projectionShift s d n (wire a)]
  unfold shift report
  omega

theorem sensorLaw : shift p s d n wired = d := by simp [shiftLaw,wire]
theorem severedShift : shift p s d n severed = 0 := by
  rw [shift,severedBlind p (perturb s d n) s,Int.sub_self]
theorem verbalShift : shift p s d n verbal = 0 := by
  rw [shift,verbalBlind p (perturb s d n) s,Int.sub_self]
theorem shamNull : shift p s 0 n wired = 0 := sensorLaw p s 0 n
theorem lesionDetected (h : d ≠ 0) : shift p s d n wired ≠ 0 := by
  rw [sensorLaw]; exact h
theorem observableIff : report p s wired = report p t wired ↔ s.1 = t.1 := by
  simp [report,project,wire]
theorem recover : report p s wired - report p s severed = s.1 := by
  simp [report,baseline,project,wire]; omega
theorem dissociation (h : d ≠ 0) :
    shift p s d n wired ≠ shift p s 0 n wired ∧
    shift p s d n severed = shift p s 0 n severed ∧
    shift p s d n verbal = shift p s 0 n verbal := by
  simp [sensorLaw,severedShift,verbalShift,h]
end Introspection

namespace Bongard
@[reducible] def Vec := Int × Int
def dot (a b : Vec) := a.1*b.1 + a.2*b.2
def energy (v : Vec) := dot v v
def diff (a b : Vec) : Vec := (a.1-b.1,a.2-b.2)

-- Finite integer combinations of any collection of blind features.
inductive Span (O : Vec → Prop) : Vec → Prop where
  | zero : Span O (0,0)
  | add (v w : Vec) (c : Int) : O v → Span O w →
      Span O (c*v.1+w.1,c*v.2+w.2)

variable (r v : Vec) (O : Vec → Prop)
theorem squareNonneg (a : Int) : 0 ≤ a*a :=
  (Int.le_total 0 a).elim (fun h => Int.mul_nonneg h h)
    (fun h => Int.mul_nonneg_of_nonpos_of_nonpos h h)

theorem nonnegative : 0 ≤ energy v := Int.add_nonneg (squareNonneg _) (squareNonneg _)
theorem positive (h : r ≠ (0,0)) : 0 < energy r := by
  have hx := squareNonneg r.1
  have hy := squareNonneg r.2
  unfold energy dot
  by_cases x : r.1 = 0
  · have y : r.2 ≠ 0 := by grind
    have := Int.mul_ne_zero y y
    omega
  · have := Int.mul_ne_zero x x
    omega

theorem spanBlind (blind : ∀ u, O u → dot r u = 0) (hv : Span O v) : dot r v = 0 := by
  induction hv with
  | zero => simp [dot]
  | add u w c hu _ ih =>
    have e := blind u hu
    simp only [dot] at e ih ⊢
    grind

theorem pythagoras (h : dot r v = 0) :
    energy (diff r v) = energy r + energy v := by
  simp only [energy,dot,diff] at *; grind

theorem noReduction (blind : ∀ u, O u → dot r u = 0) (hv : Span O v) :
    energy r ≤ energy (diff r v) := by
  rw [pythagoras r v (spanBlind r v O blind hv)]
  have := nonnegative v
  omega

theorem exactFit : energy (diff r r) = 0 := by simp [energy,dot,diff]
theorem newFeature : Span (fun u => O u ∨ u = r) r := by
  simpa using Span.add (O := fun u => O u ∨ u = r) r (0,0) 1 (Or.inr rfl) .zero

theorem strictGain (h : r ≠ (0,0)) (blind : ∀ u, O u → dot r u = 0) :
    ∃ u, Span (fun z => O z ∨ z = r) u ∧
      ∀ w, Span O w → energy (diff r u) < energy (diff r w) := by
  refine ⟨r,newFeature r O,fun w hw => ?_⟩
  rw [exactFit]
  exact Int.lt_of_lt_of_le (positive r h) (noReduction r w O blind hw)

theorem witness : dot (0,3) (2,0) = 0 ∧ energy (diff (0,3) (2,0)) = 13 ∧
    energy (diff (0,3) (0,3)) = 0 := ⟨rfl,rfl,rfl⟩
end Bongard

namespace Seal9
-- A checked derivation is conditional, not a proof of its premise.
def Sound (V : Prop → Prop → Prop) := ∀ A B, V A B → A → B
def Faithful (P F : Prop) := P ↔ F
def deduct (A B : Prop) := A → B

variable {P F C : Prop}
theorem deductSound : Sound deduct := fun _ _ proof => proof
theorem transfer (hp : P) (hf : Faithful P F) (d : deduct F C) : C := d (hf.mp hp)
theorem wrongImpliesGap (hp : P) (d : deduct F C) (bad : ¬ C) : ¬ Faithful P F :=
  fun hf => bad (transfer hp hf d)

theorem soundRefutesFalsePremise {V : Prop → Prop → Prop} (hs : Sound V)
    (accepted : V F C) (bad : ¬ C) : ¬ F := fun f => bad (hs F C accepted f)

theorem shiftedBound (b k x : Nat) : deduct (x ≤ b) (x+k ≤ b+k) :=
  fun h => Nat.add_le_add_right h k

-- Translation reverses the bound. The rule fires at b, but its conclusion fails at actual.
theorem corruptedAcceptance (b k actual : Nat) (h : b < actual) :
    (∀ x : Nat, deduct (x ≤ b) (x+k ≤ b+k)) ∧
    (∃ x : Nat, x ≤ b ∧ x+k ≤ b+k) ∧
    b ≤ actual ∧ ¬ (actual+k ≤ b+k) ∧ ¬ Faithful (b ≤ actual) (actual ≤ b) := by
  have bad : ¬ (actual+k ≤ b+k) := Nat.not_le_of_gt (Nat.add_lt_add_right h k)
  exact ⟨shiftedBound b k, ⟨b, Nat.le_refl b, shiftedBound b k b (Nat.le_refl b)⟩,
    Nat.le_of_lt h, bad, wrongImpliesGap (Nat.le_of_lt h) (shiftedBound b k actual) bad⟩

theorem mistranslation :
    (∀ x : Nat, deduct (x ≤ 2) (x+1 ≤ 3)) ∧ (∃ x : Nat, x ≤ 2 ∧ x+1 ≤ 3) ∧
    2 ≤ (4 : Nat) ∧ ¬ (4+1 ≤ 3) ∧ ¬ Faithful (2 ≤ 4) (4 ≤ 2) :=
  corruptedAcceptance 2 1 4 (by decide)

theorem noGuarantee :
    ¬ (∀ V : Prop → Prop → Prop, Sound V → ∀ A B D : Nat → Prop,
      (∃ x, B x) → (∀ x, V (B x) (D x)) → ∀ x, A x → Faithful (A x) (B x)) := by
  intro claimed
  obtain ⟨rule, ⟨y, sat, _⟩, intended, _, gap⟩ := mistranslation
  exact gap (claimed deduct deductSound (fun x => 2 ≤ x) (fun x => x ≤ 2)
    (fun x => x+1 ≤ 3) ⟨y, sat⟩ rule 4 intended)
end Seal9
