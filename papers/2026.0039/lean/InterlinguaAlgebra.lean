import Std
namespace Interlingua
inductive Mode where
  | count | percent | both | either | unlessEvent | each | common
inductive Op where
  | lt | le | gt | ge
structure IR where
  mode : Mode
  op : Op
  n : Fin 6
inductive Token where
  | left | mode (m : Mode) | op (o : Op) | num (n : Fin 6) | right
open Token
def encode (a : IR) := [left, mode a.mode, op a.op, num a.n, right]
def parse : List Token → Option IR
  | [left, mode m, op o, num n, right] => some ⟨m,o,n⟩
  | _ => none
def step : Nat → Token → Nat
  | 0, left => 1
  | 1, mode _ => 2
  | 2, op _ => 3
  | 3, num _ => 4
  | 4, right => 5
  | _, _ => 6
theorem dead (xs : List Token) : xs.foldl step 6 = 6 := by
  induction xs with
  | nil => rfl
  | cons t ts ih => cases t <;> exact ih

theorem dfa_soundness (xs : List Token) (h : xs.foldl step 0 = 5) :
    ∃ a, parse xs = some a ∧ encode a = xs := by
  cases xs <;> simp at h
  rename_i t xs
  cases t <;> try simp [step, dead] at h
  cases xs <;> simp at h
  rename_i t xs
  cases t <;> try simp [step, dead] at h
  cases xs <;> simp at h
  rename_i t xs
  cases t <;> try simp [step, dead] at h
  cases xs <;> simp at h
  rename_i t xs
  cases t <;> try simp [step, dead] at h
  cases xs <;> simp at h
  rename_i t xs
  cases t <;> try simp [step, dead] at h
  cases xs with
  | nil => exact ⟨_, rfl, rfl⟩
  | cons t ts => cases t <;> try simp [step, dead] at h

structure World where
  x : Int
  event : Bool
  link : Fin 2 → Fin 2 → Prop

def holds (a : IR) (w : World) : Prop :=
  let k : Int := (a.n.val + 1 : Nat)
  let t := match a.mode with | .percent => 2*k | _ => k
  let b := match a.op with
    | .lt => w.x < t
    | .le => w.x ≤ t
    | .gt => w.x > t
    | .ge => w.x ≥ t
  match a.mode with
  | .both => b ∧ w.event
  | .either => b ∨ w.event
  | .unlessEvent => b ∧ ¬w.event
  | .each => b ∧ ∀ i, ∃ j, w.link i j
  | .common => b ∧ ∃ j, ∀ i, w.link i j
  | _ => b

theorem countermodel_separates_inequivalent_ir (a b : IR) (D : List World)
    (h : ¬ ∀ w ∈ D, holds a w ↔ holds b w) :
    ∃ w ∈ D, holds a w ≠ holds b w := by
  apply Classical.byContradiction
  intro no
  apply h
  intro w hw
  have eq : holds a w = holds b w := Classical.byContradiction fun ne => no ⟨w,hw,ne⟩
  exact iff_of_eq eq

inductive Surface where
  | en (m : Mode) (o : Op) (n : Fin 6)
  | zh (n : Fin 6) (o : Op) (m : Mode)
def readView : Surface → IR
  | .en m o n | .zh n o m => ⟨m,o,n⟩
def render (zh : Bool) (a : IR) :=
  if zh then Surface.zh a.n a.op a.mode else Surface.en a.mode a.op a.n
def blind (zh : Bool) (state : List Nat × IR) := (parse (encode state.2)).map (render zh)

theorem blind_context_noninterference (zh : Bool) (p q : List Nat) (a b : IR)
    (h : encode a = encode b) : blind zh (p,a) = blind zh (q,b) := by
  simp only [blind, h]

theorem multilingual_invariance (a b : IR) (h : encode a = encode b) (w : World) :
    holds (readView (render false a)) w ↔ holds (readView (render true b)) w := by
  have e := congrArg parse h
  change some a = some b at e
  cases Option.some.inj e
  rfl
end Interlingua
