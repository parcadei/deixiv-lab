import Init
set_option warningAsError true
namespace Doorway

inductive F4 where
  | TRUE | FALSE | GAP | GLUT
  deriving DecidableEq
open F4

def evidence : Bool → Bool → F4
  | true, false => TRUE
  | false, true => FALSE
  | false, false => GAP
  | true, true => GLUT

def commit : F4 → Option Bool
  | TRUE => some true
  | FALSE => some false
  | _ => none

def cross (a b : F4) : F4 := if a = b then a else GAP

variable {W : Type} (p q : W → Bool) (w : W)

def door (answer : Option Bool) : F4 :=
  match answer with
  | none => GAP
  | some x => evidence (p w == x) (q w == x)

theorem ambiguous (_h : p ≠ q) : door p q w none = GAP := rfl

theorem noSilentCommit : commit (door p q w none) = none := rfl

theorem distinct (h : p w ≠ q w) : p ≠ q := fun e => h (congrFun e w)

theorem resolvesFirst (h : p w ≠ q w) : door p q w (some (p w)) = TRUE := by
  unfold door
  cases hp : p w <;> cases hq : q w <;> simp_all [evidence]

theorem resolvesSecond (h : p w ≠ q w) : door p q w (some (q w)) = FALSE := by
  unfold door
  cases hp : p w <;> cases hq : q w <;> simp_all [evidence]

theorem exhaustive (h : p w ≠ q w) (x : Bool) :
    door p q w (some x) = TRUE ∨ door p q w (some x) = FALSE := by
  unfold door
  cases hp : p w <;> cases hq : q w <;> cases x <;> simp_all [evidence]

theorem exclusive (x : Option Bool) :
    ¬ (door p q w x = TRUE ∧ door p q w x = FALSE) := by
  rintro ⟨a,b⟩
  exact F4.noConfusion (a.symm.trans b)

theorem bothMatch (h : p w = q w) : door p q w (some (p w)) = GLUT := by
  simp [door, h, evidence]

theorem neitherMatch (h : p w = q w) : door p q w (some (!p w)) = GAP := by
  simp [door, h, evidence]

theorem glutAbstains : commit GLUT = none := rfl

theorem disagreement {a b : F4} (h : a ≠ b) : cross a b = GAP := by simp [cross, h]

theorem agreement (a : F4) : cross a a = a := by simp [cross]

theorem crossSafe {a b : F4} (h : a ≠ b) : commit (cross a b) = none := by
  rw [disagreement h]
  rfl
end Doorway
