import VerifiedChain64

/-!
# Thin Zero-Float CLI Harness Over Machine-Checked Lean 4.37.1 64-Layer Checkers

Every authoritative acceptance decision in `main` is computed directly by the
soundness-proved functions in `VerifiedChain64`:
- `VerifiedChain64.execCheckIQCChain64` / `execCheckIQCChain` (`execCheckIQCChain64_sound`)
- `VerifiedChain64.execCheckZonotopeHull` (`execCheckZonotopeHull_sound`)

Zero `Float` types, zero proof escapes, zero custom axioms.
-/

open VerifiedChain64

private def parseInts (s : String) : Option (Array Int) := do
  let toks := s.splitOn " "
  let mut out : Array Int := #[]
  for tok in toks do
    let t := tok.trimAscii.toString
    if t != "" then
      let v ← t.toInt?
      out := out.push v
  return out

private def sliceArray (arr : Array Int) (off len : Nat) : Array Int :=
  Id.run do
    let mut out : Array Int := Array.mkEmpty len
    for i in [:len] do
      out := out.push (arr.getD (off + i) 0)
    return out

/-- Failure-only diagnostic helper invoked ONLY after `execCheckIQCChain` rejects. -/
private def diagnoseIQCFailure (L d m : Nat) (Q αn βn sD cholS minMargin : Int)
    (P_arr A_arr B_arr C_arr Λ_arr M_arr Lchol_arr : Array (Array Int))
    (ρ_arr : Array Int) : String := Id.run do
  if !(Q > 0 && sD > 0 && cholS > 0 && minMargin >= 0) then
    return "{\"ok\":false,\"code\":\"INVALID_SCALE_PARAMS\"}"
  let N := d + m
  let s2 := cholS * cholS
  for l in [:L] do
    let Pin := P_arr.getD l #[]
    let Pout := P_arr.getD (l + 1) #[]
    let A := A_arr.getD l #[]
    let B := B_arr.getD l #[]
    let C := C_arr.getD l #[]
    let Lam := Λ_arr.getD l #[]
    let Mf := M_arr.getD l #[]
    let Lc := Lchol_arr.getD l #[]
    let rho := ρ_arr.getD l 0
    if !execCheckSym d Pin then
      return s!"\{\"ok\":false,\"code\":\"P_IN_NOT_SYMMETRIC\",\"layer\":{l}}"
    if !execCheckSym d Pout then
      return s!"\{\"ok\":false,\"code\":\"P_OUT_NOT_SYMMETRIC\",\"layer\":{l}}"
    if !execCheckNonnegVec m Lam then
      return s!"\{\"ok\":false,\"code\":\"NEGATIVE_SECTOR_MULTIPLIER\",\"layer\":{l}}"
    for i in [:N] do
      for j in [:N] do
        let got := matGet Mf N i j
        let want := scaledIqcEntry d m Q αn βn sD Pin Pout A B C Lam rho i j
        if got != want then
          return s!"\{\"ok\":false,\"code\":\"DISSIP_MATRIX_MISMATCH\",\"layer\":{l},\"row\":{i},\"col\":{j}}"
    if !execCheckSym N Mf then
      return s!"\{\"ok\":false,\"code\":\"DISSIP_MATRIX_NOT_SYMMETRIC\",\"layer\":{l}}"
    for i in [:N] do
      let diagE := s2 * matGet Mf N i i -
        sumUpToInt (fun k => matGet Lc N i k * matGet Lc N i k) N
      let offSum := sumUpToInt (fun j =>
        if i == j then 0
        else ((s2 * matGet Mf N i j -
          sumUpToInt (fun k => matGet Lc N i k * matGet Lc N j k) N).natAbs : Int)) N
      let margin := diagE - offSum
      if margin < minMargin then
        return s!"\{\"ok\":false,\"code\":\"CHOLESKY_SOS_MARGIN_FAILED\",\"layer\":{l},\"row\":{i},\"margin\":{margin},\"required\":{minMargin}}"
  return "{\"ok\":false,\"code\":\"IQC_CHAIN_CHECK_FAILED\"}"

/-- Subcommand `iqc <cert.txt>`:
Format (whitespace-separated arbitrary-precision signed integers):
Header (9 ints): `L d m Q alphaNum betaNum sectorDen cholS minMargin`
Then:
- `(L + 1)` flattened `d × d` matrices `P_0 .. P_L`
- `L` flattened `d × d` matrices `A_0 .. A_{L-1}`
- `L` flattened `d × m` matrices `B_0 .. B_{L-1}`
- `L` flattened `m × d` matrices `C_0 .. C_{L-1}`
- `L` vectors of length `m`: `Λ_0 .. Λ_{L-1}`
- `L` scalars `ρ_0 .. ρ_{L-1}`
- `L` flattened `(d+m) × (d+m)` matrices `M_0 .. M_{L-1}` (cross-checked against `scaledIqcEntry`!)
- `L` flattened `(d+m) × (d+m)` Cholesky factors `Lchol_0 .. Lchol_{L-1}` -/
private def runIQC (args : List String) : IO UInt32 := do
  let [certPath] := args
    | do
      IO.println "{\"ok\":false,\"code\":\"BAD_ARGS\"}"
      return 2
  let text ← IO.FS.readFile certPath
  let cleaned := text.replace "\n" " " |>.replace "\r" " " |>.replace "\t" " "
  let some ints := parseInts cleaned
    | do
      IO.println "{\"ok\":false,\"code\":\"PARSE_ERROR\"}"
      return 2
  if ints.size < 9 then
    IO.println "{\"ok\":false,\"code\":\"TRUNCATED_HEADER\"}"
    return 1
  let L_int := ints.getD 0 0
  let d_int := ints.getD 1 0
  let m_int := ints.getD 2 0
  let Q := ints.getD 3 0
  let αn := ints.getD 4 0
  let βn := ints.getD 5 0
  let sD := ints.getD 6 0
  let cholS := ints.getD 7 0
  let minMargin := ints.getD 8 0
  if L_int <= 0 || d_int <= 0 || m_int <= 0 then
    IO.println "{\"ok\":false,\"code\":\"INVALID_DIMS\"}"
    return 1
  let L := L_int.toNat
  let d := d_int.toNat
  let m := m_int.toNat
  let N := d + m
  let expected := 9 + (L + 1) * d * d + L * (d * d + d * m + m * d + m + 1 + 2 * N * N)
  if ints.size != expected then
    IO.println s!"\{\"ok\":false,\"code\":\"SIZE_MISMATCH\",\"got\":{ints.size},\"expected\":{expected}}"
    return 1

  let mut off := 9
  let mut P_arr : Array (Array Int) := Array.mkEmpty (L + 1)
  for _ in [:L + 1] do
    P_arr := P_arr.push (sliceArray ints off (d * d))
    off := off + d * d
  let mut A_arr : Array (Array Int) := Array.mkEmpty L
  for _ in [:L] do
    A_arr := A_arr.push (sliceArray ints off (d * d))
    off := off + d * d
  let mut B_arr : Array (Array Int) := Array.mkEmpty L
  for _ in [:L] do
    B_arr := B_arr.push (sliceArray ints off (d * m))
    off := off + d * m
  let mut C_arr : Array (Array Int) := Array.mkEmpty L
  for _ in [:L] do
    C_arr := C_arr.push (sliceArray ints off (m * d))
    off := off + m * d
  let mut Λ_arr : Array (Array Int) := Array.mkEmpty L
  for _ in [:L] do
    Λ_arr := Λ_arr.push (sliceArray ints off m)
    off := off + m
  let ρ_arr := sliceArray ints off L
  off := off + L
  let mut M_arr : Array (Array Int) := Array.mkEmpty L
  for _ in [:L] do
    M_arr := M_arr.push (sliceArray ints off (N * N))
    off := off + N * N
  let mut Lchol_arr : Array (Array Int) := Array.mkEmpty L
  for _ in [:L] do
    Lchol_arr := Lchol_arr.push (sliceArray ints off (N * N))
    off := off + N * N

  -- Authoritative verified gate (`VerifiedChain64.execCheckIQCChain64_sound`)
  let ok : Bool :=
    if L == 64 then
      execCheckIQCChain64 d m Q αn βn sD cholS minMargin P_arr A_arr B_arr C_arr Λ_arr M_arr Lchol_arr ρ_arr
    else
      execCheckIQCChain L d m Q αn βn sD cholS minMargin P_arr A_arr B_arr C_arr Λ_arr M_arr Lchol_arr ρ_arr

  if !ok then
    IO.println (diagnoseIQCFailure L d m Q αn βn sD cholS minMargin P_arr A_arr B_arr C_arr Λ_arr M_arr Lchol_arr ρ_arr)
    return 1

  let mut allContractive : Bool := true
  let mut maxRhoAbs : Int := 0
  for l in [:L] do
    let r := ρ_arr.getD l 0
    let ra : Int := if r < 0 then -r else r
    if ra > maxRhoAbs then maxRhoAbs := ra
    if r * r > Q * Q then allContractive := false

  IO.println s!"\{\"ok\":true,\"code\":\"OK\",\"layers\":{L},\"d\":{d},\"m\":{m},\"Q\":{Q},\"cholS\":{cholS},\"min_margin\":{minMargin},\"max_rho_scaled\":{maxRhoAbs},\"all_contractive_le_1\":{allContractive}}"
  return 0

/-- Subcommand `zonotope <hull.txt>`:
Format (whitespace-separated signed ints):
Header (3 ints): `d k Q`
Then: `h` (`d` ints), `c` (`d` ints), `G` (`d * k` ints), `rad` (`d` ints). -/
private def runZonotope (args : List String) : IO UInt32 := do
  let [hullPath] := args
    | do
      IO.println "{\"ok\":false,\"code\":\"BAD_ARGS\"}"
      return 2
  let text ← IO.FS.readFile hullPath
  let cleaned := text.replace "\n" " " |>.replace "\r" " " |>.replace "\t" " "
  let some ints := parseInts cleaned
    | do
      IO.println "{\"ok\":false,\"code\":\"PARSE_ERROR\"}"
      return 2
  if ints.size < 3 then
    IO.println "{\"ok\":false,\"code\":\"TRUNCATED_HEADER\"}"
    return 1
  let d_int := ints.getD 0 0
  let k_int := ints.getD 1 0
  let Q := ints.getD 2 0
  if d_int <= 0 || k_int < 0 || Q <= 0 then
    IO.println "{\"ok\":false,\"code\":\"INVALID_PARAMS\"}"
    return 1
  let d := d_int.toNat
  let k := k_int.toNat
  let expected := 3 + d + d + d * k + d
  if ints.size != expected then
    IO.println s!"\{\"ok\":false,\"code\":\"SIZE_MISMATCH\",\"got\":{ints.size},\"expected\":{expected}}"
    return 1
  let h := sliceArray ints 3 d
  let c := sliceArray ints (3 + d) d
  let G := sliceArray ints (3 + 2 * d) (d * k)
  let rad := sliceArray ints (3 + 2 * d + d * k) d

  -- Authoritative verified gate (`VerifiedChain64.execCheckZonotopeHull_sound`)
  let ok := execCheckZonotopeHull d k h c G rad
  if !ok then
    IO.println s!"\{\"ok\":false,\"code\":\"ZONOTOPE_ESCAPE_DETECTED\",\"d\":{d},\"k\":{k}}"
    return 1
  IO.println s!"\{\"ok\":true,\"code\":\"OK\",\"d\":{d},\"k\":{k},\"Q\":{Q}}"
  return 0

def main (args : List String) : IO UInt32 := do
  match args with
  | "iqc" :: rest => runIQC rest
  | "zonotope" :: rest => runZonotope rest
  | _ =>
    IO.println "{\"ok\":false,\"code\":\"UNKNOWN_SUBCOMMAND\"}"
    return 2
