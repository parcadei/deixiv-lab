import Std
import BF16Exact
import SchurScale
import CholeskySOS
import BlockDiagZeroBleed
import VerifiedExec

/-!
# Thin Zero-Float CLI Harness Over Verified Lean 4.37.1 Executable Checkers

Every authoritative acceptance decision in `main` is computed directly by the
machine-checked soundness-proved functions in `VerifiedExec`:
- `VerifiedExec.execCheckSchur` (proved sound by `execCheckSchur_sound`)
- `VerifiedExec.execComputeBlockBound` (proved sound by `execComputeBlockBound_sound`)
- `VerifiedExec.execCheckCholesky` (proved sound by `execCheckCholesky_sound`)
- `VerifiedExec.execCheckBlockDiag4` (proved sound by `execCheckBlockDiag4_sound`)

TCB for Tier-2 binary execution: Lean 4.37.1 kernel + Lean 4.37.1 compiler/runtime +
little-endian binary I/O deserialization in this CLI wrapper.
-/

open BF16Exact
open SchurScale
open CholeskySOS
open BlockDiagZeroBleed
open VerifiedExec

private def readU64LE (b : ByteArray) (idx : Nat) : Nat :=
  let off := idx * 8
  (b.get! off).toNat +
  (b.get! (off + 1)).toNat * 256 +
  (b.get! (off + 2)).toNat * 65536 +
  (b.get! (off + 3)).toNat * 16777216 +
  (b.get! (off + 4)).toNat * 4294967296 +
  (b.get! (off + 5)).toNat * 1099511627776 +
  (b.get! (off + 6)).toNat * 281474976710656 +
  (b.get! (off + 7)).toNat * 72057594037927936

private def readI64LE (b : ByteArray) (idx : Nat) : Int :=
  let u := readU64LE b idx
  if u < 9223372036854775808 then
    (u : Int)
  else
    (u : Int) - 18446744073709551616

/-- Failure-only diagnostic classifier for `schur` (invoked ONLY after `execCheckSchur.ok = false`). -/
private def diagnoseSchurFailure (raw : ByteArray) (rows cols eBase : Nat)
    (uVec vVec : Array Nat) (R C : Nat) : String := Id.run do
  for i in [:rows] do
    if uVec.getD i 0 == 0 then
      return s!"\{\"ok\":false,\"code\":\"NONPOSITIVE_U\",\"index\":{i}}"
  for j in [:cols] do
    if vVec.getD j 0 == 0 then
      return s!"\{\"ok\":false,\"code\":\"NONPOSITIVE_V\",\"index\":{j}}"
  let mut colSums : Array Nat := Array.replicate cols 0
  for i in [:rows] do
    let ui := uVec.getD i 0
    let mut rowSum : Nat := 0
    for j in [:cols] do
      let u16 := readU16LE raw (i * cols + j)
      if !rawIsFinite u16 then
        return s!"\{\"ok\":false,\"code\":\"NON_FINITE_BF16\",\"row\":{i},\"col\":{j},\"raw16\":{u16}}"
      if !rawFitsFloor eBase u16 then
        let e := (u16 / 128) % 256
        if e == 0 then
          return s!"\{\"ok\":false,\"code\":\"BELOW_EBASE_SUBNORMAL\",\"row\":{i},\"col\":{j},\"raw16\":{u16}}"
        else
          return s!"\{\"ok\":false,\"code\":\"BELOW_EBASE\",\"row\":{i},\"col\":{j},\"raw16\":{u16},\"exp\":{e},\"e_base\":{eBase}}"
      let mag := rawLocalAbs eBase u16
      rowSum := rowSum + mag * vVec.getD j 0
      colSums := colSums.setIfInBounds j (colSums.getD j 0 + mag * ui)
    if rowSum > R * ui then
      return s!"\{\"ok\":false,\"code\":\"ROW_BOUND_EXCEEDED\",\"row\":{i},\"row_sum\":{rowSum},\"limit\":{R * ui}}"
  for j in [:cols] do
    let vj := vVec.getD j 0
    let csum := colSums.getD j 0
    if csum > C * vj then
      return s!"\{\"ok\":false,\"code\":\"COL_BOUND_EXCEEDED\",\"col\":{j},\"col_sum\":{csum},\"limit\":{C * vj}}"
  return "{\"ok\":false,\"code\":\"SCHUR_CHECK_FAILED\"}"

/-- Check `schur <raw.bin> <rows> <cols> <eBase> <u.bin> <v.bin> <R> <C>` via `VerifiedExec.execCheckSchur`. -/
private def runSchur (args : List String) : IO UInt32 := do
  let [rawPath, rowsS, colsS, eBaseS, uPath, vPath, rS, cS] := args
    | do
      IO.println "{\"ok\":false,\"code\":\"BAD_ARGS\"}"
      return 2
  let some rows := rowsS.toNat? | return 2
  let some cols := colsS.toNat? | return 2
  let some eBase := eBaseS.toNat? | return 2
  let some R := rS.toNat? | return 2
  let some C := cS.toNat? | return 2
  if eBase < 1 || rows == 0 || cols == 0 then
    IO.println "{\"ok\":false,\"code\":\"INVALID_PARAMS\"}"
    return 1
  let raw ← IO.FS.readBinFile rawPath
  let uBytes ← IO.FS.readBinFile uPath
  let vBytes ← IO.FS.readBinFile vPath
  if raw.size != rows * cols * 2 || uBytes.size != rows * 8 || vBytes.size != cols * 8 then
    IO.println "{\"ok\":false,\"code\":\"SIZE_MISMATCH\"}"
    return 1
  let mut uVec : Array Nat := Array.mkEmpty rows
  for i in [:rows] do
    uVec := uVec.push (readU64LE uBytes i)
  let mut vVec : Array Nat := Array.mkEmpty cols
  for j in [:cols] do
    vVec := vVec.push (readU64LE vBytes j)

  -- Authoritative verified gate (`VerifiedExec.execCheckSchur_sound`)
  let res := execCheckSchur raw rows cols eBase uVec vVec R C
  if !res.ok then
    IO.println (diagnoseSchurFailure raw rows cols eBase uVec vVec R C)
    return 1

  IO.println s!"\{\"ok\":true,\"code\":\"OK\",\"rows\":{rows},\"cols\":{cols},\"e_base\":{eBase},\"R\":{R},\"C\":{C},\"max_row_ratio\":{res.maxRowRatio},\"max_col_ratio\":{res.maxColRatio},\"total_entries\":{rows * cols}}"
  return 0

/-- Partitioned block-norm extractor & verifier via `VerifiedExec.execComputeBlockBound`. -/
private def runSchurBlocks (args : List String) : IO UInt32 := do
  let [rawPath, rowsS, colsS, eBaseS, brS, bcS, outPath] := args
    | do
      IO.println "{\"ok\":false,\"code\":\"BAD_ARGS\"}"
      return 2
  let some rows := rowsS.toNat? | return 2
  let some cols := colsS.toNat? | return 2
  let some eBase := eBaseS.toNat? | return 2
  let some br := brS.toNat? | return 2
  let some bc := bcS.toNat? | return 2
  if eBase < 1 || br == 0 || bc == 0 || rows % br != 0 || cols % bc != 0 then
    IO.println "{\"ok\":false,\"code\":\"INVALID_BLOCK_PARAMS\"}"
    return 1
  let raw ← IO.FS.readBinFile rawPath
  if raw.size != rows * cols * 2 then
    IO.println "{\"ok\":false,\"code\":\"SIZE_MISMATCH\"}"
    return 1
  let P := rows / br
  let Q := cols / bc
  let mut grid : Array (Array Nat) := Array.mkEmpty P
  for a in [:P] do
    let mut rowB : Array Nat := Array.mkEmpty Q
    for b in [:Q] do
      -- Authoritative verified block bound (`VerifiedExec.execComputeBlockBound_sound`)
      match execComputeBlockBound raw cols eBase a b br bc with
      | none =>
        IO.println s!"\{\"ok\":false,\"code\":\"BLOCK_ENTRY_INVALID\",\"block_row\":{a},\"block_col\":{b}}"
        return 1
      | some bBound =>
        rowB := rowB.push bBound
    grid := grid.push rowB
  let mut lines : Array String := Array.mkEmpty P
  for a in [:P] do
    let rowStr := String.intercalate "," ((grid[a]!.toList).map toString)
    lines := lines.push s!"[{rowStr}]"
  let body := String.intercalate ",\n" lines.toList
  let json := s!"\{\"P\":{P},\"Q\":{Q},\"br\":{br},\"bc\":{bc},\"e_base\":{eBase},\"B\":[\n{body}\n]}\n"
  IO.FS.writeFile outPath json
  IO.println s!"\{\"ok\":true,\"code\":\"OK\",\"P\":{P},\"Q\":{Q},\"br\":{br},\"bc\":{bc},\"blocks_verified\":{P * Q},\"total_entries\":{rows * cols}}"
  return 0

/-- Failure-only diagnostic classifier for `cholesky` (invoked ONLY after `execCheckCholesky = false`). -/
private def diagnoseCholeskyFailure (G L : Array Int) (n S : Nat)
    (epsNum : Array Nat) (epsDen muMin : Nat) : String := Id.run do
  for i in [:n] do
    for j in [:n] do
      if G.getD (i * n + j) 0 != G.getD (j * n + i) 0 then
        return s!"\{\"ok\":false,\"code\":\"ASYMMETRIC_G\",\"row\":{i},\"col\":{j}}"
  let denInt : Int := (epsDen : Int)
  for i in [:n] do
    let rDiag := execCholeskyResidual G L n S i i
    let offAbs := sumUpToNat (fun j => if i == j then 0 else (execCholeskyResidual G L n S i j).natAbs) n
    let lhs : Int := ((muMin + offAbs : Nat) : Int) * denInt + ((S * S * epsNum.getD i 0 : Nat) : Int)
    let rhs : Int := rDiag * denInt
    if lhs > rhs then
      let slack : Int := rDiag * denInt - (offAbs : Int) * denInt - ((S * S * epsNum.getD i 0 : Nat) : Int)
      return s!"\{\"ok\":false,\"code\":\"CHOLESKY_MARGIN_FAILED\",\"row\":{i},\"lhs\":{lhs},\"rhs\":{rhs},\"slack_num\":{slack}}"
  return "{\"ok\":false,\"code\":\"CHOLESKY_CHECK_FAILED\"}"

/-- Compute minimum certified integer slack across rows for reporting after `execCheckCholesky = true`. -/
private def computeMinCholeskySlack (G L : Array Int) (n S : Nat)
    (epsNum : Array Nat) (epsDen : Nat) : Int := Id.run do
  let denInt : Int := (epsDen : Int)
  let mut minSlack : Option Int := none
  for i in [:n] do
    let rDiag := execCholeskyResidual G L n S i i
    let offAbs := sumUpToNat (fun j => if i == j then 0 else (execCholeskyResidual G L n S i j).natAbs) n
    let slack : Int := rDiag * denInt - (offAbs : Int) * denInt - ((S * S * epsNum.getD i 0 : Nat) : Int)
    match minSlack with
    | none => minSlack := some slack
    | some prev => if slack < prev then minSlack := some slack
  return minSlack.getD 0

/-- Check `cholesky <G.bin> <L.bin> <n> <S> <eps_num.bin> <eps_den> <mu_min>` via `VerifiedExec.execCheckCholesky`. -/
private def runCholesky (args : List String) : IO UInt32 := do
  let [gPath, lPath, nS, sS, epsPath, denS, muS] := args
    | do
      IO.println "{\"ok\":false,\"code\":\"BAD_ARGS\"}"
      return 2
  let some n := nS.toNat? | return 2
  let some S := sS.toNat? | return 2
  let some epsDen := denS.toNat? | return 2
  let some muMin := muS.toNat? | return 2
  if n == 0 || S == 0 || epsDen == 0 || muMin == 0 then
    IO.println "{\"ok\":false,\"code\":\"INVALID_PARAMS\"}"
    return 1
  let gBytes ← IO.FS.readBinFile gPath
  let lBytes ← IO.FS.readBinFile lPath
  let epsBytes ← IO.FS.readBinFile epsPath
  if gBytes.size != n * n * 8 || lBytes.size != n * n * 8 || epsBytes.size != n * 8 then
    IO.println "{\"ok\":false,\"code\":\"SIZE_MISMATCH\"}"
    return 1
  let mut G : Array Int := Array.mkEmpty (n * n)
  let mut L : Array Int := Array.mkEmpty (n * n)
  for idx in [:n * n] do
    G := G.push (readI64LE gBytes idx)
    L := L.push (readI64LE lBytes idx)
  let mut epsNum : Array Nat := Array.mkEmpty n
  for i in [:n] do
    epsNum := epsNum.push (readU64LE epsBytes i)

  -- Authoritative verified gate (`VerifiedExec.execCheckCholesky_sound`)
  if !execCheckCholesky G L n S epsNum epsDen muMin then
    IO.println (diagnoseCholeskyFailure G L n S epsNum epsDen muMin)
    return 1

  let minSlack := computeMinCholeskySlack G L n S epsNum epsDen
  IO.println s!"\{\"ok\":true,\"code\":\"OK\",\"n\":{n},\"S\":{S},\"eps_den\":{epsDen},\"mu_min\":{muMin},\"min_slack_num\":{minSlack}}"
  return 0

/-- Failure-only diagnostic classifier for `blockdiag4` (invoked ONLY after `execCheckBlockDiag4 = false`). -/
private def diagnoseBlockDiag4Failure (raw : ByteArray) (d : Nat) : String := Id.run do
  let b := d / 4
  for i in [:d] do
    let bi := uniformBlock4 b i
    for j in [:d] do
      let u16 := readU16LE raw (i * d + j)
      if !rawIsFinite u16 then
        return s!"\{\"ok\":false,\"code\":\"NON_FINITE_BF16\",\"row\":{i},\"col\":{j},\"raw16\":{u16}}"
      if bi != uniformBlock4 b j && u16 % 32768 != 0 then
        return s!"\{\"ok\":false,\"code\":\"OFFDIAG_NONZERO_BLEED\",\"row\":{i},\"col\":{j},\"raw16\":{u16}}"
  return "{\"ok\":false,\"code\":\"BLOCKDIAG4_CHECK_FAILED\"}"

/-- Count `+0.0` vs `-0.0` off-diagonal entries for reporting after `execCheckBlockDiag4 = true`. -/
private def countBlockDiag4Zeros (raw : ByteArray) (d : Nat) : Nat × Nat × Nat := Id.run do
  let b := d / 4
  let mut diagCount : Nat := 0
  let mut posZero : Nat := 0
  let mut negZero : Nat := 0
  for i in [:d] do
    let bi := uniformBlock4 b i
    for j in [:d] do
      if bi == uniformBlock4 b j then
        diagCount := diagCount + 1
      else
        if readU16LE raw (i * d + j) == 0 then
          posZero := posZero + 1
        else
          negZero := negZero + 1
  return (diagCount, posZero, negZero)

/-- Check `blockdiag4 <raw.bin> <d>` via `VerifiedExec.execCheckBlockDiag4`. -/
private def runBlockDiag4 (args : List String) : IO UInt32 := do
  let [rawPath, dS] := args
    | do
      IO.println "{\"ok\":false,\"code\":\"BAD_ARGS\"}"
      return 2
  let some d := dS.toNat? | return 2
  if d == 0 || d % 4 != 0 then
    IO.println "{\"ok\":false,\"code\":\"INVALID_DIM\"}"
    return 1
  let raw ← IO.FS.readBinFile rawPath
  if raw.size != d * d * 2 then
    IO.println "{\"ok\":false,\"code\":\"SIZE_MISMATCH\"}"
    return 1

  -- Authoritative verified gate (`VerifiedExec.execCheckBlockDiag4_sound`)
  if !execCheckBlockDiag4 raw d then
    IO.println (diagnoseBlockDiag4Failure raw d)
    return 1

  let (diagCount, posZero, negZero) := countBlockDiag4Zeros raw d
  IO.println s!"\{\"ok\":true,\"code\":\"OK\",\"d\":{d},\"block_width\":{d / 4},\"diag_entries\":{diagCount},\"offdiag_pos_zero\":{posZero},\"offdiag_neg_zero\":{negZero},\"offdiag_total\":{posZero + negZero}}"
  return 0

def main (args : List String) : IO UInt32 := do
  match args with
  | "schur" :: rest => runSchur rest
  | "schur-blocks" :: rest => runSchurBlocks rest
  | "cholesky" :: rest => runCholesky rest
  | "blockdiag4" :: rest => runBlockDiag4 rest
  | _ =>
    IO.println "{\"ok\":false,\"code\":\"UNKNOWN_SUBCOMMAND\"}"
    return 2
