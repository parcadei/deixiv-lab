import Lake
open Lake DSL

package CatalystFarkasCertProofs where
  leanOptions := #[
    ⟨`warningAsError, true⟩
  ]

@[default_target]
lean_lib CatalystFarkasCertProofs where
  roots := #[`CatalystFarkasCertProofs]
