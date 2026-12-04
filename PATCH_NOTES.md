# Compatibility update notes

This working branch targets HomotopyContinuation.jl 2.x.

## Changes made

- Declared the polynomial variables and parameters explicitly when building the linkage system.
- Updated monodromy result access to the public `parameters(result)` and `solutions(result)` accessors.
- Updated the symmetry action to return a tuple of transformed solution vectors, as required by the current `GroupActions` API.
- Replaced the legacy `CoreTracker` / `coretracker` / `current_x` path with the current `Tracker` and parameter-homotopy API for the linkage tracing routine.
- Removed the custom `StaticPolynomials` homotopy adapter, which only implemented the pre-2.x HomotopyContinuation interface and was used only by the old tracker.
- Removed the stale machine-generated `Manifest.toml` and added package compatibility bounds, tests, and a GitHub Actions CI workflow.
- Fixed dispatch in the `animate` wrapper so it calls this package's own `animate` methods rather than `Makie.animate`.

## Validation status

The source and TOML files have been inspected and statically checked. **Julia tests have not been executed in this environment because no Julia runtime is available here.** The added GitHub Actions workflow is intended to perform the actual package-load and test checks after these changes are pushed.

The visualization implementation still uses older Makie scene APIs. The numerical HomotopyContinuation migration is the focus of this patch; the animation API should be checked in CI or on a machine with Julia and a graphical backend before treating the whole package as fully verified.
