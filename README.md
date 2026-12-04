# FourBarLinkages

Four-bar linkage synthesis using [HomotopyContinuation.jl](https://github.com/JuliaHomotopyContinuation/HomotopyContinuation.jl).

This branch updates the package to the HomotopyContinuation.jl 2.x API. The old
machine-generated `Manifest.toml` is intentionally not committed: package
consumers should resolve dependencies for their own Julia installation.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/DanielMorera23/FourBarLinkages.jl")
```

## Usage

```julia
using FourBarLinkages

# coupler points in isotropic coordinates
coupler_points = [complex(0.8961867,-0.09802917),
        complex(1.2156535, -1.18749100),
        complex(1.5151435, -0.85449808),
        complex(1.6754775,  -0.48768058),
        complex(1.7138690,-0.30099232),
        complex(1.7215236,0.03269953),
        complex(1.6642029, 0.33241088),
        complex(1.4984171, 0.74435576),
        complex(1.3011834,  0.92153806)]

# You can compute a generic solution and store it in a file with the following line:
#       compute_generic_solutions(; filename=data/four_bar_start_solutions.jld2)

# compute four bar linkages for the couple points from the stored results
fourbars = four_bars(coupler_points)

# pick a fourbar
F = fourbars[3]
# let's animate this with Makie
animate(F, coupler_points)
# create endless loop (interrupt to stop)
animate(F, coupler_points; loop=true)
# save animation and hide axis
animate(F, coupler_points; filename="four-bar.gif", show_axis=true)
```\n\n