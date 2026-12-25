# Compares the package's own CPU operators and checkpoint reader with NNlib, SpecialFunctions
# and SafeTensors.jl. This is a separate project, so none of them is a dependency of the package.
using NNlib
using NeuralFeatures
using Random
using SpecialFunctions: erf
using Test
import SafeTensors

const NF = NeuralFeatures
const Reader = NeuralFeatures.SafeTensors

# Tolerances. Every reference is computed in Float64, so the error is all ours. With the unit
# roundoff U = 2^-24, a Float32 sum of n products, in any order and with or without fused
# multiply-adds, is off by at most γ(n) = nU / (1 - nU) times the sum of the absolute products
# (Higham, Accuracy and Stability of Numerical Algorithms, chapter 3). Applied to the roundings
# each operator makes, element by element:
# - Convolution and average pooling: γ(taps + 2), times the operator applied to absolute values.
# - Max pooling and nearest sampling only copy an input, so they must be exact.
# - Interpolation: a coordinate on an axis of n pixels takes three roundings, so it is off by
#   3Un pixels at most. The slope per pixel is at most 2max|x| (linear) or 6max|x| (cubic, a = -3/4).
#   Rounding the weights and the weighted sum adds 12U or 305U times max|x|.
# - Softmax: scores up to A with an error δ give exp a relative error of expm1(δ + 4UA) + 2U,
#   once in the numerator and once in the sum. The sum and the divisions add their own roundings.
# - Layer norm: the mean is off by e = γ(d + 1)mean|x|. That shifts every entry by e / σ and
#   changes σ² by e² besides its own rounding.
# - erf is evaluated in Float64 and rounded once. gelu = x/2 * (1 + erf(x/√2)) keeps an absolute
#   error of 3U|x|, because 1 + erf cancels for negative x.
# None of these numbers was fitted to a result. The summary printed at the end gives the largest
# error seen as a fraction of its tolerance.
const U = 2.0^-24
const TINY = 2.0^-148  # rounding of a subnormal result
γ(n) = n * U / (1 - n * U)

f64(x) = Float64.(x)

# Largest error as a fraction of its tolerance. Agreement is at most 1.
function misfit(out, ref, tol)
    size(out) == size(ref) || return Inf
    worst = 0.0
    for (a, b, t) in zip(out, ref, tol isa Number ? Iterators.repeated(tol) : tol)
        e = abs(Float64(a) - b)
        e == 0 || (worst = max(worst, isnan(e) ? Inf : e / t))
    end
    return worst
end

const SUMMARY = Dict{String,Tuple{Int,Float64}}()

function agrees(op, out, (ref, tol); case...)
    worst = misfit(out, ref, tol)
    n, w = get(SUMMARY, op, (0, 0.0))
    SUMMARY[op] = (n + 1, max(w, worst))
    worst <= 1 || @error "$op differs from its reference" worst values(case)
    return worst <= 1
end

@testset "Differential tests" begin
    include("operators.jl")
    include("safetensors.jl")
    println("\nLargest error as a fraction of its tolerance (comparisons). \"slow\" is our own Float64 reference.")
    for op in sort!(collect(keys(SUMMARY)))
        n, worst = SUMMARY[op]
        println("  ", rpad(op, 34), rpad(round(worst; sigdigits=2), 9), "(", n, ")")
    end
end
