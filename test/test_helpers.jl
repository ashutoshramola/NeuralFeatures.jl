if !@isdefined(_SKIPPED_SUITES)
    const _SKIPPED_SUITES = Tuple{String,String}[]
end

if !@isdefined(_record_skip!)
    function _record_skip!(suite::AbstractString, reason::AbstractString)
        if get(ENV, "NEURALFEATURES_REQUIRE_ORACLE", "0") == "1"
            throw(ErrorException("Required suite '$suite' was skipped: $reason"))
        end
        push!(_SKIPPED_SUITES, (String(suite), String(reason)))
        @warn "Skipping $suite: $reason"
        return nothing
    end
end

if !@isdefined(_report_skipped_suites)
    function _report_skipped_suites()
        if !isempty(_SKIPPED_SUITES)
            lines = join(["  - $suite: $reason" for (suite, reason) in _SKIPPED_SUITES], "\n")
            @warn "$(length(_SKIPPED_SUITES)) test suite(s) skipped during this run:\n$lines"
        end
        return nothing
    end
end
