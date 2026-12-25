# Our checkpoint reader against SafeTensors.jl. A file stores its last dimension fastest. We return
# the dimensions reversed, so that memory order is kept. SafeTensors.jl keeps their order instead.

function st_write(path, header, payload=UInt8[]; header_len=ncodeunits(header))
    open(path, "w") do io
        write(io, htol(UInt64(header_len)), header, payload)
    end
    return path
end

st_entry(name, dtype, shape, start, stop) =
    "\"$name\":{\"dtype\":\"$dtype\",\"shape\":[$(join(shape, ","))],\"data_offsets\":[$start,$stop]}"

bits(x) = collect(reinterpret(UInt8, vec(collect(x))))
reversed(x) = permutedims(x, ndims(x):-1:1)

function same_tensor(ours, theirs)
    return eltype(ours) == eltype(theirs) && size(ours) == reverse(size(theirs)) && bits(ours) == bits(reversed(theirs))
end

# Both readers on one file: `nothing` where a reader refuses it, else tensors and metadata by name.
function read_ours(path)
    file = try
        Reader.load_safetensors(path)
    catch err
        err isa Reader.SafeTensorsError || rethrow()
        return nothing
    end
    return Dict(name => Reader.read_tensor(file, name) for name in Reader.tensor_names(file)), Reader.metadata(file)
end

function read_theirs(path)
    try
        file = SafeTensors.deserialize(path; mmap=false)
        return Dict{String,Any}(name => collect(tensor) for (name, tensor) in file), something(file.metadata, Dict{String,String}())
    catch
        return nothing
    end
end

function same_file(ours, theirs)
    (tensors, meta), (their_tensors, their_meta) = ours, theirs
    return meta == their_meta && keys(tensors) == keys(their_tensors) &&
           all(same_tensor(tensors[name], their_tensors[name]) for name in keys(tensors))
end

function with_directory(f)
    mktempdir() do dir
        f(dir)
        GC.gc()  # Windows cannot delete a file that is still mapped.
    end
    return nothing
end

# Any bit pattern, so floats include NaN payloads, infinities, subnormals and -0.0.
random_tensor(rng, T, dims) = collect(reshape(reinterpret(T, rand(rng, UInt8, sizeof(T) * prod(dims))), dims))

# Change, insert or remove one byte of a valid header and compare the readers.
function damaged_files(dir, rng, n)
    entries = (st_entry("a", "F32", (2, 1), 0, 8), st_entry("b", "U8", (3,), 10, 13), st_entry("c", "F16", (), 8, 10))
    header = "{" * join(entries, ",") * ",\"__metadata__\":{\"k\":\"v\"}}  "
    payload = rand(rng, UInt8, 13)
    counts = Dict(:both => 0, :neither => 0, :only_ours => 0, :only_theirs => 0, :different => 0)
    for i in 1:n
        bytes, at = Vector{UInt8}(header), rand(rng, 1:ncodeunits(header))
        byte = rand(rng, codeunits("0123456789{}[]:,\"\\ -+.eEabcktuU\n\t\0\xff"))
        action = rand(rng, 1:3)
        action == 1 ? (bytes[at] = byte) : action == 2 ? insert!(bytes, at, byte) : deleteat!(bytes, at)
        file = st_write(joinpath(dir, "damaged-$i"), String(copy(bytes)), payload)
        ours, theirs = read_ours(file), read_theirs(file)
        outcome = ours === nothing ? (theirs === nothing ? :neither : :only_theirs) :
                  theirs === nothing ? :only_ours : same_file(ours, theirs) ? :both : :different
        counts[outcome] += 1
        outcome in (:only_ours, :different) && @error "The readers disagree on this header" outcome String(bytes)
    end
    return (; counts...)
end

const DTYPES = (("F16", Float16), ("F32", Float32), ("F64", Float64), ("I64", Int64), ("U8", UInt8))

@testset "Checkpoint reader against SafeTensors.jl" begin
    @testset "Files written by SafeTensors.jl" begin
        with_directory() do dir
            rng = Xoshiro(10)
            shapes = ((1,), (7,), (2, 3), (3, 1, 4), (2, 3, 4, 5), (0,), (0, 4), (3, 0, 2))
            data = Dict{String,AbstractArray}("$code $dims" => random_tensor(rng, T, dims) for (code, T) in DTYPES for dims in shapes)
            data["special"] = Float32[NaN, -NaN, Inf, -Inf, 0, -0.0, floatmin(Float32) / 2, floatmax(Float32)]
            data["rank 16"] = random_tensor(rng, UInt8, ntuple(i -> i == 9 ? 2 : 1, 16))
            data["scalar"] = fill(0x2a)  # SafeTensors.jl writes only one-byte scalars.
            for i in 1:1500
                data["layers.$i.weight"] = random_tensor(rng, Float32, (rand(rng, 0:4), rand(rng, 1:4)))
            end
            info = Dict("format" => "pt", "quote \" and é" => "line\nbreak \\ 🚀")
            path = joinpath(dir, "written.safetensors")
            SafeTensors.serialize(path, data, info; mmap=false)

            file = Reader.load_safetensors(path)
            @test Set(Reader.tensor_names(file)) == keys(data)
            @test Reader.metadata(file) == info
            @test same_file(read_ours(path), read_theirs(path))
            for (name, value) in data
                @test same_tensor(Reader.read_tensor(file, name), value)
                @test same_tensor(Reader.view_tensor(file, name), value)
                @test Reader.tensor_info(file, name).shape == size(value)
            end

            empty = joinpath(dir, "empty.safetensors")
            SafeTensors.serialize(empty, Dict{String,AbstractArray}(), nothing; mmap=false)
            @test same_file(read_ours(empty), read_theirs(empty))
        end
    end

    @testset "Files written by hand" begin
        with_directory() do dir
            # Scalars, empty tensors, unaligned data, and a header that is not in offset order.
            rng = Xoshiro(11)
            entries, payload = String[], UInt8[]
            for dims in ((), (3,), (0, 2), (2, 3, 4)), (code, T) in DTYPES
                bytes = rand(rng, UInt8, sizeof(T) * prod(dims))
                push!(entries, st_entry("$code $dims", code, dims, length(payload), length(payload) + length(bytes)))
                append!(payload, bytes)
            end
            for (i, separator) in enumerate((",", " ,\n\t"))
                header = "{" * join(shuffle(rng, entries), separator) * ",\"__metadata__\":{\"\\u00e9\\ud83d\\ude80\":\"\\/\"}}" * " "^i
                path = st_write(joinpath(dir, "hand-$i"), header, payload)
                ours, theirs = read_ours(path), read_theirs(path)
                @test length(ours[1]) == length(entries)
                @test same_file(ours, theirs)
                @test ours[1]["F64 ()"] isa Array{Float64,0}
            end

            # The dimension order against a payload that counts its bytes.
            path = st_write(joinpath(dir, "order"), "{" * st_entry("a", "U8", (2, 3, 4), 0, 24) * "}", UInt8.(0:23))
            ours, theirs = read_ours(path)[1]["a"], read_theirs(path)[1]["a"]
            @test all(ours[k, j, i] == theirs[i, j, k] == 12(i - 1) + 4(j - 1) + k - 1 for i in 1:2, j in 1:3, k in 1:4)
            @test !same_tensor(permutedims(ours, (2, 1, 3)), theirs)
            flipped = copy(ours)
            flipped[5] ⊻= 0x01
            @test !same_tensor(flipped, theirs)
        end
    end

    @testset "Files we reject" begin
        with_directory() do dir
            a = st_entry("a", "U8", (1,), 0, 1)
            one(dtype, shape, start, stop) = "{" * st_entry("a", dtype, shape, start, stop) * "}"
            cases = [  # reason, header, payload length
                (:invalid_utf8, "{\"__metadata__\":{\"\xff\":\"\"}}", 0),
                (:invalid_json, "[]", 0),
                (:invalid_json, " {}", 0),
                (:invalid_json, "{$a,}", 1),
                (:invalid_json, "{$a", 1),
                (:invalid_json, "{$(replace(a, "[1]" => "[1,]"))}", 1),
                (:invalid_json, "{\"__metadata__\":{\"x\":1}}", 0),
                (:invalid_json, "{\"__metadata__\":{\"x\":\"\x01\"}}", 0),
                (:invalid_json, "{\"__metadata__\":null}", 0),
                (:invalid_escape, "{\"__metadata__\":{\"\\q\":\"\"}}", 0),
                (:invalid_escape, "{\"__metadata__\":{\"\\uD800\":\"\"}}", 0),
                (:invalid_escape, "{\"__metadata__\":{\"\\uDC00\":\"\"}}", 0),
                (:duplicate_key, "{$a,$a}", 1),
                (:duplicate_key, "{\"__metadata__\":{},\"__metadata__\":{}}", 0),
                (:duplicate_key, "{\"__metadata__\":{\"x\":\"1\",\"x\":\"2\"}}", 0),
                (:duplicate_key, "{$(replace(a, "\"shape\"" => "\"dtype\":\"U8\",\"shape\""))}", 1),
                (:invalid_integer, one("U8", ("01",), 0, 1), 1),
                (:invalid_integer, one("U8", ("-1",), 0, 1), 1),
                (:invalid_integer, one("U8", ("1.0",), 0, 1), 1),
                (:invalid_integer, one("U8", ("1e0",), 0, 1), 1),
                (:invalid_integer, one("U8", ("9223372036854775808",), 0, 1), 1),
                (:invalid_descriptor, "{\"a\":1}", 0),
                (:invalid_descriptor, "{\"a\":{\"dtype\":\"U8\",\"shape\":[1]}}", 1),
                (:invalid_descriptor, "{$(replace(a, "\"shape\"" => "\"extra\":1,\"shape\""))}", 1),
                (:rank_limit_exceeded, one("U8", fill(1, 17), 0, 1), 1),
                (:unsupported_dtype, one("F128", (1,), 0, 16), 16),
                (:unsupported_dtype, one("BOOL", (1,), 0, 1), 1),
                (:unsupported_dtype, one("I32", (1,), 0, 4), 4),
                (:unsupported_dtype, one("BF16", (1,), 0, 2), 2),
                (:integer_overflow, one("U8", (typemax(Int), 4), 0, 0), 0),
                (:invalid_offsets, one("U8", (1,), 1, 0), 1),
                (:invalid_offsets, one("U8", (1,), 0, "1,2"), 1),
                (:invalid_offsets, one("U8", (2,), 0, 2), 1),
                (:byte_length_mismatch, one("F32", (1,), 0, 1), 1),
                (:data_gap, one("U8", (1,), 1, 2), 2),
                (:data_overlap, "{$a," * st_entry("b", "U8", (1,), 0, 1) * "}", 1),
                (:trailing_data, "{$a}", 2),
                (:invalid_header_padding, "{}\t", 0),
                (:invalid_header_padding, "{}\0", 0),
                (:invalid_header_padding, "{}{}", 0),
            ]
            files = [(reason, header, st_write(joinpath(dir, "bad-$i"), header, zeros(UInt8, n)))
                     for (i, (reason, header, n)) in enumerate(cases)]
            short = joinpath(dir, "short")
            write(short, zeros(UInt8, 7))
            push!(files, (:truncated_file, "(7 bytes)", short),
                  (:invalid_header_size, "(empty header)", st_write(joinpath(dir, "zero"), "")),
                  (:invalid_header_size, "(header over 100 MB)", st_write(joinpath(dir, "large"), "{}"; header_len=100_000_001)),
                  (:truncated_header, "(header past the end)", st_write(joinpath(dir, "truncated"), "{}"; header_len=3)))
            println("\nFiles we reject, and whether SafeTensors.jl does")
            for (reason, header, path) in files
                err = try
                    Reader.load_safetensors(path)
                catch err
                    err
                end
                @test err isa Reader.SafeTensorsError && err.reason == reason
                # SafeTensors.jl's answer is only reported. Being stricter than it is deliberate.
                println("  ", rpad(reason, 24), read_theirs(path) === nothing ? "rejects  " : "ACCEPTS  ", first(escape_string(header), 90))
            end
        end
    end

    @testset "Damaged files" begin
        # Whatever we still accept after random damage, SafeTensors.jl must read the same way.
        with_directory() do dir
            counts = damaged_files(dir, Xoshiro(12), 400)
            println("\nDamaged files: ", counts)
            @test counts.different == 0
            @test counts.only_ours == 0
            @test counts.both > 0 && counts.neither > 0
        end
    end
end
