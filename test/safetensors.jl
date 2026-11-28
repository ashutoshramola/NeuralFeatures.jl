function _write_safetensors(path, header, payload=UInt8[]; header_len=nothing, alignment=1)
    bytes = header isa AbstractString ? codeunits(header) : header
    padding = mod(-8 - length(bytes), alignment)
    declared_len = isnothing(header_len) ? length(bytes) + padding : header_len
    open(path, "w") do io
        write(io, htol(UInt64(declared_len)))
        write(io, bytes)
        write(io, fill(0x20, padding))
        write(io, payload)
    end
    return path
end

_safetensors_bytes(values) = collect(reinterpret(UInt8, values))

function _safetensors_entry(name, dtype, shape, offsets)
    return "\"$name\":{\"dtype\":\"$dtype\",\"shape\":[$shape],\"data_offsets\":[$offsets]}"
end

# Put the fixture in its own frame so no file or tensor local survives into cleanup.
@noinline function _run_safetensors_fixture(f, dir)
    f(dir)
    return nothing
end

function _with_safetensors_dir(f)
    mktempdir() do dir
        try
            _run_safetensors_fixture(f, dir)
        finally
            GC.gc()
        end
    end
    return nothing
end

function _safetensors_error(f, ::Type{E}) where {E<:Exception}
    try
        f()
    catch err
        err isa E || rethrow()
        return err
    end
    error("expected $E")
end

@noinline _safetensors_open_view(sfmod, path, name) =
    sfmod.view_tensor(sfmod.load_safetensors(path), name)

function _safetensors_backing(array)
    while parent(array) !== array
        array = parent(array)
    end
    return array
end

@testset "SafeTensors" begin
    sfmod = NeuralFeatures.SafeTensors

    @testset "Mixed dtypes, scalars, and empty spans" begin
        _with_safetensors_dir() do dir
            # The header deliberately lists tensors out of data-offset order.
            header = "{\n\t" * join([
                _safetensors_entry("end_empty", "F32", "0,4", "25,25"),
                _safetensors_entry("single", "F32", "", "16,20"),
                "\"__metadata__\": {\"format\": \"pt\", \"origin\": \"fixture\"}",
                _safetensors_entry("double", "F64", "1", "0,8"),
                _safetensors_entry("counter", "I64", "", "8,16"),
                _safetensors_entry("empty", "F32", "0,4", "16,16"),
                _safetensors_entry("half", "F16", "2", "20,24"),
                "\"byte\":{\"data_offsets\":[24,25],\"shape\":[1],\"dtype\":\"U8\"}",
            ], ",\r\n") * "\n}   "
            payload = vcat(_safetensors_bytes(Float64[-3.25]), _safetensors_bytes(Int64[-17]),
                           _safetensors_bytes(Float32[1.75]), _safetensors_bytes(Float16[0.5, -2]),
                           UInt8[0xa5])
            path = _write_safetensors(joinpath(dir, "mixed.safetensors"), header, payload; alignment=8)
            sf = @inferred sfmod.load_safetensors(path)
            @test sf.path == path
            @test sf.data_start == length(sf.buffer) - length(payload) + 1
            @test (sf.data_start - 1) % 8 == 0
            expected_names = ["end_empty", "single", "double", "counter", "empty", "half", "byte"]
            @test sfmod.tensor_names(sf) == expected_names
            empty!(sfmod.tensor_names(sf))
            @test sfmod.tensor_names(sf) == expected_names
            expected_metadata = Dict("format" => "pt", "origin" => "fixture")
            @test sfmod.metadata(sf) == expected_metadata
            empty!(sfmod.metadata(sf))
            @test sfmod.metadata(sf) == expected_metadata

            for (name, dtype, value) in (("counter", :I64, Int64(-17)), ("single", :F32, 1.75f0))
                desc = @inferred sfmod.tensor_info(sf, name)
                @test desc.name == name
                @test desc.dtype == dtype
                @test desc.eltype == typeof(value)
                @test desc.shape === ()
                @test desc.julia_shape === ()
                copied = sfmod.read_tensor(sf, name)
                mapped = sfmod.view_tensor(sf, name)
                @test copied isa Array{typeof(value),0}
                @test mapped isa sfmod.MappedTensor{typeof(value),0}
                @test copied[] === mapped[] === value
                @test _safetensors_backing(mapped) === sf.buffer
            end

            for name in ("empty", "end_empty")
                desc = sfmod.tensor_info(sf, name)
                @test desc.shape === (0, 4)
                @test desc.julia_shape === (4, 0)
                copied = sfmod.read_tensor(sf, name)
                mapped = sfmod.view_tensor(sf, name)
                @test copied isa Matrix{Float32}
                @test mapped isa sfmod.MappedTensor{Float32,2}
                @test isempty(copied) && isempty(mapped)
                @test size(copied) == size(mapped) == (4, 0)
                @test _safetensors_backing(mapped) === sf.buffer
            end

            for (name, values) in (("double", Float64[-3.25]), ("half", Float16[0.5, -2]), ("byte", UInt8[0xa5]))
                @test sfmod.read_tensor(sf, name) isa typeof(values)
                @test sfmod.read_tensor(sf, name) == sfmod.view_tensor(sf, name) == values
            end

            err = _safetensors_error(sfmod.SafeTensorsError) do
                sfmod.tensor_info(sf, "missing")
            end
            @test err.reason == :missing_tensor
            @test err.tensor == "missing"
        end
    end

    @testset "Layout and mapping lifetime" begin
        _with_safetensors_dir() do dir
            batch, channels, height, width = 2, 3, 2, 4
            values = Float32.(1:(batch * channels * height * width))
            payload = _safetensors_bytes(values)
            header = "{" * _safetensors_entry("layout", "F32", "$batch,$channels,$height,$width",
                                             "0,$(length(payload))") * "}"
            path = _write_safetensors(joinpath(dir, "layout.safetensors"), header, payload; alignment=4)
            mapped = _safetensors_open_view(sfmod, path, "layout")
            GC.gc()
            sf = sfmod.load_safetensors(path)
            copied = sfmod.read_tensor(sf, "layout")
            desc = sfmod.tensor_info(sf, SubString("[layout]", 2, 7))
            @test desc.data_offsets === (0, length(payload))
            @test desc.shape === (batch, channels, height, width)
            @test copied isa Array{Float32,4}
            @test mapped isa sfmod.MappedTensor{Float32,4}
            @test size(mapped) == (width, height, channels, batch)
            @test axes(mapped) == axes(copied)
            @test strides(mapped) == strides(copied) == (1, 4, 8, 24)
            @test Base.IndexStyle(typeof(mapped)) == Base.IndexStyle(typeof(parent(mapped)))
            @test Base.elsize(mapped) == Base.elsize(typeof(mapped)) == 4
            @test _safetensors_backing(mapped) === mapped.buffer
            for b in 1:batch, c in 1:channels, y in 1:height, x in 1:width
                idx = ((b - 1) * channels * height + (c - 1) * height + y - 1) * width + x
                @test mapped[x, y, c, b] === copied[x, y, c, b] === values[idx]
            end
            @test mapped[CartesianIndex(1, 1, 1, 1)] === 1.0f0
            @test_throws Base.CanonicalIndexError setindex!(mapped, 99.0f0, 1, 1, 1, 1)
            copied[1] = 99.0f0
            @test mapped[1] === 1.0f0
        end
    end

    @testset "Unaligned data" begin
        _with_safetensors_dir() do dir
            values = Float32[1.25, -0.5]
            header = "{" * _safetensors_entry("prefix", "U8", "1", "0,1") * "," *
                     _safetensors_entry("unaligned", "F32", "2", "1,9") * "}"
            path = _write_safetensors(joinpath(dir, "unaligned.safetensors"), header,
                                      vcat(UInt8[0x11], _safetensors_bytes(values)); alignment=4)
            sf = sfmod.load_safetensors(path)
            GC.@preserve sf begin
                @test UInt(pointer(sf.buffer, sf.data_start + 1)) % 4 == 1
            end
            @test _safetensors_backing(sfmod.view_tensor(sf, "prefix")) === sf.buffer
            mapped = sfmod.view_tensor(sf, "unaligned")
            @test mapped isa sfmod.MappedTensor{Float32,1}
            @test parent(mapped) isa Vector{Float32}
            @test sfmod.read_tensor(sf, "unaligned") == mapped == values
            @test isempty(sfmod.metadata(sf))
        end
    end

    @testset "Unicode and JSON escapes" begin
        _with_safetensors_dir() do dir
            entry = _safetensors_entry("é-\\u00e9-\\uD83D\\uDE80", "U8", "1", "0,1")
            escapes = join(string('\\', char) for char in ('"', '\\', '/', 'b', 'f', 'n', 'r', 't'))
            header = "{$entry,\"__metadata__\":{\"\\uD83D\\uDE80\":\"café\",\"escapes\":\"$escapes\"}}"
            sf = sfmod.load_safetensors(_write_safetensors(joinpath(dir, "unicode.safetensors"), header, UInt8[0x99]))
            @test sfmod.tensor_names(sf) == ["é-é-🚀"]
            @test sfmod.read_tensor(sf, "é-é-🚀") == UInt8[0x99]
            @test sfmod.metadata(sf) == Dict("🚀" => "café", "escapes" => "\"\\/\b\f\n\r\t")
        end
    end

    @testset "Maximum supported rank" begin
        _with_safetensors_dir() do dir
            dims = ntuple(_ -> 1, 16)
            header = "{" * _safetensors_entry("rank16", "U8", join(dims, ","), "0,1") * "}"
            path = _write_safetensors(joinpath(dir, "rank16.safetensors"), header, UInt8[0x80])
            sf = sfmod.load_safetensors(path)
            copied = sfmod.read_tensor(sf, "rank16")
            mapped = sfmod.view_tensor(sf, "rank16")
            @test copied isa Array{UInt8,16}
            @test size(copied) == size(mapped) == dims
            @test copied[dims...] === mapped[dims...] === 0x80
        end
    end

    @testset "Malformed inputs" begin
        _with_safetensors_dir() do dir
            short = joinpath(dir, "short.safetensors")
            write(short, zeros(UInt8, 7))
            cases = [
                (:truncated_file, short),
                (:invalid_header_size, _write_safetensors(joinpath(dir, "zero"), ""; header_len=0)),
                (:invalid_header_size, _write_safetensors(joinpath(dir, "oversize"), "{}"; header_len=100_000_001)),
                (:truncated_header, _write_safetensors(joinpath(dir, "truncated"), "{}"; header_len=3)),
            ]
            for (expected, path) in cases
                err = _safetensors_error(() -> sfmod.load_safetensors(path), sfmod.SafeTensorsError)
                @test err.reason == expected
            end

            entry = _safetensors_entry("a", "U8", "1", "0,1")
            malformed = [
                (:invalid_utf8, UInt8[0x7b, 0x22, 0xff, 0x22, 0x7d], 0),
                (:invalid_json, "{\"__metadata__\":{\"x\":\"\x01\"}}", 0),
                (:invalid_json, "[]", 0),
                (:invalid_json, " {}", 0),
                (:invalid_json, "{\"__metadata__\":[\"x\"]}", 0),
                (:invalid_json, "{\"__metadata__\":{\"x\":1}}", 0),
                (:invalid_escape, "{\"\\q\":{}}", 0),
                (:invalid_escape, "{\"\\u123z\":{}}", 0),
                (:invalid_escape, "{\"\\uD800\":{}}", 0),
                (:invalid_escape, "{\"\\uDC00\":{}}", 0),
                (:invalid_escape, "{\"\\uD800\\u0041\":{}}", 0),
                (:duplicate_key, "{$entry," * _safetensors_entry("\\u0061", "U8", "1", "0,1") * "}", 1),
                (:duplicate_key, "{\"__metadata__\":{},\"\\u005f_metadata__\":{}}", 0),
                (:duplicate_key, "{\"__metadata__\":{\"a\":\"1\",\"\\u0061\":\"2\"}}", 0),
                (:duplicate_key, "{\"a\":{\"dtype\":\"U8\",\"d\\u0074ype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1),
                (:invalid_integer, "{" * _safetensors_entry("a", "U8", "01", "0,1") * "}", 1),
                (:invalid_integer, "{" * _safetensors_entry("a", "U8", "-1", "0,1") * "}", 1),
                (:invalid_integer, "{" * _safetensors_entry("a", "U8", "+1", "0,1") * "}", 1),
                (:invalid_integer, "{" * _safetensors_entry("a", "U8", "1.0", "0,1") * "}", 1),
                (:invalid_integer, "{" * _safetensors_entry("a", "U8", "1", "0,1e0") * "}", 1),
                (:invalid_integer, "{" * _safetensors_entry("a", "U8", "9223372036854775808", "0,1") * "}", 1),
                (:invalid_json, "{" * _safetensors_entry("a", "U8", "1,", "0,1") * "}", 1),
                (:invalid_json, "{$entry,}", 1),
                (:invalid_descriptor, "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1],\"extra\":1}}", 1),
                (:invalid_descriptor, "{\"a\":{\"dtype\":\"U8\",\"shape\":[1]}}", 1),
                (:rank_limit_exceeded, "{" * _safetensors_entry("a", "U8", join(fill(1, 17), ","), "0,1") * "}", 1),
                (:unsupported_dtype, "{" * _safetensors_entry("a", "BF16", "1", "0,2") * "}", 2),
                (:unsupported_dtype, "{" * _safetensors_entry("a", "I32", "1", "0,4") * "}", 4),
                (:integer_overflow, "{" * _safetensors_entry("a", "U8", "$(typemax(Int)),2", "0,0") * "}", 0),
                (:integer_overflow, "{" * _safetensors_entry("a", "F32", "$(typemax(Int))", "0,0") * "}", 0),
                (:invalid_offsets, "{" * _safetensors_entry("a", "U8", "1", "1,0") * "}", 1),
                (:invalid_offsets, "{" * _safetensors_entry("a", "U8", "1", "1,2") * "}", 1),
                (:invalid_offsets, "{" * _safetensors_entry("a", "U8", "1", "0,1,2") * "}", 1),
                (:byte_length_mismatch, "{" * _safetensors_entry("a", "F32", "1", "0,1") * "}", 1),
                (:data_gap, "{" * _safetensors_entry("a", "U8", "1", "1,2") * "}", 2),
                (:data_overlap, "{$entry," * _safetensors_entry("b", "U8", "1", "0,1") * "}", 1),
                (:data_overlap, "{" * _safetensors_entry("a", "U8", "2", "0,2") * "," *
                                _safetensors_entry("empty", "U8", "0", "1,1") * "}", 2),
                (:trailing_data, "{$entry}", 2),
                (:invalid_header_padding, "{} \t", 0),
                (:invalid_header_padding, "{}\x00", 0),
            ]
            for (i, (expected, header, payload_len)) in enumerate(malformed)
                @testset "$i $expected" begin
                    path = _write_safetensors(joinpath(dir, "bad-$i"), header, zeros(UInt8, payload_len))
                    err = _safetensors_error(() -> sfmod.load_safetensors(path), sfmod.SafeTensorsError)
                    @test err.reason == expected
                    @test occursin(string(expected), sprint(showerror, err))
                    if expected == :byte_length_mismatch
                        @test err.tensor == "a"
                        @test err.offset == 9 + ncodeunits(header)
                        @test occursin("for tensor \"a\"", sprint(showerror, err))
                    end
                end
            end
        end
    end
end
