# Source from the challenge directory after harness/common.sh. Only the FA baseline uses this.
# Pin the official source distribution (including CUTLASS). No change to Python site-packages.
flash_attention_setup() {
    local cache="$1" archive="$1/flash_attn-2.8.3.post2.tar.gz"
    local sha=d0f9f0b08a986cdeadbffcf5ec8b3a8f514366c68ad1853d3ab061bc83cc340b
    local url=https://files.pythonhosted.org/packages/6c/b1/b77625e3d11260d2bd6a4fc249a4be9a3da97ff848e2222e810c4f0e0211/flash_attn-2.8.3.post2.tar.gz
    mkdir -p "$cache" || return 1
    if [[ ! -s "$archive" ]]; then
        curl --fail --location --retry 3 --connect-timeout 15 "$url" -o "$archive.part" || return 1
        mv "$archive.part" "$archive" || return 1
    fi
    echo "$sha  $archive" | sha256sum --check --status || {
        echo "FlashAttention source checksum mismatch: $archive" >&2
        return 1
    }
    if [[ ! -f "$cache/flash_attn-2.8.3.post2/.unpacked" ]]; then
        tar --no-same-owner -xzf "$archive" -C "$cache" || return 1
        touch "$cache/flash_attn-2.8.3.post2/.unpacked"
    fi
}

flash_attention_flags() {
    local cache="${XDG_CACHE_HOME:-$HOME/.cache}/leetgpu"
    local root="$cache/flash_attn-2.8.3.post2/csrc" torch_info torch_dir abi key objdir src obj
    flash_attention_setup "$cache" || return 1
    torch_info=$(python3 -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent); print(int(torch._C._GLIBCXX_USE_CXX11_ABI)); print(torch.__version__)') || return 1
    torch_dir=$(head -n 1 <<< "$torch_info")
    abi=$(sed -n '2p' <<< "$torch_info")
    local includes=(-std=c++17 "-D_GLIBCXX_USE_CXX11_ABI=$abi" "-I$root/flash_attn" "-I$root/flash_attn/src"
                    "-I$root/cutlass/include" "-I$torch_dir/include")
    local flags=(-O3 -arch=sm_80 --use_fast_math --expt-relaxed-constexpr --expt-extended-lambda
                 -DFLASHATTENTION_DISABLE_DROPOUT -DFLASHATTENTION_DISABLE_ALIBI -DFLASHATTENTION_DISABLE_SOFTCAP
                 -DFLASHATTENTION_DISABLE_UNEVEN_K -DFLASHATTENTION_DISABLE_LOCAL)
    key=$(printf '%s\n' "$torch_info" "$(nvcc --version)" "${includes[@]}" "${flags[@]}" | sha256sum | cut -c1-16)
    objdir="build/flash-attn-2.8.3.post2-$key"
    mkdir -p "$objdir" || return 1
    FLASH_FLAGS=("${includes[@]}")
    for src in flash_fwd_hdim128_fp16_sm80 flash_fwd_split_hdim128_fp16_sm80; do
        obj="$objdir/$src.o"
        if [[ ! -s "$obj" || "$root/flash_attn/src/$src.cu" -nt "$obj" ]]; then
            echo "Compiling FlashAttention 2.8.3.post2: $src" >&2
            nvcc "${includes[@]}" "${flags[@]}" -c "$root/flash_attn/src/$src.cu" -o "$obj.tmp.$$" || return 1
            mv "$obj.tmp.$$" "$obj" || return 1
        fi
        FLASH_FLAGS+=("$obj")
    done
    FLASH_FLAGS+=("-L$torch_dir/lib" -Xlinker -rpath -Xlinker "$torch_dir/lib" -lc10_cuda -lc10 -ltorch_cpu)
}
