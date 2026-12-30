#!/bin/sh
# Installs SpareCore engine for this user on macOS (Apple Silicon) or Linux. It builds the engine here, from the source,
# for this computer: no sudo, nothing outside its own folder, the sparecore command and one PATH line.
#
#   curl -fsSL https://raw.githubusercontent.com/AvichalKhanna/sparecore/ports/install.sh | sh
#
# Set before running, all optional:
#   SPARECORE_DIR     the folder to install into (default ~/.sparecore)
#   SPARECORE_BIN     the folder the sparecore command goes into (default ~/.local/bin)
#   SPARECORE_BRANCH  the branch to build (default ports)
#   SPARECORE_REPO    where to get the source (default this GitHub repository; a folder works too)
#   SPARECORE_MAKE    make's options instead of the ones chosen here, such as "VK=1" or "CUDA=1 VK=1"
#   SPARECORE_CHECK   1: also try the engine on small models before installing it (a few minutes)
# Everything is inside main, so a download cut short runs nothing.

main() {
    set -eu
    say "SpareCore engine installer"
    # an exit the installer did not choose (set -e: a step failed without a message) says so, and where
    step="checking this computer"
    trap 'finish $?' EXIT
    repo=${SPARECORE_REPO:-https://github.com/AvichalKhanna/sparecore.git}
    branch=${SPARECORE_BRANCH:-ports}   # main gets the Mac and Linux installer once a Mac has built this
    dir=${SPARECORE_DIR:-$HOME/.sparecore}
    bin=${SPARECORE_BIN:-$HOME/.local/bin}
    dir=${dir%/}
    case $dir in
        /*) ;;
        *) dir=$(pwd)/$dir ;;
    esac
    case $dir$bin in
        *"'"*) stop "the folder names must not hold a ' (quote mark)." ;;
    esac
    [ "$dir" != "$HOME" ] && [ "$dir" != / ] || stop "SPARECORE_DIR must be a folder of its own, not $dir."

    # --- can this computer build and run it?
    os=$(uname -s)
    cpu=$(uname -m)
    case $os in
        Darwin)
            if [ "$cpu" != arm64 ]; then
                if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
                    stop "this terminal runs under Rosetta. Open one that runs natively (arm64) and try again."
                fi
                stop "it needs a Mac with Apple Silicon (M1 or newer)."
            fi
            xcode-select -p >/dev/null 2>&1 || stop "it needs Apple's command line tools. Run: xcode-select --install
Then run this installer again."
            ;;
        Linux)
            case $cpu in
                x86_64|aarch64|arm64) ;;
                *) stop "it needs a 64-bit Intel, AMD or ARM processor, and this one is $cpu." ;;
            esac
            missing=
            for tool in git make cc; do
                have "$tool" || missing="$missing $tool"
            done
            [ -z "$missing" ] || stop "it needs:$missing. Install them with:
  $(packages "build-essential git python3")"
            ;;
        *) stop "it is for macOS and Linux. On Windows use install.ps1." ;;
    esac
    have git || stop "it needs git."

    py=$(find_python) || {
        if [ "$os" = Darwin ] && have brew; then
            say "Installing Python with Homebrew"
            brew install python@3.13
            py=$(find_python) || stop "Homebrew's Python was not found after installing it."
        else
            stop "it needs Python 3.10 or newer. Install it with:
  $(packages python3)"
        fi
    }

    if [ "$os" = Darwin ] && ! [ -d /opt/homebrew/opt/libomp ] && ! [ -d /usr/local/opt/libomp ]; then
        have brew || stop "it needs libomp, from Homebrew. Install Homebrew (https://brew.sh), then run this again."
        say "Installing libomp with Homebrew (it lets the engine use every core)"
        brew install libomp
    fi

    # what to build: on Linux, the graphics card's parts whose tools are here
    if [ -n "${SPARECORE_MAKE:-}" ]; then
        flags=$SPARECORE_MAKE
    elif [ "$os" = Darwin ]; then
        flags=
    else
        flags="ARCH=native"
        if have nvcc || [ -x /usr/local/cuda/bin/nvcc ]; then
            flags="$flags CUDA=1"
        elif have nvidia-smi; then
            note "An NVIDIA card is here but not the CUDA Toolkit (nvcc), so the card is used through Vulkan if it can be."
        fi
        if have glslc && echo '#include <vulkan/vulkan.h>' | cc -E - >/dev/null 2>&1; then
            flags="$flags VK=1"
        else
            note "Vulkan's build tools are not here, so Intel and AMD cards are not used. To add them:
  $(packages "libvulkan-dev glslc mesa-vulkan-drivers")
  and run this installer again."
        fi
    fi

    # --- room, and nothing of ours running
    mkdir -p "$(dirname "$dir")"
    free=$(df -Pk "$(dirname "$dir")" | awk 'NR == 2 { print $4 }')
    [ "${free:-0}" -ge 512000 ] || stop "less than 500 MB is free in $(dirname "$dir"). Set SPARECORE_DIR to a folder on another drive."
    if [ -e "$dir" ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ] && ! [ -f "$dir/app/cli.py" ]; then
        stop "$dir already holds something else. Set SPARECORE_DIR to another folder."
    fi
    if have pgrep && pgrep -f "$dir/build/qwen36" >/dev/null 2>&1; then
        stop "it is running now. Stop it (Ctrl+C in its window) and try again."
    fi

    # --- the source, built beside the installed version, which is swapped out only once the new one works
    new=$dir.new
    old=$dir.old
    rm -rf "$new" "$old"
    step="downloading the source"
    say "Downloading the source ($branch)"
    git clone -q --depth 1 --branch "$branch" "$repo" "$new" 2>/dev/null \
        || git clone -q --branch "$branch" "$repo" "$new" \
        || stop "the source could not be downloaded from $repo."

    step="building the engine"
    jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
    say "Building the engine${flags:+ ($flags)}. This takes a minute or two."
    # shellcheck disable=SC2086  # flags are words for make
    if ! make -C "$new" -j"$jobs" PYTHON="$py" $flags >"$new/build.log" 2>&1; then
        case $flags in
            *VK=1*)
                note "The build with Vulkan failed (an old glslc does this). Building without it."
                flags=$(printf '%s' "$flags" | sed 's/VK=1//')
                # shellcheck disable=SC2086
                make -C "$new" -j"$jobs" PYTHON="$py" $flags >"$new/build.log" 2>&1 || build_failed "$new/build.log"
                ;;
            *) build_failed "$new/build.log" ;;
        esac
    fi
    # shellcheck disable=SC2086
    make -C "$new" PYTHON="$py" $flags test >"$new/test.log" 2>&1 || build_failed "$new/test.log"
    if [ "${SPARECORE_CHECK:-0}" = 1 ]; then
        say "Trying it on small models"
        checks=check
        [ "$os" = Darwin ] && checks="test-metal-kernels test-metal-graph check"
        # shellcheck disable=SC2086
        make -C "$new" PYTHON="$py" $flags $checks || stop "the engine got wrong answers on this computer. Please send us the lines above."
    fi
    step="installing it"
    printf '%s\n' "$branch" >"$new/.sparecore-install"   # sparecore update and its version check read it
    version=$("$py" "$new/app/cli.py" --version) || stop "the program does not start on this computer."

    if [ -e "$dir" ]; then mv "$dir" "$old"; fi
    if ! mv "$new" "$dir"; then
        if [ -e "$old" ]; then mv "$old" "$dir"; fi
        stop "it could not be moved into $dir."
    fi
    rm -rf "$old"
    new=
    step=

    # --- the sparecore command, pinned to the Python found here
    mkdir -p "$bin"
    printf '#!/bin/sh\nexec '"'"'%s'"'"' '"'"'%s/app/cli.py'"'"' "$@"\n' "$py" "$dir" >"$bin/sparecore"
    chmod +x "$bin/sparecore"
    added=
    case ":$PATH:" in
        *":$bin:"*) ;;
        *)
            case ${SHELL:-} in
                */zsh) rc=$HOME/.zshrc ;;
                */bash) if [ "$os" = Darwin ]; then rc=$HOME/.bash_profile; else rc=$HOME/.bashrc; fi ;;
                *) rc=$HOME/.profile ;;
            esac
            line="export PATH=\"$bin:\$PATH\"  # SpareCore engine"
            if ! grep -qsF "$line" "$rc"; then
                printf '\n%s\n' "$line" >>"$rc"
            fi
            added=$rc
            ;;
    esac

    echo
    say "$version is installed in $dir"
    first=$(command -v sparecore 2>/dev/null || true)
    if [ -n "$added" ]; then
        echo "Open a new terminal (the sparecore command was added to $added), then start it with:"
    elif [ -n "$first" ] && [ "$first" != "$bin/sparecore" ]; then
        echo "Another program already answers to 'sparecore': $first. Start this one with:"
        echo "  $bin/sparecore chat qwen3-0.6b"
        first=shown
    else
        echo "Start it with:"
    fi
    [ "$first" = shown ] || echo "  sparecore chat qwen3-0.6b      (0.4 GB, to check that it works)"
    echo "  sparecore chat qwen3.6         (12.6 GB; it asks before it downloads)"
    if [ "$os" = Darwin ]; then
        echo
        echo "To find the fastest settings for this Mac once a model is downloaded (a few minutes): sparecore bench"
        echo "It keeps them for sparecore chat and run. Tell us what you get: https://github.com/AvichalKhanna/sparecore/issues"
    fi
    echo
    echo "To uninstall: rm -rf '$dir' '$bin/sparecore'   (models stay in ~/.local/share/SpareCore Engine)"
}

say() { printf '\033[1;32m%s\033[0m\n' "$*"; }
note() { printf '\033[1;33m%s\033[0m\n' "$*" >&2; }
stop() {
    printf '\033[1;31mSpareCore engine was not installed: %s\033[0m\n' "$*" >&2
    step=
    exit 1
}
finish() {
    if [ -n "${new:-}" ]; then rm -rf "$new"; fi
    if [ "$1" != 0 ] && [ -n "${step:-}" ]; then
        printf '\033[1;31mSpareCore engine was not installed: it stopped while %s (code %s). The version you had, if any, still works. Please send us the lines above: https://github.com/AvichalKhanna/sparecore/issues\033[0m\n' "$step" "$1" >&2
    fi
}
have() { command -v "$1" >/dev/null 2>&1; }

find_python() {
    for p in ${PYTHON:-} python3.14 python3.13 python3.12 python3.11 python3.10 python3 \
             /opt/homebrew/bin/python3 /opt/homebrew/opt/python@3.13/bin/python3.13 /usr/local/bin/python3; do
        if have "$p" && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
            command -v "$p"
            return 0
        fi
    done
    return 1
}

packages() {
    if have apt-get; then echo "sudo apt-get install -y $1"
    elif have dnf; then echo "sudo dnf install -y $(echo "$1" | sed 's/build-essential/gcc make/; s/libvulkan-dev/vulkan-headers vulkan-loader-devel/; s/glslc/glslc/; s/mesa-vulkan-drivers/mesa-vulkan-drivers/')"
    elif have pacman; then echo "sudo pacman -S --needed $(echo "$1" | sed 's/build-essential/base-devel/; s/libvulkan-dev/vulkan-headers vulkan-icd-loader/; s/glslc/shaderc/; s/mesa-vulkan-drivers/vulkan-radeon vulkan-intel/; s/python3/python/')"
    elif have brew; then echo "brew install $(echo "$1" | sed 's/build-essential git //; s/python3/python@3.13/')"
    else echo "your package manager: $1"
    fi
}

build_failed() {
    tail -25 "$1" >&2
    stop "the build failed (the lines above are from $1, which is deleted now). Please send them to us:
  https://github.com/AvichalKhanna/sparecore/issues"
}

main "$@"
