#!/usr/bin/env -S just --working-directory . --justfile

set dotenv-load

# Flags for tools that do not respect the FORCE_COLOR environment variable

color := if env("FORCE_COLOR", "") == "1" { "--color" } else { "" }
color_always := if env("FORCE_COLOR", "") == "1" { "--color always" } else { "" }

# NOTE: The configure recipe is intended to be replaceable - users can run cmake manually
#       with their desired options and then use other recipes like `build` or `check`.

# Configures the project for building with cmake using options from the .env file and environment variables
configure:
    #!/usr/bin/env bash
    set -euo pipefail

    # Collect all variables that start with CMAKE_ or TNL_LBM_ (Note that `env` sees
    # only exported variables, but `set` is a built-in command that sees all
    # variables defined in the .env file.)
    declare -a cmake_options
    for var in $(set | grep -E '^CMAKE_|^TNL_LBM_'); do
        cmake_options+=(-D "$var")
    done

    just _ensure-command cmake
    cmake -B "$BUILD_DIR" -S . "${cmake_options[@]}"

# Lists available build targets
list-build-targets:
    just _ensure-cmake-configured
    cmake --build "$BUILD_DIR" --target help 2>/dev/null | grep ": phony" | grep -v "/" | sed 's/: phony//'

# Builds the project using cmake (this is the default recipe)
[default]
build +targets="all":
    just _ensure-cmake-configured
    cmake --build "$BUILD_DIR" --target {{ targets }}

# Runs all tests using pytest (extra args are forwarded to pytest, e.g. just test tests/unit -x)
test *args: (build "all")
    just _ensure-command pytest
    pytest {{ args }}

# Cleans the build directory
clean:
    rm -frv "$BUILD_DIR"

# Runs all checks
check: check-typos check-format check-recipes check-python check-clangd-tidy

# Checks for common spelling mistakes using typos
check-typos:
    just _ensure-command typos
    typos {{ color_always }} --sort

# Checks the code formatting using clang-format, gersemi, tombi, and ruff
check-format:
    just --unstable --fmt --check
    just _ensure-command clang-format
    # Note that find -exec always exits with 0 exit code, whereas xargs runs
    # clang-format only once and preserves its exit code.
    find ./include/ ./sim_NSE/ ./sim_NSE_ADE/ ./sim_2D/ ./sim_adjoint/ ./sim_non-Newtonian/ ./tests/ ./pytnl_lbm/ \
         \( -name '*.h' \
         -o -name '*.hpp' \
         -o -name '*.cpp' \
         -o -name '*.cu' \) \
         -print0 | xargs -0 clang-format --dry-run -Werror --style file
    just _ensure-command gersemi
    gersemi {{ color }} --diff --check .
    just _ensure-command tombi
    tombi format --check --diff .
    just _ensure-command ruff
    ruff format --diff

# Reformats supported files using clang-format, gersemi, tombi, and ruff
format:
    just --unstable --fmt
    just _ensure-command clang-format
    # Note that find -exec always exits with 0 exit code, whereas xargs runs
    # clang-format only once and preserves its exit code.
    find ./include/ ./sim_NSE/ ./sim_NSE_ADE/ ./sim_2D/ ./sim_adjoint/ ./sim_non-Newtonian/ ./tests/ ./pytnl_lbm/ \
         \( -name '*.h' \
         -o -name '*.hpp' \
         -o -name '*.cpp' \
         -o -name '*.cu' \) \
         -print0 | xargs -0 clang-format -i --style file
    just _ensure-command gersemi
    gersemi {{ color }} --in-place .
    just _ensure-command tombi
    tombi format .
    just _ensure-command ruff
    ruff format .

# Checks justfile recipe for shell issues using shellcheck
_check-recipe recipe:
    just _ensure-command grep shellcheck
    just -vv -n {{ recipe }} 2>&1 | grep -iv '===> Running recipe' | shellcheck -

# Checks all justfile recipes with inline bash for shell issues using shellcheck
check-recipes:
    just _check-recipe '_ensure-command command'
    just _check-recipe '_ensure-compile-commands-json'
    just _check-recipe 'configure'
    just _check-recipe 'check-clangd-tidy'

# Checks Python code quality using ruff
check-ruff:
    just _ensure-command ruff
    ruff check

# Checks Python type annotations using pyright
check-typing:
    just _ensure-command pyright
    pyright

# Checks Python code quality using ruff and pyright
check-python: check-ruff check-typing

# Lints C++ headers and sources with clangd-tidy (via compile_commands.json)
check-clangd-tidy:
    #!/usr/bin/env bash
    set -euo pipefail

    just _ensure-command clangd-tidy python3
    just _ensure-compile-commands-json

    root="$(pwd -P)/"
    # absolute form of $BUILD_DIR (which may be relative, e.g. in CI jobs) used to
    # filter out the files generated inside the build directory
    build_root="$(cd "$BUILD_DIR" && pwd -P)/"
    # all file paths are canonicalized (symlinks resolved): clangd resolves symlinks
    # when looking up compile commands, so a symlink and its target would collapse into
    # one document and clangd-tidy would hang waiting for diagnostics of the other file
    mapfile -t headers < <(python3 -c "import json, os; files = {os.path.realpath(e['file']) for e in json.load(open('$build_root/compile_commands.json'))}; print(*sorted(f for f in files if f.endswith(('.h', '.hpp')) and any(f.startswith(os.path.join('$root', d)) for d in ('include/', 'pytnl_lbm/', 'tests/'))), sep='\n')")
    mapfile -t sources < <(python3 -c "import json, os; files = {os.path.realpath(e['file']) for e in json.load(open('$build_root/compile_commands.json'))}; print(*sorted(f for f in files if f.endswith(('.cu', '.cpp')) and f.startswith('$root') and not f.startswith('$build_root')), sep='\n')")
    # clangd-tidy runs a single clangd server for all given files and keeps the preamble of every
    # opened document in memory, so one invocation over the whole list can exhaust memory on CI
    # runners (the crash surfaces as "ValueError: Invalid header end"). Linting in batches starts a
    # fresh clangd per batch and bounds the peak memory; the batch size can be tuned with
    # CLANGD_TIDY_BATCH_SIZE.
    batch_size="${CLANGD_TIDY_BATCH_SIZE:-50}"
    jobs_sources=$(( $(nproc) > 8 ? 8 : $(nproc) ))
    status=0
    lint_batches() {
        local label="$1"
        local jobs="$2"
        shift 2
        local -a files=( "$@" )
        local -a batch
        local i
        local batch_count=$(( ( ${#files[@]} + batch_size - 1 ) / batch_size ))
        local batch_index=0
        for(( i = 0; i < ${#files[@]}; i += batch_size )); do
            batch=( "${files[@]:i:batch_size}" )
            batch_index=$(( batch_index + 1 ))
            printf "clangd-tidy linting %s[%d..%d] (%d/%d)\n" "$label" "$i" "$(( i + ${#batch[@]} - 1 ))" "$batch_index" "$batch_count"
            # --fail-on-severity hint, not warn: clangd publishes clang-tidy modernize-* diagnostics as LSP Hints,
            # because it tags them Deprecated and downgrades deprecated warnings to Remarks
            # (llvm-project bb1b0e61cda6 and a59b24be47ed; intentional, see https://github.com/clangd/clangd/issues/1937),
            # so the "warn" threshold silently exempts every such finding, e.g. modernize-avoid-c-style-cast.
            # clangd-tidy forwards clangd's severities verbatim and defaults to "hint" itself.
            if ! clangd-tidy -p "$BUILD_DIR" -j "$jobs" --fail-on-severity hint {{ color_always }} "${batch[@]}"; then
                printf "clangd-tidy failed for %s[%d..%d]\n" "$label" "$i" "$(( i + ${#batch[@]} - 1 ))" >&2
                status=1
            fi
        done
    }
    lint_batches headers "$(nproc)" "${headers[@]}"
    lint_batches sources "$jobs_sources" "${sources[@]}"
    if (( status == 0 )); then
        echo "clangd-tidy lint clean (${#headers[@]} headers, ${#sources[@]} sources)"
    fi
    exit "$status"

# Ensures that one or more required commands are installed
_ensure-command +command:
    #!/usr/bin/env bash
    set -euo pipefail

    read -r -a commands <<< "{{ command }}"

    for cmd in "${commands[@]}"; do
        if ! command -v "$cmd" > /dev/null 2>&1 ; then
            printf "Couldn't find required executable '%s'\n" "$cmd" >&2
            exit 1
        fi
    done

# Ensures that the CMakeCache.txt file exists
_ensure-cmake-configured:
    test -f "$BUILD_DIR"/CMakeCache.txt || just configure

# Ensures that the compile_commands.json file is up to date
_ensure-compile-commands-json:
    #!/usr/bin/env bash
    set -euo pipefail

    just _ensure-command cmake
    just _ensure-cmake-configured

    # cmake detects colors from its own stdout, but the output is captured below,
    # so force colors when the recipe's stdout is a terminal
    if [[ -t 1 || "${FORCE_COLOR:-}" == "1" ]]; then
        export CLICOLOR_FORCE=1
    fi

    # Reconfigure unconditionally: the file(GLOB_RECURSE ... CONFIGURE_DEPENDS) in
    # include/CMakeLists.txt and pytnl_lbm/CMakeLists.txt re-checks the glob only when
    # the build system runs, so a header added after the initial configure would not
    # get a compile command and would silently escape the lint. The output is printed
    # only if it fails.
    output=$( cmake -B "$BUILD_DIR" -S . -DCMAKE_EXPORT_COMPILE_COMMANDS=ON 2>&1 ) || {
        printf "%s\n" "$output" >&2
        exit 1
    }
