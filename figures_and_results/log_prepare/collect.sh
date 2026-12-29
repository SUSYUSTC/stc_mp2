#!/bin/bash
# Timings from the SCF + PySCF DF-MP2 preparation logs.
#
# Each log holds both scripts, since run_prepare.sh runs scf.py then mp2.py into
# one file. Fields are NA when a run did not reach the end marker.
#   t_scf    scf.py: do_scf, which includes its own DF build
#   t_df_scf   the JKFIT DF build inside that (first "DF build time")
#   t_df_mp2   mp2.py rebuilds the same JKFIT DF via do_scf (second one); the
#              RI/MP2-fitting DF that make_ri_df builds is not timed separately
#   t_dfmp2  the DFMP2 kernel alone, excluding either DF build
cd "$(dirname "$0")"

shopt -s expand_aliases

if [ -f "$HOME/.bash_aliases" ]; then
    source "$HOME/.bash_aliases"
fi

get() { grep -m1 "^$2 " "$1" 2>/dev/null | awk '{print $2}'; }

printf '%-16s %6s %6s %8s | %9s %9s %9s %9s | %18s %18s  %s\n' \
    system nao nocc naux_scf t_scf t_df_scf t_df_mp2 t_dfmp2 scf_energy E_mp2_pyscf status

for f in $(sortN *_cc-pvtz); do
    [ -f "$f" ] || continue
    s=${f%_cc-pvtz}
    done_marker=$(grep -c '^=== done' "$f")
    nao=$(get "$f" nao); nocc=$(get "$f" nocc); naux=$(get "$f" naux_scf)
    tscf=$(get "$f" time_scf); tmp2=$(get "$f" time_dfmp2)
    escf=$(get "$f" scf_energy); emp2=$(get "$f" E_mp2_pyscf)
    # two "DF build time" lines: scf.py first, mp2.py second
    tdf1=$(grep 'DF build time' "$f" 2>/dev/null | sed -n 1p | awk '{printf "%.1f", $NF}')
    tdf2=$(grep 'DF build time' "$f" 2>/dev/null | sed -n 2p | awk '{printf "%.1f", $NF}')
    st=$([ "$done_marker" -ge 1 ] && echo ok || echo INCOMPLETE)
    printf '%-16s %6s %6s %8s | %9s %9s %9s %9s | %18s %18s  %s\n' \
        "$s" "${nao:-NA}" "${nocc:-NA}" "${naux:-NA}" \
        "${tscf:-NA}" "${tdf1:-NA}" "${tdf2:-NA}" "${tmp2:-NA}" \
        "${escf:-NA}" "${emp2:-NA}" "$st"
done
