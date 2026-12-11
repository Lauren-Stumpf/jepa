# Sourced by run scripts that start work on graphics cards. Other people use the nodes, so such a script is told
# its cards every time and calls this first.
#
#   cards_free "0,1,2,3,4"
#
# succeeds only if the list is card indices separated by commas, no card is named twice, and every card exists on
# this node and has less than 500 MiB in use. Otherwise it prints why and returns 1. It starts and changes nothing.
cards_free() {
  local list="${1:-}" g line used seen=" "
  [[ "$list" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "the graphics cards have to be named as indices separated by commas (for example 0,1,2,3,4), got '$list'"; return 1; }
  for g in ${list//,/ }; do
    g=$((10#$g))
    [[ "$seen" == *" $g "* ]] && { echo "card $g is named twice"; return 1; }
    seen="$seen$g "
    line="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null)"
    used="$(echo "$line" | awk -F', *' -v g="$g" 'NF == 2 && $1 == g {print $2}')"
    [[ "$used" =~ ^[0-9]+$ ]] || { echo "there is no card $g on $(hostname -s), or nvidia-smi does not answer"; return 1; }
    [ "$used" -lt 500 ] || { echo "card $g on $(hostname -s) is in use ($used MiB)"; return 1; }
  done
  return 0
}
