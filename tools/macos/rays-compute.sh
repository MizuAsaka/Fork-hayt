# The title traces rays by its own programs as translated compute. Its BVH builder
# runs on the Mac and the title's ray programs walk its structures as translated compute. No Metal ray queries, and
# the ray traversal remains in compute. Not run by itself: play-main-mac.sh reads it in
# rays.sh's place with RAYS=compute, on the native Metal backend (HAYT_GPU=metal, as repro-native.sh and
# play-logged.sh start it):
#   RAYS=compute tools/macos/repro-native.sh <the title's executable>
# It uses play-main-mac.sh's d(): any switch set before the launcher wins. HAYT_COMPUTE_PACK=0 leaves out the
# non-tracing helpers of a folder you give (HAYT_SHADERS_DIR). An explicit HAYT_SHADER_REPLACE list wins.
#  - HAYT_BVH_BUILDER=1: the title's structure builder runs its own programs (crates/hayt-gpu/src/pipeline/builder.rs).
#  - HAYT_STRUCTURE_VIEWS=1: a structure's view gives the walking programs the structure's address; without it every
#    ray misses.
#  - HAYT_BVH_BRANCH=3: reuse direction signs and simplify parallel ray tests.
#  - HAYT_RAY_SKIP=0, and the two stand-ins for rays that never hit (HAYT_AMBIENT, HAYT_ALPHA_LIGHT) empty, as
#    in rays.sh: the ray passes run and their light is the title's.
# The title keeps its own quality settings and output size (its saved settings); the F10 menu stays, as it holds
# Hayt's own options only.
d HAYT_BVH_BUILDER 1
d HAYT_STRUCTURE_VIEWS 1
d HAYT_BVH_BRANCH 3
d HAYT_RAY_SKIP 0
d HAYT_AMBIENT ''
d HAYT_ALPHA_LIGHT ''
if [ -n "${HAYT_METAL_RT:-}" ]; then
  echo "rays-compute.sh: unset HAYT_METAL_RT to run compute rays alone" >&2
fi
if [ "${HAYT_COMPUTE_PACK:-1}" = 1 ]; then
  # Eight compute programs that do not trace take a replacement where the folder you give has one
  # (HAYT_SHADERS_DIR=<folder>, tools/macos/rays.sh).
  helpers=
  for more in 34fb51b8a0312e82 2dc364df5d3278b8 940c2635dc1312f4 f0c91b4d2578f5bf 0908c3a85098c08c a25ed0e3d4d521ba eae3498e6553afa8 b1317a69b11072be; do
    [ -n "${HAYT_SHADERS_DIR:-}" ] && [ -f "$HAYT_SHADERS_DIR/$more.compute.hlsl" ] && helpers="${helpers:+$helpers,}$more"
  done
  [ -n "$helpers" ] && d HAYT_SHADER_REPLACE "$helpers"
elif [ -n "${HAYT_SHADER_REPLACE:-}" ]; then
  echo "rays-compute.sh: using the explicit HAYT_SHADER_REPLACE setting" >&2
fi
