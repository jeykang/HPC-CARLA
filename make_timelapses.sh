#!/usr/bin/env bash
# make_timelapses.sh
# Given a root directory, find subdirectories that contain only image files and
# build a 60fps timelapse for each (mp4 or gif).
#
# Supported image extensions: jpg jpeg png bmp webp tif tiff
# Output naming: <subfolder>.mp4 or <subfolder>.gif placed in the same directory as the image set.
#
# Usage:
#   ./make_timelapses.sh ROOT_DIR [--format mp4|gif] [--fps 60] [--force] [--dry-run]
#
# Options:
#   --format mp4|gif    Output container (default: mp4)
#   --fps N             Frames per second (default: 60)
#   (Automatically recurses all nested subdirectories; no depth limit)
#   --force             Rebuild even if output exists and is newer than sources
#   --dry-run           Show what would be done without invoking ffmpeg
#   --min N             Minimum number of images required (default: 2)
#   --sort name|mtime   Sorting mode for images (default: name)
#   --help              Show help
#
# Examples:
#   ./make_timelapses.sh data/images --format gif --fps 30
#   ./make_timelapses.sh /data/root --dry-run
set -euo pipefail

ROOT=""
FORMAT="mp4"
FPS=60
FORCE=0
DRYRUN=0
MIN_IMAGES=2
SORT_MODE="name"

log() { printf "[%s] %s\n" "$(date +'%H:%M:%S')" "$*"; }
err() { printf "[ERROR] %s\n" "$*" >&2; }
usage() { sed -n '2,/^set /{/^#/s/^# \{0,1\}//p}' "$0"; exit "${1:-0}"; }

have_ffmpeg() {
  command -v ffmpeg >/dev/null 2>&1
}

is_image_ext() {
  local f="$1"; f=${f##*.}; f=${f,,}
  case "$f" in jpg|jpeg|png|bmp|webp|tif|tiff) return 0;; *) return 1;; esac
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --format) FORMAT="$2"; shift 2 ;;
      --fps) FPS="$2"; shift 2 ;;
      --force) FORCE=1; shift ;;
      --dry-run) DRYRUN=1; shift ;;
      --min) MIN_IMAGES="$2"; shift 2 ;;
      --sort) SORT_MODE="$2"; shift 2 ;;
      --help|-h) usage ;;
      *)
        if [[ -z "$ROOT" ]]; then ROOT="$1"; shift; else err "Unexpected arg: $1"; exit 1; fi
      ;;
    esac
  done
  if [[ -z "$ROOT" ]]; then err "ROOT_DIR required"; usage 1 >&2; fi
  if [[ ! -d "$ROOT" ]]; then err "ROOT_DIR '$ROOT' not found"; exit 1; fi
  if [[ "$FORMAT" != "mp4" && "$FORMAT" != "gif" ]]; then err "--format must be mp4 or gif"; exit 1; fi
}

collect_candidate_dirs() {
  find -H "$ROOT" -mindepth 1 -type d -print0 | sort -z
}

# Determine if a directory contains only images (and at least MIN_IMAGES)
is_image_only_dir() {
  local d="$1"
  local files=("$d"/*)
  local count=0
  for f in "${files[@]}"; do
    [[ -f "$f" ]] || continue
    if is_image_ext "$f"; then
      count=$(( count + 1 ))
    else
      # Encountered non-image file -> not pure image dir
      return 1
    fi
  done
  (( count >= MIN_IMAGES )) || return 1
  return 0
}

# Build sorted list of image files, each ended by a NUL
list_images() {
  local d="$1" key='' order=(-z)
  if [[ "$SORT_MODE" == "mtime" ]]; then key='%T@'; order=(-z -n); fi
  find -L "$d" -maxdepth 1 -type f -regextype posix-extended \
       -iregex '.*\.(jpg|jpeg|png|bmp|webp|tif|tiff)' -printf "$key\t%p\0" | sort "${order[@]}" | cut -z -f2-
}

# The images' type, by the name ffmpeg knows it under. Fails if there are several.
common_type() {
  local f ext type=""
  for f in "$@"; do
    ext="${f##*.}"; ext="${ext,,}"
    case "$ext" in jpeg) ext=jpg ;; tif) ext=tiff ;; esac
    [[ -z "$type" || "$type" == "$ext" ]] || return 1
    type="$ext"
  done
  printf '%s' "$type"
}

needs_rebuild() {
  local out="$1"; shift
  local first_img="$1"
  if (( FORCE )); then return 0; fi
  [[ -f "$out" ]] || return 0
  # If output newer than all sources skip
  local newest_src="$(stat -L -c %Y "$first_img")"
  for img in "$@"; do
    local t="$(stat -L -c %Y "$img")"
    if (( t > newest_src )); then newest_src=$t; fi
  done
  local out_mtime="$(stat -c %Y "$out")"
  if (( out_mtime >= newest_src )); then return 1; else return 0; fi
}

# build <output> <image type> <images in order...>
build() {
  local out="$1" type="$2"; shift 2
  local quiet=(ffmpeg -nostdin -y -hide_banner -loglevel error)
  # Numbered links: ffmpeg then takes the images in our order, whatever they are called.
  local links n=0 f
  links="$(mktemp -d)"
  for f in "$@"; do
    ln -s "$(realpath "$f")" "$(printf '%s/%08d.%s' "$links" "$n" "$type")"; n=$(( n + 1 ))
  done
  local input=(-framerate "$FPS" -i "$links/%08d.$type") status=0
  # Complete or not there: a partial file would count as up to date the next time.
  local partial="${out%.*}.partial.$FORMAT"
  if [[ "$FORMAT" == "mp4" ]]; then    # yuv420p needs an even width and height
    "${quiet[@]}" "${input[@]}" -c:v libx264 -pix_fmt yuv420p -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" "$partial" || status=$?
  else
    "${quiet[@]}" "${input[@]}" -vf palettegen "$links/palette.png" &&
      "${quiet[@]}" "${input[@]}" -i "$links/palette.png" -lavfi "[0:v][1:v] paletteuse" "$partial" || status=$?
  fi
  if (( status == 0 )); then mv -f "$partial" "$out" || status=$?; else rm -f "$partial"; fi
  rm -rf "$links"
  return "$status"
}

main() {
  parse_args "$@"
  have_ffmpeg || { err "ffmpeg not found in PATH"; exit 1; }
  log "Root: $ROOT | format: $FORMAT | fps: $FPS | force: $FORCE | dry-run: $DRYRUN | min: $MIN_IMAGES | sort: $SORT_MODE | depth: unlimited"
  local dirs images type failed=0
  mapfile -d '' -t dirs < <(collect_candidate_dirs)
  [[ ${#dirs[@]} -gt 0 ]] || { err "No subdirectories found"; exit 1; }

  for d in "${dirs[@]}"; do
    if is_image_only_dir "$d"; then
      mapfile -d '' -t images < <(list_images "$d")
      if ! type="$(common_type "${images[@]}")"; then
        log "Skip (images of several types): $d"
        continue
      fi
      local out_ext="$FORMAT"
      local out="$d.$out_ext"
      if ! needs_rebuild "$out" "${images[@]}"; then
        log "Skip (up-to-date): $out"
        continue
      fi
      if (( DRYRUN )); then
        log "DRY-RUN $FORMAT: $out (images: ${#images[@]}, ${images[0]##*/} to ${images[-1]##*/})"
        continue
      fi
      log "Building $FORMAT: $out (images: ${#images[@]})"
      build "$out" "$type" "${images[@]}" || { err "ffmpeg failed for $d"; failed=1; }
    else
      log "Skip (not pure images): $d"
    fi
  done
  log "Done"
  return "$failed"
}

main "$@"
