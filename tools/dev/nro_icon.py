#!/usr/bin/env python3
"""Put the player's own 3DS game icon into a Switch NRO for the Homebrew Menu.

A Starboard NRO is built with the placeholder `res/switch/icon.jpg` (no game
art is ever committed). The real icon is the 48x48 picture in the dump's SMDH
(`game/exefs/icon`), which the dump extractor turns into `game/icon.jpg`
(256x256 JPEG). The setup tool (`switch_setup.rs` `patch_nro_aset_icon`) and
the OTA updater (`PatchNroAsetIconFile`) splice that file into the NRO; the
developer paths (`starboard-dev.sh build|push-hw`, `run-ryujinx.sh`) use this
script for the same job, with the same layout.

  nro_icon.py splice NRO ICON.jpg [OUT.nro]   replace the ASET icon (in place without OUT)
  nro_icon.py from-smdh SMDH OUT_DIR          write OUT_DIR/icon.jpg + title.txt (needs Pillow)
  nro_icon.py find GAME_DIR...                print the first usable icon.jpg (made from
                                              GAME_DIR/exefs/icon when only the SMDH is there)
  nro_icon.py auto NRO GAME_DIR...            find + splice; leaves the NRO alone (exit 0) when
                                              no game dir has an icon
  nro_icon.py show NRO                        print the NRO's icon size/SHA-256 and NACP title

The NRO0 image, NACP and RomFS stay byte-identical; the result is re-parsed and
checked before it replaces the file (atomic rename).
"""
import hashlib
import os
import struct
import sys
import tempfile
from pathlib import Path

ASET_HEADER_SIZE = 0x38
MIN_ICON, MAX_ICON = 128, 128 * 1024
SMDH_ICON_OFFSET = 0x24C0


class NroError(Exception):
    pass


def parse_nro(data):
    """Returns (nro_size, aset_version, icon, nacp, romfs)."""
    if len(data) < 0x80 or data[0x10:0x14] != b"NRO0":
        raise NroError("not a Switch NRO (missing NRO0 magic)")
    nro_size = struct.unpack_from("<I", data, 0x18)[0]
    if nro_size < 0x80 or nro_size + ASET_HEADER_SIZE > len(data) or data[nro_size:nro_size + 4] != b"ASET":
        raise NroError("NRO does not contain a trailing ASET header")
    _, version, io, isz, no, nsz, ro, rsz = struct.unpack_from("<4sIQQQQQQ", data, nro_size)
    aset = data[nro_size:]

    def section(name, off, size):
        if size == 0:
            return b""
        if off < ASET_HEADER_SIZE or off + size > len(aset):
            raise NroError(f"ASET {name} section exceeds NRO bounds")
        return aset[off:off + size]

    return nro_size, version, section("icon", io, isz), section("NACP", no, nsz), section("RomFS", ro, rsz)


def check_icon_jpeg(icon):
    """hbmenu decodes baseline 256x256 JPEGs only."""
    if not MIN_ICON <= len(icon) <= MAX_ICON:
        raise NroError(f"icon JPEG size {len(icon)} outside {MIN_ICON}..{MAX_ICON} bytes")
    if icon[:2] != b"\xff\xd8" or icon[-2:] != b"\xff\xd9":
        raise NroError("icon is not a JPEG (missing SOI/EOI markers)")
    i = 2
    while i + 9 <= len(icon) and icon[i] == 0xFF:
        marker = icon[i + 1]
        if marker in (0xC2, 0xC6, 0xCA, 0xCE):
            raise NroError("icon is a progressive JPEG (the Homebrew Menu cannot decode it)")
        if marker in (0xC0, 0xC1):
            height, width = struct.unpack(">HH", icon[i + 5:i + 9])
            if (width, height) != (256, 256):
                raise NroError(f"icon is {width}x{height}, the Homebrew Menu wants 256x256")
            return
        i += 2 + struct.unpack(">H", icon[i + 2:i + 4])[0]
    raise NroError("icon JPEG has no baseline frame header")


def splice_icon(nro, icon):
    """Same layout as switch_setup.rs patch_nro_aset_icon: icon at 0x38, then NACP, then RomFS."""
    check_icon_jpeg(icon)
    nro_size, version, _, nacp, romfs = parse_nro(nro)
    cursor = ASET_HEADER_SIZE + len(icon)
    nacp_off = cursor if nacp else 0
    cursor += len(nacp)
    romfs_off = cursor if romfs else 0
    header = struct.pack("<4sIQQQQQQ", b"ASET", version, ASET_HEADER_SIZE, len(icon),
                         nacp_off, len(nacp), romfs_off, len(romfs))
    out = nro[:nro_size] + header + icon + nacp + romfs
    # Re-parse and check every invariant before anyone writes this out.
    size2, version2, icon2, nacp2, romfs2 = parse_nro(out)
    if (size2, version2) != (nro_size, version) or out[:nro_size] != nro[:nro_size]:
        raise NroError("internal error: NRO0 image changed")
    if (icon2, nacp2, romfs2) != (icon, nacp, romfs):
        raise NroError("internal error: ASET payloads changed")
    return out


def write_atomic(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if Path(tmp).read_bytes() != data:
            raise NroError(f"read-back mismatch writing {path}")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def smdh_title(smdh):
    """English short title, else the first non-empty entry (as ctr_extract.rs)."""
    def short(entry):
        start = 8 + entry * 0x200
        return smdh[start:start + 0x80].decode("utf-16-le", "replace").split("\0")[0].strip()
    title = short(1) or next((short(e) for e in range(16) if short(e)), "")
    return title.title() if title.isupper() else title


def smdh_to_icon(smdh, out_dir):
    """kit/extract_dump.py write_icon_and_title(): 48x48 RGB565 Morton tiles -> 256x256 JPEG."""
    if len(smdh) < SMDH_ICON_OFFSET + 48 * 48 * 2 or smdh[:4] != b"SMDH":
        raise NroError("not a valid SMDH icon file")
    from PIL import Image  # same dependency as kit/extract_dump.py

    data = smdh[SMDH_ICON_OFFSET:SMDH_ICON_OFFSET + 48 * 48 * 2]
    pixels = [(0, 0, 0)] * (48 * 48)
    index = 0
    for tile_y in range(0, 48, 8):
        for tile_x in range(0, 48, 8):
            for morton in range(64):
                x = sum(((morton >> (2 * bit)) & 1) << bit for bit in range(3))
                y = sum(((morton >> (2 * bit + 1)) & 1) << bit for bit in range(3))
                value = struct.unpack_from("<H", data, index * 2)[0]
                index += 1
                r, g, b = (value >> 11) & 31, (value >> 5) & 63, value & 31
                pixels[(tile_y + y) * 48 + tile_x + x] = (r * 255 // 31, g * 255 // 63, b * 255 // 31)
    image = Image.new("RGB", (48, 48))
    image.putdata(pixels)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image.resize((256, 256), Image.LANCZOS).save(out_dir / "icon.jpg", quality=92, progressive=False)
    (out_dir / "title.txt").write_text(smdh_title(smdh))
    return out_dir / "icon.jpg"


def find_icon(game_dirs, cache_dir=None):
    """First valid game_dir/icon.jpg; else one made from game_dir/exefs/icon. None if neither."""
    for d in map(Path, game_dirs):
        jpg = d / "icon.jpg"
        if jpg.is_file():
            try:
                check_icon_jpeg(jpg.read_bytes())
                return jpg
            except NroError as e:
                print(f"nro_icon: skipping {jpg}: {e}", file=sys.stderr)
    for d in map(Path, game_dirs):
        smdh = d / "exefs" / "icon"
        if smdh.is_file():
            out = Path(cache_dir) if cache_dir else Path(tempfile.mkdtemp(prefix="nro_icon_"))
            try:
                return smdh_to_icon(smdh.read_bytes(), out)
            except ImportError:
                print("nro_icon: Pillow missing, cannot convert " + str(smdh), file=sys.stderr)
            except NroError as e:
                print(f"nro_icon: skipping {smdh}: {e}", file=sys.stderr)
    return None


def splice_file(nro_path, icon_path, out_path=None):
    nro = Path(nro_path).read_bytes()
    icon = Path(icon_path).read_bytes()
    out = splice_icon(nro, icon)
    target = Path(out_path or nro_path)
    if out != nro or target != Path(nro_path):
        write_atomic(target, out)
    return hashlib.sha256(icon).hexdigest(), out != nro


def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0 if len(argv) >= 2 else 2
    cmd, args = argv[1], argv[2:]
    try:
        if cmd == "splice" and len(args) in (2, 3):
            digest, changed = splice_file(*args)
            print(f"nro_icon: {args[-1] if len(args) == 3 else args[0]}: icon sha256={digest[:16]}"
                  + ("" if changed else " (already present)"))
        elif cmd == "from-smdh" and len(args) == 2:
            print(smdh_to_icon(Path(args[0]).read_bytes(), args[1]))
        elif cmd == "find" and args:
            icon = find_icon(args)
            if not icon:
                return 1
            print(icon)
        elif cmd == "auto" and len(args) >= 2:
            icon = find_icon(args[1:])
            if not icon:
                print(f"nro_icon: no game icon in {', '.join(args[1:])}; {args[0]} keeps its placeholder icon")
                return 0
            digest, changed = splice_file(args[0], icon)
            print(f"nro_icon: {args[0]}: game icon from {icon}" + ("" if changed else " (already present)"))
        elif cmd == "show" and len(args) == 1:
            _, _, icon, nacp, _ = parse_nro(Path(args[0]).read_bytes())
            title = nacp[:0x200].split(b"\0")[0].decode("utf-8", "replace") if nacp else ""
            print(f"{args[0]}: icon {len(icon)} B sha256={hashlib.sha256(icon).hexdigest()} title={title!r}")
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except (NroError, OSError) as e:
        print(f"nro_icon: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
