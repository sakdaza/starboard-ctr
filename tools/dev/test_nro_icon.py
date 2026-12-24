#!/usr/bin/env python3
"""Tests for tools/dev/nro_icon.py with synthetic NROs, JPEG headers and SMDH
pictures (no game data). Run: python3 tools/dev/test_nro_icon.py"""
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("nro_icon", HERE / "nro_icon.py")
nro_icon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nro_icon)


def fake_jpeg(width=256, height=256, sof=0xC0, pad=200, fill=0x11):
    sof_seg = struct.pack(">BBHBHHB", 0xFF, sof, 11, 8, height, width, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + b"\0" * 9 + sof_seg + bytes([fill]) * pad + b"\xff\xd9"


def fake_nro(icon, nacp_title=b"Synthetic Title", romfs=b"", image_size=0x1000):
    image = bytearray(image_size)
    image[0x10:0x14] = b"NRO0"
    struct.pack_into("<I", image, 0x18, image_size)
    for i in range(0x80, image_size):
        image[i] = (i * 7) & 0xFF
    nacp = bytearray(0x4000)
    nacp[0:len(nacp_title)] = nacp_title
    nacp[0x3060:0x3065] = b"1.2.3"
    off = 0x38
    io, off = (off, off + len(icon)) if icon else (0, off)
    no, off = off, off + len(nacp)
    ro = off if romfs else 0
    header = struct.pack("<4sIQQQQQQ", b"ASET", 0, io, len(icon), no, len(nacp), ro, len(romfs))
    return bytes(image) + header + icon + bytes(nacp) + romfs


class SpliceTests(unittest.TestCase):
    def test_splice_keeps_image_nacp_romfs(self):
        old, new = fake_jpeg(fill=0x22, pad=300), fake_jpeg(fill=0x33, pad=5000)
        romfs = bytes(range(256)) * 4
        nro = fake_nro(old, romfs=romfs)
        out = nro_icon.splice_icon(nro, new)
        size, _, icon, nacp, rf = nro_icon.parse_nro(out)
        _, _, _, nacp0, rf0 = nro_icon.parse_nro(nro)
        self.assertEqual(out[:size], nro[:size])
        self.assertEqual((icon, nacp, rf), (new, nacp0, rf0))
        self.assertEqual(len(out), size + 0x38 + len(new) + 0x4000 + len(romfs))
        # Round trip back to the old icon gives the original bytes.
        self.assertEqual(nro_icon.splice_icon(out, old), nro)

    def test_rejects_bad_icons_and_nros(self):
        nro = fake_nro(fake_jpeg())
        for bad in (fake_jpeg(sof=0xC2), fake_jpeg(width=128, height=128), b"\xff\xd8" + b"\0" * 300, b"x" * 64):
            with self.assertRaises(nro_icon.NroError):
                nro_icon.splice_icon(nro, bad)
        with self.assertRaises(nro_icon.NroError):
            nro_icon.splice_icon(nro[:0x1000], fake_jpeg())  # no ASET
        broken = bytearray(nro)
        broken[0x10:0x14] = b"XXXX"
        with self.assertRaises(nro_icon.NroError):
            nro_icon.splice_icon(bytes(broken), fake_jpeg())

    def test_auto_file_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            nro_path = tmp / "game.nro"
            nro_path.write_bytes(fake_nro(fake_jpeg(fill=0x44)))
            game = tmp / "game"
            game.mkdir()
            # No icon anywhere: exit 0, NRO untouched.
            before = nro_path.read_bytes()
            self.assertEqual(nro_icon.main(["x", "auto", str(nro_path), str(game), str(tmp / "missing")]), 0)
            self.assertEqual(nro_path.read_bytes(), before)
            # icon.jpg present: spliced in place, idempotent.
            icon = fake_jpeg(fill=0x55, pad=900)
            (game / "icon.jpg").write_bytes(icon)
            self.assertEqual(nro_icon.main(["x", "auto", str(nro_path), str(tmp / "missing"), str(game)]), 0)
            self.assertEqual(nro_icon.parse_nro(nro_path.read_bytes())[2], icon)
            once = nro_path.read_bytes()
            self.assertEqual(nro_icon.main(["x", "auto", str(nro_path), str(game)]), 0)
            self.assertEqual(nro_path.read_bytes(), once)
            self.assertEqual(list(tmp.glob("*.part")), [])


def synthetic_smdh(title="SYNTHETIC GAME"):
    smdh = bytearray(0x36C0)
    smdh[0:4] = b"SMDH"
    encoded = title.encode("utf-16-le")
    smdh[8 + 0x200:8 + 0x200 + len(encoded)] = encoded  # English short title
    for i in range(48 * 48):
        struct.pack_into("<H", smdh, 0x24C0 + i * 2, (i * 37) & 0xFFFF)
    return bytes(smdh)


try:
    import PIL  # noqa: F401
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


@unittest.skipUnless(HAVE_PIL, "Pillow not installed")
class SmdhTests(unittest.TestCase):
    def test_smdh_to_icon_and_find(self):
        with tempfile.TemporaryDirectory() as tmp:
            game = Path(tmp) / "game"
            (game / "exefs").mkdir(parents=True)
            (game / "exefs" / "icon").write_bytes(synthetic_smdh())
            icon = nro_icon.find_icon([game], cache_dir=Path(tmp) / "cache")
            self.assertIsNotNone(icon)
            nro_icon.check_icon_jpeg(icon.read_bytes())
            self.assertEqual((icon.parent / "title.txt").read_text(), "Synthetic Game")
            nro = fake_nro(fake_jpeg())
            out = nro_icon.splice_icon(nro, icon.read_bytes())
            self.assertEqual(nro_icon.parse_nro(out)[2], icon.read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2 if "-v" in sys.argv else 1)
